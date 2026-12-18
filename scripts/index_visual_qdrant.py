"""Import offline des vecteurs visuels CLIP dans la collection Qdrant ``maintidoc_visual``.

Statut du fichier : Ingestion offline (exécuté hors-ligne immédiatement après ``index_images.py`` ;
jamais appelé durant les requêtes utilisateurs).

Position dans l'architecture globale MaintiDoc :
    Étape 2 — Finalisation de l'indexation visuelle dans Qdrant.
    Lit le cache vectoriel compressé ``data/indices/clip_schemas.npz`` (512 dimensions) et son
    manifeste ``clip_metadata.json``, vérifie leur cohérence avec l'extraction courante et les
    droits RBAC, puis alimente la collection Qdrant dédiée ``maintidoc_visual`` (métrique
    Cosinus) afin que la recherche visuelle au runtime soit filtrée par groupe d'accès avant
    calcul de similarité.

Appelants :
    Exécution CLI par l'administrateur du corpus après ``index_images.py``.

Dépendances principales :
    - ``numpy`` : chargement sécurisé (``allow_pickle=False``) des vecteurs CLIP ``float32``.
    - ``qdrant_client`` : gestion de la collection ``maintidoc_visual`` dans ``data/qdrant_db``.
    - ``maintidoc.security`` (``DOCUMENTS``, ``FAMILIES``) : validation RBAC des payloads.

Fonctionnalités implémentées :
    1. Contrôle de fraîcheur entre le cache CLIP et ``data/processed/images.json``.
    2. Vérification dimensionnelle ``(N, 512)`` et numérique (``np.isfinite`` : aucun NaN/Inf).
    3. Re-validation RBAC et génération d'identifiants UUIDv5 déterministes et uniques.
    4. Création (si absente) de la collection Cosinus et synchronisation upsert-puis-purge.
"""
# Bibliothèque standard : lecture du manifeste CLIP et des métadonnées d'extraction
import json
# Bibliothèque standard : chemins portables vers data/indices, data/processed et data/qdrant_db
from pathlib import Path
# Bibliothèque standard : UUIDv5 déterministe (espace de noms URL) pour l'idempotence des points
from uuid import NAMESPACE_URL, uuid5

# NumPy : lecture sécurisée de l'archive .npz et vérification de forme/finitude
import numpy as np
# Client Qdrant local et structures de données (PointStruct, VectorParams, Distance, filtres)
from qdrant_client import QdrantClient, models

# Liste blanche des documents approuvés et correspondance famille -> groupe d'accès RBAC
from maintidoc.security import DOCUMENTS, FAMILIES

# Répertoire central des données du projet
DATA = Path(__file__).resolve().parents[1] / "data"
# Collection Qdrant dédiée aux schémas encodés par CLIP ViT-B/32 (512 dimensions).
# Séparée de `maintidoc_text` (1024-dim BGE-M3) pour respecter la dimension propre à chaque
# espace latent et permettre un filtrage RBAC indépendant sur les payloads visuels.
COLLECTION = "maintidoc_visual"


def main():
    """Valide le cache CLIP et synchronise la collection Qdrant ``maintidoc_visual``.

    Objectif :
        Garantir que seuls des vecteurs CLIP valides, à jour et conformes aux règles RBAC sont
        importés dans Qdrant avec la métrique de similarité cosinus.

    Étapes :
        1. Compare ``clip_metadata.json`` à ``images.json`` pour bloquer tout cache obsolète.
        2. Charge les embeddings avec ``allow_pickle=False`` et contrôle leur forme ``(N, 512)``
           ainsi que l'absence de valeurs non finies (``NaN`` / ``±Inf``).
        3. Revérifie pour chaque figure que son ``document_id`` et son ``access_group`` sont
           autorisés dans ``DOCUMENTS``/``FAMILIES``.
        4. Construit les ``PointStruct`` Qdrant (UUIDv5 + vecteur + payload complet) et vérifie
           l'absence de doublons d'identifiants.
        5. Crée la collection (distance ``COSINE``) si nécessaire, effectue l'upsert synchrone
           (``wait=True``) puis supprime les anciens points absents de l'extraction courante.

    Exceptions possibles :
        - ``ValueError`` : cache obsolète, dimensions/valeurs vectorielles invalides, document
          ou groupe non autorisé, ou identifiants de figures dupliqués.
    """
    records = json.loads((DATA / "indices" / "clip_metadata.json").read_text(encoding="utf-8"))
    current = json.loads((DATA / "processed" / "images.json").read_text(encoding="utf-8"))
    # Sécurité de cohérence : interdit d'importer des vecteurs calculés sur un ancien jeu de figures
    if records != current:
        raise ValueError("Le cache CLIP est obsolète. Lancez index_images.py --rebuild.")
    # Sécurité anti-désérialisation : allow_pickle=False interdit l'exécution de code arbitraire
    # lors du chargement d'un fichier .npz potentiellement modifié.
    with np.load(DATA / "indices" / "clip_schemas.npz", allow_pickle=False) as archive:
        vectors = archive["embeddings"]
    # Vérifie que la matrice correspond exactement au nombre de figures, à la dimension 512 de
    # CLIP ViT-B/32, et ne contient ni NaN ni infini (qui fausseraient la distance cosinus).
    if not records or vectors.shape != (len(records), 512) or not np.isfinite(vectors).all():
        raise ValueError("Les vecteurs et les métadonnées CLIP ne correspondent pas.")
    # Contrôle RBAC : chaque figure doit appartenir à un manuel déclaré et au bon groupe d'accès
    for row in records:
        family = DOCUMENTS.get(row["document_id"])
        if not family or row["access_group"] != FAMILIES[family]:
            raise ValueError(f"Document ou groupe non autorisé : {row['document_id']}")
    # Construction des points Qdrant : le payload contient toutes les métadonnées de la figure
    # (document_id, access_group, page_number, element_id, image_path, image_sha256).
    points = [
        models.PointStruct(id=str(uuid5(NAMESPACE_URL, row["element_id"])),
                           vector=vector.tolist(), payload=row)
        for row, vector in zip(records, vectors, strict=True)
    ]
    if len({point.id for point in points}) != len(points):
        raise ValueError("Identifiants de figures dupliqués.")
    client = QdrantClient(path=str(DATA / "qdrant_db"))
    try:
        if not client.collection_exists(COLLECTION):
            # Distance COSINE : mesure l'angle entre vecteurs CLIP dans l'espace latent 512-dim
            # (sim_cos = (u · v) / (||u|| ||v||)), métrique standard pour l'apprentissage contrastif.
            client.create_collection(
                COLLECTION, vectors_config=models.VectorParams(size=vectors.shape[1],
                                                               distance=models.Distance.COSINE)
            )
        # Stratégie upsert-puis-purge synchrone (wait=True) : garantit la visibilité immédiate
        # des nouveaux schémas et supprime les figures qui n'existent plus dans le corpus.
        client.upsert(COLLECTION, points, wait=True)
        client.delete(COLLECTION, points_selector=models.FilterSelector(filter=models.Filter(
            must_not=[models.HasIdCondition(has_id=[point.id for point in points])],
        )), wait=True)
    finally:
        # Libère systématiquement le verrou de la base Qdrant embarquée
        client.close()
    print(f"{len(records)} vecteurs dans {COLLECTION}.")


if __name__ == "__main__":
    main()
