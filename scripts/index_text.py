"""Indexation vectorielle offline du corpus textuel (texte, tableaux, OCR) dans Qdrant.

Statut du fichier : Ingestion offline (exécuté hors-ligne après ``read_pdf.py`` ; jamais invoqué
au moment des requêtes utilisateurs).

Position dans l'architecture globale MaintiDoc :
    Étape 2 — Construction de l'index vectoriel textuel (collection Qdrant ``maintidoc_text``).
    Transforme les extraits structurés issus de ``data/processed/{texts,tables,ocr}.json`` en
    ``TextNode`` LlamaIndex, calcule leurs vecteurs denses 1024 dimensions avec **BGE-M3** (en
    local CPU ou via Cloudflare Workers AI) puis met à jour Qdrant de manière atomique
    (upsert des nouveaux vecteurs puis suppression des points obsolètes).

Appelants :
    Exécution CLI par l'administrateur du corpus (option ``--rebuild`` pour rafraîchir une
    collection existante, ``--bge-provider local|cloudflare`` pour choisir l'encodeur).

Dépendances principales :
    - ``llama_index`` (``TextNode``, ``MetadataMode``, ``HuggingFaceEmbedding``,
      ``QdrantVectorStore``) : modélisation des nœuds documentaires et intégration Qdrant.
    - ``qdrant_client`` : client embarqué sur disque (``data/qdrant_db``) et filtres Qdrant.
    - Modèle d'embedding **BAAI/bge-m3** (bi-encodeur multilingue 1024-dim, FR/EN technique) ou
      service cloud ``maintidoc.cloudflare_bge``.
    - ``maintidoc.security`` (``DOCUMENTS``, ``FAMILIES``) : validation RBAC avant indexation.

Fonctionnalités implémentées :
    1. Chargement et validation d'intégrité/RBAC des fichiers ``texts.json``, ``tables.json`` et
       ``ocr.json`` (contrôle d'unicité des ``element_id``).
    2. Création de ``TextNode`` avec identifiants déterministes UUIDv5 et masquage des métadonnées
       purement techniques lors du calcul d'embedding.
    3. Encodage vectoriel dense BGE-M3 (local CPU ou par lots de 32 via Cloudflare).
    4. Mise à jour sans coupure de ``maintidoc_text`` (upsert puis purge des points supprimés).
"""
# Bibliothèque standard : parsing des options CLI (--rebuild, --bge-provider)
import argparse
# Bibliothèque standard : lecture des corpus JSON produits par read_pdf.py
import json
# Bibliothèque standard : chemins portables vers data/processed et data/qdrant_db
from pathlib import Path
# Bibliothèque standard : génération d'UUIDv5 déterministes (SHA-1 sur espace de noms DNS)
# afin qu'un même element_id produise toujours exactement le même identifiant de point Qdrant.
from uuid import NAMESPACE_DNS, uuid5

# LlamaIndex :
# - TextNode : unité documentaire combinant texte, métadonnées, vecteur et relations de provenance
# - MetadataMode : contrôle quelles métadonnées sont concaténées au texte lors de l'embedding
# - NodeRelationship / RelatedNodeInfo : relie chaque nœud à son document source parent
from llama_index.core.schema import MetadataMode, NodeRelationship, RelatedNodeInfo, TextNode
# Wrapper LlamaIndex chargeant un modèle d'embedding HuggingFace (ici BAAI/bge-m3) en local
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
# Connecteur LlamaIndex <-> Qdrant pour insérer des TextNode (vecteurs + payloads normalisés)
from llama_index.vector_stores.qdrant import QdrantVectorStore
# Client officiel Qdrant (mode local embarqué sur disque) et modèles de filtres de suppression
from qdrant_client import QdrantClient, models

# Constantes de configuration du projet et client Cloudflare Workers AI pour BGE-M3
from maintidoc import BGE_PROVIDERS, TEXT_EMBEDDING_MODEL, cloudflare_bge
# Liste blanche des documents approuvés et table de correspondance famille -> groupe RBAC
from maintidoc.security import DOCUMENTS, FAMILIES

# Répertoire racine des données (data/processed/, data/qdrant_db/)
DATA = Path(__file__).resolve().parents[1] / "data"
# Nom de la collection Qdrant dédiée aux embeddings textuels BGE-M3 (1024 dimensions).
# Elle est séparée de `maintidoc_visual` (512 dimensions CLIP) car les espaces vectoriels diffèrent.
COLLECTION = "maintidoc_text"


def load_nodes():
    """Charge et valide les enregistrements JSON extraits pour construire les ``TextNode``.

    Objectif :
        Lire les trois modalités textuelles (``texts.json``, ``tables.json`` et ``ocr.json`` si
        présent), revérifier la conformité RBAC de chaque document et bâtir la liste des
        ``TextNode`` LlamaIndex prêts pour la vectorisation.

    Paramètres :
        Aucun (lit directement dans ``DATA / "processed"``).

    Retour :
        list[TextNode] : liste des nœuds documentaires dotés de leurs métadonnées filtrables
        et de leurs identifiants UUIDv5 déterministes.

    Appelants :
        ``main()`` lors de la création ou de la reconstruction de la collection Qdrant.

    Exceptions possibles :
        - ``ValueError`` : si un document ou un groupe d'accès n'est pas autorisé dans
          ``DOCUMENTS``/``FAMILIES``, si un ``element_id`` est dupliqué, ou si aucun élément
          n'est disponible (rappel d'exécuter ``read_pdf.py`` d'abord).

    Justification technique :
        Exclure ``access_group`` et ``element_id`` de l'embedding (``excluded_embed_metadata_keys``)
        évite de polluer la représentation sémantique avec des identifiants administratifs, tout
        en les conservant dans le payload Qdrant pour le filtrage RBAC strict à la requête.
    """
    nodes = []
    # Ensemble de déduplication garantissant l'unicité stricte des identifiants dans le corpus
    element_ids = set()
    for filename in ("texts.json", "tables.json", "ocr.json"):
        path = DATA / "processed" / filename
        # ocr.json est facultatif si l'extraction n'a pas encore généré ce fichier
        if filename == "ocr.json" and not path.exists():
            continue
        for row in json.loads(path.read_text(encoding="utf-8")):
            # Contrôle de sécurité RBAC (défense en profondeur) : vérifie que les JSON n'ont pas
            # été altérés pour exposer un document non approuvé ou changer son groupe d'accès.
            family = DOCUMENTS.get(row["document_id"])
            if not family or row["access_group"] != FAMILIES[family]:
                raise ValueError(f"Document ou groupe non autorisé dans {filename} : {row['document_id']}")
            if not row["text"].strip():
                continue
            element_id = row["element_id"]
            if element_id in element_ids:
                raise ValueError(f"Identifiant d’élément dupliqué : {element_id}")
            element_ids.add(element_id)
            # Métadonnées stockées dans le payload Qdrant : servent au filtrage RBAC
            # (equipment_family, access_group), à la citation exacte (document_id, page_number,
            # element_id) et au contrôle d'obsolescence (document_sha256).
            metadata = {key: row[key] for key in (
                "document_id", "equipment_family", "access_group", "page_number",
                "element_id", "document_sha256", "modality",
            )}
            # uuid5(NAMESPACE_DNS, element_id) : ID déterministe permettant l'upsert idempotent
            nodes.append(TextNode(
                id_=str(uuid5(NAMESPACE_DNS, element_id)), text=row["text"].strip(), metadata=metadata,
                excluded_embed_metadata_keys=["access_group", "element_id"],
                relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id=row["document_id"])},
            ))
    if not nodes:
        raise ValueError("Aucun élément à indexer. Lancez d’abord read_pdf.py.")
    return nodes


def main():
    """Point d'entrée CLI : calcule les embeddings BGE-M3 et synchronise Qdrant.

    Objectif :
        Orchestrer la vectorisation du corpus textuel (en local CPU ou via Cloudflare BGE-M3)
        et mettre à jour la collection Qdrant ``maintidoc_text`` sans laisser de vecteurs
        orphelins.

    Étapes :
        1. Analyse des options ``--rebuild`` et ``--bge-provider``.
        2. Ouverture du client Qdrant local (``data/qdrant_db``) et vérification d'existence.
        3. Chargement des ``TextNode`` et formatage du texte à vectoriser (``MetadataMode.EMBED``).
        4. Calcul des vecteurs denses BGE-M3 (dimension 1024) en local ou par lots de 32 (Cloud).
        5. Upsert des nouveaux points via ``QdrantVectorStore.add`` puis suppression des points
           qui ne figurent plus dans la nouvelle extraction (stratégie upsert-puis-prune).

    Exceptions possibles :
        - ``RuntimeError`` : si les identifiants Cloudflare manquent ou si un lot échoue.
        - ``ValueError`` : propagée depuis ``load_nodes()`` en cas de corpus invalide.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="Met à jour la collection texte existante.")
    parser.add_argument("--bge-provider", choices=BGE_PROVIDERS, default="local",
                        help="Encodeur BGE-M3 pour l’indexation : local ou cloudflare.")
    args = parser.parse_args()
    # Client Qdrant en mode embarqué local (stockage SQLite/fichiers dans data/qdrant_db) :
    # aucun serveur réseau externe requis, idéal pour un déploiement autonome ou une démo.
    client = QdrantClient(path=str(DATA / "qdrant_db"))
    try:
        # Protège l'index existant contre un recalcul coûteux accidentel sans --rebuild
        if client.collection_exists(COLLECTION) and not args.rebuild:
            print(f"{COLLECTION} existe déjà. Utilisez --rebuild après une nouvelle extraction.")
            return
        nodes = load_nodes()
        # MetadataMode.EMBED inclut les métadonnées pertinentes (ex. : document_id, famille)
        # dans la chaîne encodée, tout en respectant excluded_embed_metadata_keys.
        texts = [node.get_content(metadata_mode=MetadataMode.EMBED) for node in nodes]
        if args.bge_provider == "cloudflare":
            if not cloudflare_bge.is_configured():
                raise RuntimeError("CLOUDFLARE_ACCOUNT_ID et CLOUDFLARE_API_TOKEN sont requis dans .env.")
            embeddings = []
            # Découpage par lots de 32 textes pour respecter les limites de payload de l'API Cloud
            for start in range(0, len(texts), 32):
                batch = cloudflare_bge.embed_texts(texts[start:start + 32], timeout=60.0)
                if batch is None:
                    raise RuntimeError(f"Échec de l’encodage Cloudflare BGE-M3 (lot {start}).")
                embeddings.extend(vec.tolist() for vec in batch)
        else:
            # Architecture Bi-Encodeur BGE-M3 (BAAI/bge-m3, 1024 dimensions, multilingue FR/EN) :
            # encode chaque document indépendamment afin de permettre une recherche rapide par
            # similarité cosinus au runtime.
            model = HuggingFaceEmbedding(model_name=TEXT_EMBEDDING_MODEL, device="cpu")
            embeddings = model.get_text_embedding_batch(texts, show_progress_bar=True)
        # Association stricte (strict=True) entre chaque TextNode et son vecteur calculé
        for node, vector in zip(nodes, embeddings, strict=True):
            node.embedding = vector

        # Stratégie « upsert puis purge » : on insère/met à jour d'abord tous les nouveaux vecteurs
        # avant de supprimer les points dont l'ID ne fait plus partie du corpus courant. Cela
        # garantit qu'en cas d'échec en cours d'opération, la collection ne reste jamais vide.
        # Upsert the new vectors before removing elements no longer in the corpus.
        store = QdrantVectorStore(client=client, collection_name=COLLECTION)
        point_ids = store.add(nodes)
        client.delete(COLLECTION, points_selector=models.FilterSelector(filter=models.Filter(
            must_not=[models.HasIdCondition(has_id=point_ids)],
        )), wait=True)
        print(f"{client.count(COLLECTION, exact=True).count} vecteurs dans {COLLECTION}.")
    finally:
        # Libère toujours le verrou sur le stockage local Qdrant (important sous Windows)
        client.close()


if __name__ == "__main__":
    main()
