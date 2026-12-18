"""Encodage vectoriel visuel offline (CLIP ViT-B/32) des schémas techniques extraits.

Statut du fichier : Ingestion offline (exécuté hors-ligne après ``read_pdf.py`` et avant
``index_visual_qdrant.py`` ; jamais invoqué durant les requêtes utilisateurs).

Position dans l'architecture globale MaintiDoc :
    Étape 2 — Préparation de l'index visuel multimodal (cache vectoriel CLIP).
    Calcule les représentations vectorielles 512 dimensions des schémas techniques listés dans
    ``data/processed/images.json`` à l'aide du modèle **CLIP ViT-B/32** (local CPU ou cloud
    Roboflow), puis les sauvegarde dans le cache compressé ``data/indices/clip_schemas.npz``
    accompagné de son manifeste ``data/indices/clip_metadata.json``.

Appelants :
    Exécution CLI par l'administrateur du corpus (``--rebuild`` pour forcer le recalcul,
    ``--clip-provider local|roboflow`` pour choisir le fournisseur d'encodage).

Dépendances principales :
    - ``numpy`` : stockage compact en ``float32`` dans une archive compressée ``.npz``.
    - ``PIL.Image`` (Pillow) : lecture et conversion normalisée des figures en RGB.
    - ``sentence_transformers.SentenceTransformer`` (import paresseux en mode local) : exécution
      du modèle **CLIP ViT-B/32** (double encodeur texte/image projetant dans un espace latent
      commun de dimension 512).
    - ``maintidoc.roboflow_clip`` : alternative cloud pour l'encodage CLIP.

Fonctionnalités implémentées :
    1. Détection de cache à jour (comparaison exacte du manifeste avec ``images.json``).
    2. Contrôles de sécurité avant encodage : anti-traversée de chemin (``is_relative_to``) et
       vérification de l'empreinte cryptographique SHA-256 de chaque image extraite.
    3. Encodage CLIP avec normalisation L2 (permettant la similarité cosinus par produit scalaire).
    4. Persistance compressée sur disque prête pour l'import Qdrant (``index_visual_qdrant.py``).
"""
# Bibliothèque standard : gestion des arguments CLI (--rebuild, --clip-provider)
import argparse
# Bibliothèque standard : vérification d'intégrité SHA-256 des fichiers images sur disque
import hashlib
# Bibliothèque standard : lecture de images.json et écriture du manifeste clip_metadata.json
import json
# Bibliothèque standard : gestionnaire de contexte dynamique garantissant la fermeture propre
# de toutes les images PIL ouvertes en mémoire, même en cas d'exception.
from contextlib import ExitStack
# Bibliothèque standard : manipulation portable et sécurisée des chemins (resolve, is_relative_to)
from pathlib import Path

# NumPy : manipulation de matrices de vecteurs float32 et sérialisation compressée (.npz)
import numpy as np
# Pillow (PIL) : chargement et conversion colorimétrique des schémas techniques en RGB
from PIL import Image

# Constantes des fournisseurs CLIP, nom du modèle CLIP ViT-B/32 et client cloud Roboflow
from maintidoc import CLIP_PROVIDERS, IMAGE_EMBEDDING_MODEL, roboflow_clip

# Chemins pivots du dépôt (racine, corpus extrait, répertoire du cache d'indices)
ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
INDEX = ROOT / "data" / "indices"


def main():
    """Encode toutes les figures extraites avec CLIP et met à jour le cache ``.npz``.

    Objectif :
        Produire les embeddings visuels 512 dimensions normalisés (norme L2 = 1) de chaque
        schéma technique approuvé, après vérification stricte du chemin et du hash SHA-256.

    Étapes :
        1. Analyse des options CLI et lecture de ``data/processed/images.json``.
        2. Court-circuit si le cache ``clip_schemas.npz`` + ``clip_metadata.json`` correspond déjà
           exactement aux figures actuelles (sauf si ``--rebuild`` est demandé).
        3. Vérification de sécurité pour chaque image : appartenance au répertoire d'extraction
           (anti path-traversal) et correspondance avec ``image_sha256``.
        4. Encodage CLIP ViT-B/32 (local CPU ou Roboflow Cloud) en vecteurs ``float32``.
        5. Sauvegarde compressée dans ``data/indices/clip_schemas.npz`` et du manifeste JSON.

    Exceptions possibles :
        - ``ValueError`` : si aucune figure n'est présente, si un chemin sort du dossier autorisé
          ou si l'empreinte SHA-256 d'une image ne correspond plus à ``images.json``.
        - ``RuntimeError`` : si la clé ``ROBOFLOW_API_KEY`` est absente ou si l'API cloud échoue.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="Recalcule les vecteurs CLIP.")
    parser.add_argument("--clip-provider", choices=CLIP_PROVIDERS, default="local",
                        help="Encodeur CLIP pour l’indexation : local ou roboflow (Cloud).")
    args = parser.parse_args()
    records = json.loads((PROCESSED / "images.json").read_text(encoding="utf-8"))
    if not records:
        raise ValueError("Aucune figure extraite à indexer.")
    vectors_path = INDEX / "clip_schemas.npz"
    manifest_path = INDEX / "clip_metadata.json"
    # Idempotence : si les métadonnées (y compris les SHA-256) sont identiques au dernier build,
    # on évite un recalcul CLIP coûteux sur CPU.
    if not args.rebuild and vectors_path.is_file() and manifest_path.is_file():
        if json.loads(manifest_path.read_text(encoding="utf-8")) == records:
            print(f"Cache CLIP déjà à jour ({len(records)} figures).")
            return

    # ExitStack garantit que chaque objet PIL.Image converti en RGB sera fermé en fin de bloc
    with ExitStack() as stack:
        image_paths = []
        images = []
        for row in records:
            # Sécurité anti-path-traversal : résout le chemin canonique et vérifie qu'il reste
            # strictement confiné dans data/processed/images/.
            path = (ROOT / row["image_path"]).resolve()
            if not path.is_relative_to((PROCESSED / "images").resolve()):
                raise ValueError(f"Figure hors du dossier d’extraction : {row['element_id']}")
            # Contrôle d'intégrité cryptographique : détecte toute modification manuelle ou
            # corruption du fichier image depuis son extraction par read_pdf.py.
            with path.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != row["image_sha256"]:
                    raise ValueError(f"Figure modifiée : {row['element_id']}. Relancez read_pdf.py.")
            image_paths.append(path)
            if args.clip_provider == "local":
                # CLIP attend des images RGB 3 canaux (élimine palettes indexées, niveaux de gris
                # ou canal alpha susceptibles de faire échouer le préprocesseur ViT).
                with Image.open(path) as image:
                    images.append(stack.enter_context(image.convert("RGB")))
        if args.clip_provider == "roboflow":
            if not roboflow_clip.is_configured():
                raise RuntimeError("ROBOFLOW_API_KEY est requis dans .env pour --clip-provider roboflow.")
            encoded = []
            for path in image_paths:
                # Le module roboflow_clip renvoie des vecteurs 512-dim normalisés L2
                vec = roboflow_clip.embed_image(path.read_bytes())
                if vec is None:
                    raise RuntimeError(f"Échec de l’encodage Roboflow CLIP pour {path.name}.")
                encoded.append(vec)
            vectors = np.asarray(encoded, dtype=np.float32)
        else:
            # Import paresseux pour éviter de charger PyTorch/Transformers si le mode cloud est utilisé.
            # CLIP ViT-B/32 : Vision Transformer (patchs 32x32) entraîné par apprentissage
            # contrastif texte-image, projetant images et descriptions dans un espace commun 512-dim.
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(IMAGE_EMBEDDING_MODEL, device="cpu")
            # normalize_embeddings=True applique une normalisation L2 (v / ||v||_2) :
            # chaque vecteur appartient à la sphère unité, ce qui rend le produit scalaire
            # strictement égal à la similarité cosinus cos(u, v) = u · v.
            vectors = np.asarray(model.encode(images, normalize_embeddings=True, show_progress_bar=True),
                                 dtype=np.float32)

    INDEX.mkdir(parents=True, exist_ok=True)
    # Archive NumPy compressée (.npz) : réduit l'empreinte disque et se recharge sans pickle
    np.savez_compressed(vectors_path, embeddings=vectors)
    manifest_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Cache CLIP : {len(records)} figures. Lancez index_visual_qdrant.py pour l’import.")


if __name__ == "__main__":
    main()
