"""Validation, assainissement (suppression EXIF) et normalisation des photos terrain avant inférence VLM/CLIP.

Rôle dans MaintiDoc/SIMANDOC :
    Sas de sécurité multimodale (statut : actif cœur). Nettoie et ré-encode toute image fournie
    par un technicien (panneau électrique, voyant LED, plaque signalétique) avant qu'elle ne soit
    stockée en session, encodée par CLIP ou transmise à un VLM.

Position dans l'architecture et la feuille de route :
    - Étape 1 & 3 : sécurise l'entrée visuelle du pipeline RAG multimodal (limite 5 Mio, 16 MP,
      redimensionnement 1280 px, suppression des métadonnées sensibles EXIF/GPS/commentaires).
    - Étape 5 & 6 : appliqué uniformément aux uploads Web/Streamlit, aux photos Telegram/WhatsApp
      et aux jeux de test du banc d'évaluation.

Fichiers appelants :
    - `scripts/mcp_workflow.py` (`start_request` — validation à l'entrée du pipeline)
    - `scripts/benchmark_maintidoc.py`, `scripts/eval_local_sample.py`

Dépendances :
    - `io.BytesIO` (bibliothèque standard) : traitement intégralement en mémoire sans écriture
      temporaire de fichiers non vérifiés sur disque.
    - `PIL.Image` (Pillow) : décodeur d'images éprouvé, filtrage strict des formats (`PNG`, `JPEG`)
      et protection native contre les bombes de décompression (`DecompressionBombError`).
    - `maintidoc.security` (`PHOTO_BYTES = 5 Mio`, `PHOTO_PIXELS = 16 MP`).

Principales fonctionnalités :
    - Vérification de taille brute (<= 5 Mio) et de résolution (<= 16 mégapixels, image fixe unique).
    - Ré-encodage complet en JPEG RGB (qualité 85, côté maximal 1280 px) après effacement de
      `image.info` : détruit toute métadonnée EXIF (GPS, modèle de téléphone, auteur) ainsi que
      d'éventuelles charges utiles polyglottes ou commentaires injectés dans le fichier source.

Moment d'intervention dans le cycle de vie :
    Immédiatement à la réception d'une photo utilisateur dans `start_request()`, avant même
    l'orchestration LangGraph, l'encodage CLIP ou la mise en cache de session.
"""
# Tampon binaire en mémoire évitant tout fichier temporaire non fiable sur le système de fichiers.
from io import BytesIO

# Bibliothèque Pillow : décodage contrôlé (liste blanche PNG/JPEG), conversion RGB et ré-encodage propre.
from PIL import Image

from maintidoc.security import PHOTO_BYTES, PHOTO_PIXELS


def validated_photo(data: bytes) -> bytes:
    """Valide, assainit et normalise une photo brute en JPEG RGB <= 1280x1280 sans métadonnées EXIF.

    Étapes clés :
        1. Contrôle du type `bytes` et de la taille brute (0 < len <= 5 Mio).
        2. Ouverture restreinte aux seuls formats `PNG` et `JPEG` (bloque SVG/GIF/TIFF/BMP).
        3. Contrôle anti-DoS mémoire : rejette toute image dépassant 16 mégapixels (`PHOTO_PIXELS`)
           ou multi-frames/animée (`n_frames != 1`).
        4. Chargement complet des pixels (`image.load()`), conversion RGB (aplatit la transparence
           PNG), redimensionnement homothétique dans un carré de 1280x1280 px (`thumbnail` conserve
           le ratio d'aspect et reste optimal pour CLIP et les VLM).
        5. Vidage de `clean.info` et ré-encodage JPEG (qualité 85) : supprime 100 % des balises
           EXIF/XMP/IPTC (confidentialité GPS/appareil) et neutralise les fichiers polyglottes.

    Paramètres :
        data (bytes) : octets bruts de la photo envoyée par l'utilisateur.

    Retour :
        bytes : image JPEG normalisée et nettoyée, prête pour la session et l'inférence.

    Exceptions :
        ValueError : si la taille, les dimensions, le nombre de frames ou le format sont invalides,
        ou en cas de bombe de décompression (`DecompressionBombError`).

    Appelants :
        `scripts/mcp_workflow.py`, `scripts/benchmark_maintidoc.py`, `scripts/eval_local_sample.py`.
    """
    if not isinstance(data, bytes) or not 0 < len(data) <= PHOTO_BYTES:
        raise ValueError("La photo doit faire au maximum 5 Mio.")
    try:
        # Restreint Pillow aux seuls codecs PNG et JPEG pour réduire la surface d'attaque des décodeurs.
        with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as image:
            # Protection anti-DoS RAM : vérifie la surface totale en pixels et rejette les images animées.
            if image.width * image.height > PHOTO_PIXELS or getattr(image, "n_frames", 1) != 1:
                raise ValueError("Dimensions ou animation non prises en charge.")
            # Force le décodage immédiat pour détecter une image tronquée ou corrompue avant traitement.
            image.load()
            clean = image.convert("RGB")
            # Plafonne la résolution à 1280 px max de côté (suffisant pour lire une LED ou une référence CPU,
            # tout en maîtrisant la bande passante base64 et les tokens visuels du VLM).
            clean.thumbnail((1280, 1280))
            # Purge explicite des métadonnées (EXIF, GPS, ICC, commentaires textuels) avant ré-encodage.
            clean.info.clear()
            output = BytesIO()
            clean.save(output, format="JPEG", quality=85)
            return output.getvalue()
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError("Photo PNG ou JPEG invalide.") from error
