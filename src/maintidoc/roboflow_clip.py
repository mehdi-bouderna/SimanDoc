"""Embeddings multimodaux CLIP ViT-B-32 (512 dim) via l'API cloud Roboflow Inference.

Rôle dans MaintiDoc/SIMANDOC :
    Fournisseur cloud optionnel d'embeddings visuels et texte-image CLIP (statut : optionnel cloud).
    Projette dans un même espace vectoriel de 512 dimensions à la fois les questions textuelles
    et les photos terrain des techniciens, afin d'interroger la collection visuelle Qdrant
    `maintidoc_visual` sans charger le modèle PyTorch CLIP localement en RAM.

Position dans l'architecture et la feuille de route :
    - Étape 2 : indexation visuelle optionnelle (`scripts/index_images.py`) des figures PDF.
    - Étape 3 & 7 : encodage multimodal de la requête (`encode_query`) dans `rag_worker.py` et
      `live_call.py` lorsque le fournisseur `roboflow` est actif (avec repli sur CLIP local).

Fichiers appelants :
    - `scripts/rag_worker.py` (`encode_query`, `is_configured`)
    - `scripts/index_images.py` (`embed_image`)
    - `scripts/live_call.py` (`encode_query`, `is_configured`)
    - `scripts/app_streamlit.py`, `scripts/web_api.py`, `scripts/telegram_bot.py`,
      `scripts/whatsapp_bot.py` (`is_configured`)
    - `tests/test_workflows.py`

Dépendances :
    - Interne : `maintidoc.cloud_backend.read_settings`.
    - Externe : `numpy` (normalisation L2 en `float32`, vérification de finitude, moyenne vectorielle).
    - Bibliothèque standard : `http.client.HTTPSConnection` (hôte figé `infer.roboflow.com`),
      `base64`, `json`, `urllib.parse.quote` (encodage sûr de `api_key` dans la query string).

Principales fonctionnalités :
    - Encodage texte CLIP (`embed_text`) et image CLIP (`embed_image`) normalisés L2 (512 dim).
    - Fusion multimodale requête + photo (`encode_query`) : moyenne normalisée L2 des vecteurs
      texte et image dans l'espace partagé CLIP ViT-B-32 pour retrouver les schémas pertinents.

Moment d'intervention dans le cycle de vie :
    Pendant la phase de recherche visuelle du pipeline RAG (`maintidoc_visual` dans Qdrant),
    dès qu'une question nécessite des figures ou s'accompagne d'une photo terrain.
"""
# Encodage Base64 de la photo JPEG nettoyée avant envoi dans le JSON Roboflow.
import base64
# Client HTTPS direct sans redirection automatique vers l'hôte unique `infer.roboflow.com`.
import http.client
import json
# Échappement URL strict de la clé API dans le paramètre de requête `?api_key=...`.
from urllib.parse import quote

# Calculs vectoriels `float32`, vérification NaN/Inf et normalisation L2 pour similarité cosinus Qdrant.
import numpy as np

from maintidoc.cloud_backend import read_settings

# Hôte officiel de l'API Roboflow Inference (codé en dur contre tout détournement SSRF).
HOST = "infer.roboflow.com"
# Architecture CLIP alignée avec `IMAGE_EMBEDDING_MODEL` (`clip-ViT-B-32`) pour la compatibilité d'index.
DEFAULT_CLIP_VERSION = "ViT-B-32"
# Dimension exacte des embeddings ViT-B-32 stockés dans la collection Qdrant `maintidoc_visual`.
EMBEDDING_DIM = 512
SETTINGS = ("ROBOFLOW_API_KEY", "ROBOFLOW_CLIP_VERSION")


def settings() -> dict[str, str]:
    """Lit la clé API Roboflow et la version CLIP depuis `.env` et l'environnement."""
    return read_settings(SETTINGS)


def is_configured(config: dict[str, str] | None = None) -> bool:
    """Indique si une clé `ROBOFLOW_API_KEY` non vide est disponible."""
    cfg = config if config is not None else settings()
    return bool(cfg.get("ROBOFLOW_API_KEY"))


def _normalize(raw) -> np.ndarray | None:
    """Valide la dimension (512) et la finitude d'un embedding CLIP puis applique une normalisation L2.

    Justification mathématique :
        La normalisation L2 (v_norm = v / ||v||_2) garantit une échelle identique entre
        embeddings texte, embeddings image et vecteurs indexés dans Qdrant (distance cosinus).
    """
    if not isinstance(raw, list) or len(raw) != EMBEDDING_DIM:
        return None
    vec = np.asarray(raw, dtype=np.float32)
    if not np.isfinite(vec).all():
        return None
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else None


def _post(path: str, body: dict, *, api_key: str, timeout: float) -> np.ndarray | None:
    """Envoie un POST JSON vers un endpoint CLIP Roboflow et renvoie le premier vecteur normalisé.

    Sécurité et robustesse :
        - Hôte TLS figé (`HOST`), lecture bornée à `262_144` octets (256 Kio), fermeture garantie
          de la connexion dans `finally`.
        - Retourne `None` sur toute erreur HTTP/réseau/format afin de permettre un repli transparent
          vers le modèle CLIP local.
    """
    payload = json.dumps(body)
    connection = http.client.HTTPSConnection(HOST, timeout=timeout)
    try:
        connection.request(
            "POST",
            f"{path}?api_key={quote(api_key, safe='')}",
            body=payload,
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        if response.status != 200:
            return None
        data = json.loads(response.read(262_144))
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or not embeddings:
            return None
        return _normalize(embeddings[0])
    except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError):
        return None
    finally:
        connection.close()


def embed_text(text: str, *, timeout: float = 30.0, config: dict[str, str] | None = None) -> np.ndarray | None:
    """Encode une requête textuelle dans l'espace multimodal CLIP ViT-B-32 (512 dim, norme L2 = 1)."""
    cfg = config if config is not None else settings()
    api_key = cfg.get("ROBOFLOW_API_KEY", "")
    if not api_key:
        return None
    version = cfg.get("ROBOFLOW_CLIP_VERSION") or DEFAULT_CLIP_VERSION
    return _post("/clip/embed_text", {"text": text, "clip_version_id": version}, api_key=api_key, timeout=timeout)


def embed_image(image_bytes: bytes, *, timeout: float = 30.0, config: dict[str, str] | None = None) -> np.ndarray | None:
    """Encode une image (photo normalisée ou figure PDF) dans l'espace CLIP ViT-B-32 (512 dim, norme L2 = 1)."""
    cfg = config if config is not None else settings()
    api_key = cfg.get("ROBOFLOW_API_KEY", "")
    if not api_key:
        return None
    version = cfg.get("ROBOFLOW_CLIP_VERSION") or DEFAULT_CLIP_VERSION
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return _post(
        "/clip/embed_image",
        {"image": {"type": "base64", "value": encoded}, "clip_version_id": version},
        api_key=api_key,
        timeout=timeout,
    )


def encode_query(
    question: str,
    photo: bytes | None = None,
    *,
    timeout: float = 30.0,
    config: dict[str, str] | None = None,
) -> np.ndarray | None:
    """Encode une question texte et (optionnellement) une photo terrain dans l'espace CLIP 512 dim.

    Algorithme de fusion multimodale :
        1. Calcule le vecteur texte normalisé L2 `text_vec`.
        2. Si aucune photo n'est jointe, retourne directement `text_vec` (recherche texte -> schémas).
        3. Si une photo est jointe, calcule `image_vec` (norme L2 = 1), puis fusionne par moyenne
           arithmétique `(text_vec + image_vec) / 2.0` suivie d'une re-normalisation L2 pour
           rester sur la sphère unité (similarité cosinus optimale dans Qdrant).
        4. En cas d'annulation vectorielle dégénérée (`norm == 0`), retombe sur `text_vec`.

    Paramètres :
        question (str) : question du technicien.
        photo (bytes | None) : photo terrain préalablement assainie par `photos.validated_photo`.
        timeout (float) : délai maximal par appel HTTP.
        config (dict[str, str] | None) : configuration optionnelle.

    Retour :
        np.ndarray | None : vecteur `float32` unitaire de dimension 512, ou `None` en cas d'échec.
    """
    cfg = config if config is not None else settings()
    text_vec = embed_text(question, timeout=timeout, config=cfg)
    if text_vec is None:
        return None
    if not photo:
        return text_vec
    image_vec = embed_image(photo, timeout=timeout, config=cfg)
    if image_vec is None:
        return None
    # Fusion équitable (50 % texte / 50 % image) suivie d'une projection sur la sphère unité L2.
    combined = (text_vec + image_vec) / 2.0
    norm = float(np.linalg.norm(combined))
    return combined / norm if norm > 0 else text_vec
