"""Embeddings textuels BGE-M3 (1024 dim) et reranking cross-encoder via Cloudflare Workers AI.

Rôle dans MaintiDoc/SIMANDOC :
    Fournisseur cloud optionnel d'embeddings denses et de reranking (statut : optionnel cloud).
    Permet de déporter hors du CPU local le calcul des vecteurs BGE-M3 (`@cf/baai/bge-m3`,
    1024 dimensions, strictement compatible avec l'espace vectoriel de la collection Qdrant
    `maintidoc_text`) ainsi que le réordonnancement des passages (`@cf/baai/bge-reranker-base`),
    réduisant la latence RAG de plusieurs secondes sur poste sans GPU.

Position dans l'architecture et la feuille de route :
    - Étape 2 : accélération optionnelle de l'indexation texte (`scripts/index_text.py`).
    - Étape 3 & 7 : encodage de la requête utilisateur et reranking en ligne dans `rag_worker.py`
      et `live_call.py` lorsque le fournisseur `cloudflare` est sélectionné.

Fichiers appelants :
    - `scripts/rag_worker.py` (`embed_text`, `rerank`, `is_configured`)
    - `scripts/index_text.py` (`embed_texts`)
    - `scripts/live_call.py` (`embed_text`, `is_configured`)
    - `scripts/app_streamlit.py`, `scripts/web_api.py`, `scripts/telegram_bot.py`,
      `scripts/whatsapp_bot.py` (`is_configured`)
    - `tests/test_workflows.py`

Dépendances :
    - Interne : `maintidoc.cloud_backend.read_settings`.
    - Externe : `numpy` (conversion `float32`, vérification de finitude NaN/Inf et normalisation L2).
    - Bibliothèque standard : `http.client.HTTPSConnection` (hôte figé `api.cloudflare.com`),
      `json`, `re` (validation stricte de l'identifiant de compte hexadécimal sur 32 caractères).

Principales fonctionnalités :
    - Encodage batch (`embed_texts`) et unitaire (`embed_text`) dans l'espace BGE-M3 1024 dim,
      avec normalisation L2 systématique (pour que le produit scalaire coïncide avec la similarité
      cosinus utilisée par Qdrant).
    - Reranking sémantique (`rerank`) retournant la permutation d'indices triée par pertinence
      décroissante, avec garantie de complétude (tous les indices présents sans doublon).

Moment d'intervention dans le cycle de vie :
    Pendant la phase de récupération vectorielle (encodage de la requête) puis juste après la
    fusion hybride (reranking des top-K candidats avant envoi au LLM de synthèse).
"""
# Client HTTPS direct vers `api.cloudflare.com` (sans redirection automatique ni proxy caché).
import http.client
import json
# Validation syntaxique stricte du `CLOUDFLARE_ACCOUNT_ID` avant interpolation dans le chemin URL.
import re

# Calcul vectoriel optimisé (float32, détection NaN/Inf, norme euclidienne L2).
import numpy as np

from maintidoc.cloud_backend import read_settings

# Hôte API officiel Cloudflare (codé en dur contre toute redirection SSRF).
HOST = "api.cloudflare.com"
# Modèle BGE-M3 multilingue (BAAI) produisant des vecteurs denses de 1024 dimensions compatibles Qdrant.
MODEL = "@cf/baai/bge-m3"
# Modèle cross-encoder évaluant conjointement la paire (requête, passage) pour affiner le classement top-K.
RERANKER_MODEL = "@cf/baai/bge-reranker-base"
# Dimension fixe de l'espace vectoriel BGE-M3 (doit correspondre exactement à la collection Qdrant `maintidoc_text`).
EMBEDDING_DIM = 1024
# Motif anti-injection d'URL : un Account ID Cloudflare est toujours exactement 32 caractères hexadécimaux.
ACCOUNT_ID_PATTERN = re.compile(r"[0-9a-fA-F]{32}")
SETTINGS = ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN")


def settings() -> dict[str, str]:
    """Lit les identifiants Cloudflare Workers AI depuis `.env` et l'environnement."""
    return read_settings(SETTINGS)


def is_configured(config: dict[str, str] | None = None) -> bool:
    """Vérifie qu'un identifiant de compte valide (32 hex) et un jeton API Cloudflare sont présents."""
    cfg = config if config is not None else settings()
    return bool(
        ACCOUNT_ID_PATTERN.fullmatch(cfg.get("CLOUDFLARE_ACCOUNT_ID", ""))
        and cfg.get("CLOUDFLARE_API_TOKEN")
    )


def _normalize(raw) -> np.ndarray | None:
    """Valide un vecteur brut (1024 dim, valeurs finies) et applique une normalisation L2 unitaire.

    Justification mathématique :
        La normalisation L2 (v_norm = v / ||v||_2) projette chaque embedding sur la sphère
        unité en `float32`. Dans Qdrant, la similarité cosinus entre deux vecteurs unitaires
        se réduit alors à un simple produit scalaire, et garantit une compatibilité parfaite avec
        les vecteurs BGE-M3 calculés localement (`normalize_embeddings=True`).
    """
    if not isinstance(raw, list) or len(raw) != EMBEDDING_DIM:
        return None
    vec = np.asarray(raw, dtype=np.float32)
    # Rejette tout vecteur corrompu contenant `NaN` ou `+/-Inf` avant indexation ou recherche.
    if not np.isfinite(vec).all():
        return None
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else None


def embed_texts(
    texts: list[str],
    *,
    timeout: float = 30.0,
    config: dict[str, str] | None = None,
) -> list[np.ndarray] | None:
    """Calcule les embeddings BGE-M3 (1024 dim, normalisés L2) d'un lot de textes via Cloudflare.

    Paramètres :
        texts (list[str]) : liste de requêtes ou de passages à vectoriser en un seul appel HTTP.
        timeout (float) : délai réseau maximal en secondes.
        config (dict[str, str] | None) : surcharge optionnelle de configuration (utile en test).

    Retour :
        list[np.ndarray] | None : liste de vecteurs `float32` unitaires de même longueur que `texts`,
        ou `None` si l'API échoue ou renvoie un format inattendu (permet le repli sur BGE-M3 local).
    """
    if not texts:
        return []
    cfg = config if config is not None else settings()
    account_id = cfg.get("CLOUDFLARE_ACCOUNT_ID", "")
    token = cfg.get("CLOUDFLARE_API_TOKEN", "")
    # Empêche toute injection de chemin (`/../../`) via un `CLOUDFLARE_ACCOUNT_ID` malformé.
    if not ACCOUNT_ID_PATTERN.fullmatch(account_id) or not token:
        return None
    payload = json.dumps({"text": texts}, ensure_ascii=False).encode("utf-8")
    connection = http.client.HTTPSConnection(HOST, timeout=timeout)
    try:
        connection.request(
            "POST",
            f"/client/v4/accounts/{account_id}/ai/run/{MODEL}",
            body=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
        )
        response = connection.getresponse()
        if response.status != 200:
            return None
        # Plafonne la lecture à 8 Mio (suffisant pour un batch de vecteurs 1024 dim en JSON).
        body = json.loads(response.read(8 * 1024 * 1024))
        if not body.get("success"):
            return None
        rows = (body.get("result") or {}).get("data")
        if not isinstance(rows, list) or len(rows) != len(texts):
            return None
        vectors = []
        for row in rows:
            vec = _normalize(row)
            if vec is None:
                return None
            vectors.append(vec)
        return vectors
    except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError):
        return None
    finally:
        connection.close()


def embed_text(
    text: str,
    *,
    timeout: float = 30.0,
    config: dict[str, str] | None = None,
) -> np.ndarray | None:
    """Raccourci pour vectoriser une unique requête utilisateur dans l'espace BGE-M3 (1024 dim)."""
    vectors = embed_texts([text], timeout=timeout, config=config)
    return vectors[0] if vectors else None


def rerank(
    query: str,
    documents: list[str],
    *,
    timeout: float = 30.0,
    config: dict[str, str] | None = None,
) -> list[int] | None:
    """Réordonne des passages candidats par pertinence croisée avec `@cf/baai/bge-reranker-base`.

    Principe RAG (Cross-Encoder vs Bi-Encoder) :
        Contrairement au bi-encoder BGE-M3 qui encode requête et passage séparément, le cross-encoder
        lit conjointement `(query, passage)` avec attention croisée complète, améliorant nettement
        la précision au rang 1 (MRR/Recall@K) sur les références de CPU et codes d'erreur.

    Paramètres :
        query (str) : question du technicien.
        documents (list[str]) : textes des passages candidats récupérés par Qdrant/BM25.
        timeout (float) : délai réseau maximal.
        config (dict[str, str] | None) : configuration optionnelle.

    Retour :
        list[int] | None : permutation des indices `[0..len(documents)-1]` triés du score le plus
        élevé au plus faible, ou `None` en cas d'erreur (déclenche le repli sur le reranker local).
    """
    if len(documents) <= 1:
        return list(range(len(documents)))
    cfg = config if config is not None else settings()
    account_id = cfg.get("CLOUDFLARE_ACCOUNT_ID", "")
    token = cfg.get("CLOUDFLARE_API_TOKEN", "")
    if not ACCOUNT_ID_PATTERN.fullmatch(account_id) or not token:
        return None
    payload = json.dumps(
        {"query": query, "contexts": [{"text": text} for text in documents]},
        ensure_ascii=False,
    ).encode("utf-8")
    connection = http.client.HTTPSConnection(HOST, timeout=timeout)
    try:
        connection.request(
            "POST",
            f"/client/v4/accounts/{account_id}/ai/run/{RERANKER_MODEL}",
            body=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
        )
        response = connection.getresponse()
        if response.status != 200:
            return None
        body = json.loads(response.read(2 * 1024 * 1024))
        if not body.get("success"):
            return None
        items = (body.get("result") or {}).get("response")
        if not isinstance(items, list) or not items:
            return None
        scored = []
        for entry in items:
            if not isinstance(entry, dict):
                return None
            idx = entry.get("id")
            score = entry.get("score")
            # Validation défensive stricte : en Python `isinstance(True, int)` est True, d'où l'exclusion explicite de `bool`.
            if not isinstance(idx, int) or isinstance(idx, bool) or not 0 <= idx < len(documents):
                return None
            if not isinstance(score, (int, float)) or isinstance(score, bool):
                return None
            scored.append((float(score), idx))
        # Tri décroissant par score, déduplication préservant l'ordre (`dict.fromkeys`),
        # puis ajout en queue d'éventuels indices omis par l'API pour garantir une permutation complète.
        scored.sort(key=lambda item: -item[0])
        ordered = list(dict.fromkeys(idx for _, idx in scored))
        for idx in range(len(documents)):
            if idx not in ordered:
                ordered.append(idx)
        return ordered
    except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError):
        return None
    finally:
        connection.close()
