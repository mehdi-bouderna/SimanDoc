"""Configuration racine, identifiants des modèles et garde-fous d'exécution de MaintiDoc/SIMANDOC.

Rôle dans MaintiDoc/SIMANDOC :
    Point d'entrée du package `maintidoc` (statut : actif cœur). Centralise les identifiants
    de référence des modèles d'embeddings, de reranking et de génération locale afin d'assurer
    la cohérence entre l'indexation hors ligne, la recherche en ligne (RAG) et les évaluations.

Position dans l'architecture et la feuille de route :
    Socle transverse utilisé de l'Étape 2 (indexation vectorielle BGE-M3 et CLIP) à l'Étape 7
    (déploiement conteneurisé Docker Compose avec service Ollama dédié et bascule optionnelle
    vers des fournisseurs cloud pour BGE/CLIP/Reranker).

Fichiers appelants :
    - `scripts/rag_worker.py` (recherche hybride, reranking, synthèse locale/cloud)
    - `scripts/index_text.py`, `scripts/index_images.py`, `scripts/prepare_models.py`
    - `scripts/mcp_workflow.py`, `scripts/app_streamlit.py`, `scripts/web_api.py`
    - `scripts/benchmark_maintidoc.py`, `src/maintidoc/conversation.py`
    - `tests/test_policy.py`, `tests/test_workflows.py`

Dépendances :
    - Bibliothèque standard uniquement (`os`, `urllib.parse.urlsplit`) pour éviter tout coût
      d'import lourd (PyTorch, Transformers, Qdrant) lors de l'import du package racine.

Principales fonctionnalités :
    - Déclaration des modèles de référence (BGE-M3, CLIP ViT-B-32, mMarco cross-encoder, Qwen 3.5).
    - Listes blanches des fournisseurs autorisés (`local`, `cloudflare`, `roboflow`).
    - Validation stricte anti-SSRF de l'URL Ollama (`ollama_url`).

Moment d'intervention dans le cycle de vie :
    Chargé dès le démarrage de chaque processus (UI, API, worker RAG, scripts d'indexation)
    et appelé à chaque requête locale vers Ollama pour sécuriser la cible réseau.
"""
# Accès aux variables d'environnement (ex. MAINTIDOC_OLLAMA_URL) sans dépendance externe.
import os
# Analyse syntaxique stricte d'URL (RFC 3986) pour bloquer les attaques SSRF et injections d'URL.
from urllib.parse import urlsplit

# Modèle d'embedding texte multilingue dense/sparse (1024 dimensions) utilisé pour Qdrant (`maintidoc_text`).
TEXT_EMBEDDING_MODEL = "BAAI/bge-m3"
# Modèle multimodal image/texte (512 dimensions) projetant schémas PDF et photos terrain dans un même espace.
IMAGE_EMBEDDING_MODEL = "sentence-transformers/clip-ViT-B-32"
# Cross-encoder multilingue réordonnant les meilleurs candidats RAG par pertinence croisée (query, passage).
RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
# Longueur maximale de tokens traitée par le reranker pour borner la latence CPU.
RERANKER_MAX_LENGTH = 320
# Modèle VLM/LLM local de base exécuté via Ollama (exécution souveraine sur poste/conteneur).
OLLAMA_MODEL = "qwen3.5:2b"
# Variante fine-tunée (LoRA/GGUF, Étape 6) spécialisée sur les manuels et consignes MaintiDoc.
FINETUNED_OLLAMA_MODEL = "maintidoc-qwen:2b"
# Correspondance entre le sélecteur logique d'interface et le tag de modèle Ollama correspondant.
LOCAL_DOCUMENT_MODELS = {
    "ollama": OLLAMA_MODEL,
    "ollama_finetuned": FINETUNED_OLLAMA_MODEL,
}
# Fournisseurs autorisés pour les embeddings visuels CLIP (local CPU ou API Roboflow).
CLIP_PROVIDERS = ("local", "roboflow")
# Fournisseurs autorisés pour les embeddings textuels BGE-M3 (local CPU ou Cloudflare Workers AI).
BGE_PROVIDERS = ("local", "cloudflare")
# Fournisseurs autorisés pour le reranking sémantique (local cross-encoder ou Cloudflare).
RERANKER_PROVIDERS = ("local", "cloudflare")
# Adresse loopback par défaut d'Ollama, garantissant l'absence d'exposition réseau involontaire.
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
# Liste blanche stricte d'hôtes autorisés : boucle locale ou noms internes Docker Compose.
# Empêche tout détournement vers un serveur distant ou une IP de métadonnées cloud (SSRF).
ALLOWED_OLLAMA_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "ollama", "host.docker.internal"})


def ollama_url() -> str:
    """Retourne l'URL de base d'Ollama après validation stricte anti-SSRF.

    Objectif :
        Garantir que les appels au serveur LLM local (triage conversationnel et synthèse RAG)
        ne peuvent jamais être redirigés vers un hôte externe non approuvé, même si la variable
        d'environnement `MAINTIDOC_OLLAMA_URL` est altérée.

    Paramètres :
        Aucun (lit la variable d'environnement `MAINTIDOC_OLLAMA_URL`).

    Retour :
        str : URL normalisée `<scheme>://<netloc>` (ex. `http://127.0.0.1:11434`).

    Appelants :
        `src/maintidoc/conversation.py` (`local_chat`), `scripts/rag_worker.py`.

    Exceptions :
        ValueError : si le schéma n'est pas `http`, si l'URL contient des identifiants,
        un chemin arbitraire, une query/fragment, un port invalide ou un hôte hors liste blanche.

    Justification technique :
        La validation par décomposition (`urlsplit`) + `frozenset` d'hôtes locaux/Docker est plus
        sûre qu'une expression régulière et protège contre les attaques SSRF (Server-Side Request Forgery).
    """
    raw = os.environ.get("MAINTIDOC_OLLAMA_URL", "").strip()
    if not raw:
        return DEFAULT_OLLAMA_URL
    parsed = urlsplit(raw)
    # Vérification de défense en profondeur : protocole HTTP uniquement (réseau local/Docker),
    # absence d'identifiants intégrés (user:pass@), pas de paramètres/fragments/sous-chemins
    # pouvant altérer les routes API d'Ollama, et hôte strictement dans la liste blanche.
    if (
        parsed.scheme != "http"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in ("", "/")
        or (parsed.hostname or "").lower() not in ALLOWED_OLLAMA_HOSTS
    ):
        raise ValueError("MAINTIDOC_OLLAMA_URL non autorisée.")
    # Accéder à `parsed.port` déclenche une ValueError si le port est hors plage [0, 65535] ou malformé.
    try:
        parsed.port
    except ValueError as error:
        raise ValueError("MAINTIDOC_OLLAMA_URL non autorisée.") from error
    return f"{parsed.scheme}://{parsed.netloc}"


def main() -> None:
    """Point d'entrée console minimal défini dans `pyproject.toml` pour orienter l'utilisateur."""
    print("MaintiDoc : voir README.md pour lancer l’application et préparer les index.")
