"""Connecteur d'inférence cloud Groq (Chat Completions + Structured Outputs) pour manuels approuvés.

Rôle dans MaintiDoc/SIMANDOC :
    Backend LLM cloud rapide optionnel (statut : optionnel cloud). Permet d'accélérer le triage
    et la synthèse RAG documentaire via l'API compatible OpenAI de Groq (`api.groq.com`), avec
    bascule automatique vers un modèle multimodal (`qwen/qwen3.8-27b`) lorsqu'une image est
    autorisée, tout en respectant la liste blanche de manuels `MAINTIDOC_GROQ_DOCUMENTS`.

Position dans l'architecture et la feuille de route :
    - Étape 3 & 4 : alternative cloud à Ollama local pour la synthèse RAG et le triage, avec
      repli automatique vers Qwen local en cas de blocage DLP ou d'erreur réseau.
    - Étape 6 & 7 : utilisé pour comparer la qualité/latence entre inférence locale CPU et cloud.

Fichiers appelants :
    - `src/maintidoc/conversation.py` (`ask_triage` pour `provider in {"groq", "groq_qwen"}`)
    - `scripts/rag_worker.py` (`settings`, `block_reason`, `complete`)
    - `scripts/app_streamlit.py`, `scripts/web_api.py` (détection de disponibilité dans l'UI)
    - `tests/test_workflows.py`

Dépendances :
    - Interne : `maintidoc.cloud_backend` (`encode_images`, `prepare_strict_schema`,
      `read_settings`, `text_only_block_reason`).
    - Bibliothèque standard uniquement : `http.client.HTTPSConnection` (TLS direct vers l'hôte
      codé en dur `api.groq.com`, zéro proxy implicite, zéro redirection automatique) et `json`.

Principales fonctionnalités :
    - Vérification DLP avant appel (`block_reason`).
    - Construction d'une requête OpenAI Chat Completions avec `response_format: json_schema` strict.
    - Retry borné (au plus 2 tentatives) sur erreurs transitoires HTTP (400/429/500/502/503) et
      plafonnement de la lecture de réponse à 256 Kio (protection anti-réponse démesurée).

Moment d'intervention dans le cycle de vie :
    Appelé par le Triage Agent ou le RAG Worker uniquement lorsque l'utilisateur sélectionne
    un profil Groq (`groq` ou `groq_qwen`) et que le contrôle `block_reason` retourne `None`.
"""
# Client HTTPS bas niveau de la bibliothèque standard : pas de redirections ni de proxy env cachés,
# hôte figé à `api.groq.com` pour empêcher tout détournement SSRF.
import http.client
import json

from maintidoc.cloud_backend import encode_images, prepare_strict_schema, read_settings, text_only_block_reason

# Modèle texte par défaut sur Groq (faible latence, supporte `reasoning_effort="low"` et JSON Schema strict).
MODEL = "openai/gpt-oss-20b"
# Modèle vision/multimodal utilisé dès que des images sont fournies ou que le profil `groq_qwen` est choisi.
VISION_MODEL = "qwen/qwen3.8-27b"
# Clés de configuration strictement autorisées pour ce connecteur.
SETTINGS = ("GROQ_API_KEY", "MAINTIDOC_GROQ_DOCUMENTS", "MAINTIDOC_CLOUD_ALLOW_IMAGES")


def settings() -> dict[str, str]:
    """Charge la configuration Groq depuis `.env` et les variables d'environnement."""
    return read_settings(SETTINGS)


def block_reason(evidence, *, has_images: bool, config: dict[str, str]) -> str | None:
    """Vérifie la politique DLP avant d'autoriser l'envoi des preuves RAG vers Groq.

    Retour :
        str | None : `None` si tous les manuels cités figurent dans `MAINTIDOC_GROQ_DOCUMENTS`
        (et qu'aucune image/OCR n'est présente sans `MAINTIDOC_CLOUD_ALLOW_IMAGES=1`), sinon
        le motif de blocage déclenchant un repli vers Ollama local.
    """
    return text_only_block_reason(
        evidence,
        has_images=has_images,
        allowed_docs_csv=config["MAINTIDOC_GROQ_DOCUMENTS"],
        ready=bool(config["GROQ_API_KEY"]),
        allow_images=config.get("MAINTIDOC_CLOUD_ALLOW_IMAGES") == "1",
    )


def complete(messages, schema, timeout, *, api_key: str, images=None, model: str | None = None) -> str | None:
    """Appelle l'endpoint Groq Chat Completions en exigeant une sortie JSON conforme à `schema`.

    Paramètres :
        messages (list[dict]) : liste OpenAI `{role, content}` (système + historique + question/preuves).
        schema (dict) : JSON Schema Pydantic (nettoyé via `prepare_strict_schema`).
        timeout (float) : délai réseau maximal hérité du budget de la requête.
        api_key (str) : clé API Bearer Groq.
        images (Iterable | None) : photos terrain ou figures PDF optionnelles (si autorisées).
        model (str | None) : modèle explicite (sinon `VISION_MODEL` si images, ou `MODEL`).

    Retour :
        str | None : chaîne JSON brute produite par le modèle, ou `None` en cas d'échec après retry.

    Détails techniques :
        - Température basse (`0.1`) pour maximiser la fidélité documentaire et la reproductibilité.
        - `reasoning_effort="low"` appliqué uniquement sur `openai/gpt-oss-20b` pour éviter une
          latence excessive tout en conservant une bonne qualité d'extraction.
        - 1 retry automatique en cas d'erreur transitoire (429 rate-limit, 5xx ou JSON strict rejeté).
        - Lecture bornée à `262_144` octets (256 Kio) pour éviter toute saturation mémoire.
    """
    encoded_images = encode_images(images)
    # Bascule automatiquement sur le modèle vision dès qu'au moins une image valide est attachée.
    selected_model = VISION_MODEL if encoded_images else (model or MODEL)
    if encoded_images and messages and messages[-1].get("role") == "user":
        # Format multimodal OpenAI Chat Completions : le dernier message utilisateur devient une liste de blocs.
        user_content = [{"type": "text", "text": messages[-1]["content"]}]
        for url in encoded_images:
            user_content.append({"type": "image_url", "image_url": {"url": url}})
        chat_messages = [*messages[:-1], {"role": "user", "content": user_content}]
    else:
        chat_messages = messages
    body_dict = {
        "model": selected_model,
        "messages": chat_messages,
        "temperature": 0.1,
        "max_completion_tokens": 1200,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "maintidoc_answer",
                "strict": True,
                "schema": prepare_strict_schema(schema),
            },
        },
    }
    if selected_model == MODEL:
        body_dict["reasoning_effort"] = "low"
    payload = json.dumps(body_dict)
    # Au maximum 2 tentatives (essai initial + 1 retry sur erreur transitoire ou surcharge).
    for attempt in range(2):
        connection = http.client.HTTPSConnection("api.groq.com", timeout=timeout)
        try:
            connection.request(
                "POST",
                "/openai/v1/chat/completions",
                body=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + api_key,
                },
            )
            response = connection.getresponse()
            if response.status != 200:
                # Vide partiellement le flux d'erreur avant fermeture propre de la connexion TLS.
                response.read(4096)
                if attempt == 0 and response.status in {400, 429, 500, 502, 503}:
                    continue
                return None
            # Plafonne la lecture du corps JSON à 256 Kio (protection anti-payload géant).
            content = json.loads(response.read(262_144))["choices"][0]["message"]["content"]
            return content if isinstance(content, str) else None
        except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError):
            if attempt == 0:
                continue
            return None
        finally:
            connection.close()
    return None
