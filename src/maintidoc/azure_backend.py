"""Connecteur cloud Azure OpenAI (API Responses v1 + Structured Outputs) pour manuels approuvés.

Rôle dans MaintiDoc/SIMANDOC :
    Backend d'inférence cloud de niveau entreprise (statut : optionnel cloud). Interroge
    l'API Azure OpenAI Responses (`POST /openai/v1/responses`) avec validation stricte de
    l'endpoint HTTPS et politique DLP par liste blanche de manuels (`MAINTIDOC_AZURE_DOCUMENTS`).

Position dans l'architecture et la feuille de route :
    - Étape 3 & 4 : alternative cloud souveraine/entreprise (régions Azure contrôlées) pour le
      triage et la synthèse RAG, avec repli automatique vers Ollama local si un manuel n'est pas
      approuvé ou si le service échoue.
    - Étape 6 & 7 : testé par simulation HTTPS dans `tests/test_workflows.py` et utilisable en
      déploiement hybride.

Fichiers appelants :
    - `src/maintidoc/conversation.py` (`ask_triage` lorsque `provider == "azure"`)
    - `scripts/rag_worker.py` (`settings`, `block_reason`, `complete`)
    - `scripts/app_streamlit.py`, `scripts/web_api.py` (état de configuration du sélecteur)
    - `tests/test_workflows.py`

Dépendances :
    - Interne : `maintidoc.cloud_backend` (`encode_images`, `prepare_strict_schema`,
      `read_settings`, `text_only_block_reason`).
    - Bibliothèque standard uniquement : `http.client.HTTPSConnection` (connexion TLS directe
      sans proxy implicite ni redirection), `json`, `urllib.parse.urlsplit` (validation URL).

Principales fonctionnalités :
    - Normalisation et validation stricte de l'endpoint Azure (`responses_target`).
    - Contrôle DLP (`block_reason`) bloquant les manuels non approuvés et les images/OCR sans opt-in.
    - Extraction robuste du texte JSON de la réponse Azure Responses (`_extract_response_text`)
      en rejetant les réponses incomplètes, annulées ou en échec.

Moment d'intervention dans le cycle de vie :
    Appelé lors du triage (`ask_triage`) ou de la synthèse RAG (`rag_worker.py`) uniquement si
    le fournisseur `azure` est sélectionné et autorisé par la politique DLP.
"""
# Client HTTPS standard sans redirection automatique ni dépendance au SDK OpenAI (empreinte minimale).
import http.client
import json
# Analyse syntaxique stricte de `AZURE_OPENAI_ENDPOINT` pour garantir HTTPS et un chemin `/responses` valide.
from urllib.parse import urlsplit

from maintidoc.cloud_backend import encode_images, prepare_strict_schema, read_settings, text_only_block_reason

# Modèle Azure OpenAI par défaut si `AZURE_OPENAI_MODEL` n'est pas renseigné.
DEFAULT_MODEL = "gpt-4.1-mini"
# Liste blanche des variables de configuration lues pour le connecteur Azure OpenAI.
SETTINGS = (
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_OPENAI_MODEL",
    "MAINTIDOC_AZURE_DOCUMENTS",
    "MAINTIDOC_CLOUD_ALLOW_IMAGES",
)


def settings() -> dict[str, str]:
    """Lit la configuration Azure OpenAI depuis `.env` avec surcharge par `os.environ`."""
    return read_settings(SETTINGS)


def responses_target(endpoint: str) -> tuple[str, str] | None:
    """Valide et normalise l'URL Azure vers le couple `(host, path)` de l'API Responses v1.

    Formats d'entrée acceptés :
        - URL racine de ressource : `https://<ressource>.openai.azure.com`
        - Base OpenAI v1 : `https://<ressource>.openai.azure.com/openai/v1`
        - URL complète : `https://<ressource>.openai.azure.com/openai/v1/responses` (avec éventuel `?api-version=...`)

    Contrôles sécurité :
        - Exige strictement le schéma `https` (interdit HTTP en clair pour protéger la clé API).
        - Interdit `user:pass@`, les fragments `#...`, le port 0 et les chemins arbitraires ne
          se terminant pas par `/responses`.

    Retour :
        tuple[str, str] | None : `(netloc, chemin_complet)` ou `None` si l'URL est invalide.
    """
    try:
        parsed = urlsplit(endpoint.strip())
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
                or parsed.password is not None or parsed.fragment or parsed.port == 0):
            return None
    except ValueError:
        return None
    path = parsed.path.rstrip("/")
    if path in {"", "/openai/v1"}:
        path = "/openai/v1/responses"
    elif not path.endswith("/responses"):
        return None
    return parsed.netloc, f"{path}?{parsed.query}" if parsed.query else path


def block_reason(evidence, *, has_images: bool, config: dict[str, str]) -> str | None:
    """Applique la politique DLP (manuels approuvés + images locales par défaut) pour Azure OpenAI."""
    return text_only_block_reason(
        evidence,
        has_images=has_images,
        allowed_docs_csv=config["MAINTIDOC_AZURE_DOCUMENTS"],
        ready=bool(config["AZURE_OPENAI_API_KEY"] and responses_target(config["AZURE_OPENAI_ENDPOINT"])),
        allow_images=config.get("MAINTIDOC_CLOUD_ALLOW_IMAGES") == "1",
    )


def _extract_response_text(data: dict) -> str | None:
    """Extrait le texte JSON final d'un objet réponse de l'API Azure OpenAI Responses.

    Règles de sûreté :
        - Rejette explicitement toute réponse au statut `incomplete`, `failed` ou `cancelled`
          (évite de parser un JSON tronqué par `max_output_tokens`).
        - Supporte aussi bien le champ raccourci `output_text` que la structure imbriquée
          `output[*].content[*].text` (type `output_text` ou `text`).
    """
    if not isinstance(data, dict) or data.get("status") in {"incomplete", "failed", "cancelled"}:
        return None
    if isinstance(data.get("output_text"), str):
        return data["output_text"]
    for item in data.get("output") or ():
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for part in item.get("content") or ():
            if (isinstance(part, dict) and part.get("type") in {"output_text", "text"}
                    and isinstance(part.get("text"), str)):
                return part["text"]
    return None


def complete(messages, schema, timeout, *, config: dict[str, str], images=None) -> str | None:
    """Envoie une requête structurée vers l'API Azure OpenAI Responses et retourne le JSON généré.

    Paramètres :
        messages (list[dict]) : historique `{role, content}` à soumettre dans `input`.
        schema (dict) : schéma JSON Pydantic converti en mode `strict: true`.
        timeout (float) : délai réseau maximal issu du budget de la requête.
        config (dict[str, str]) : dictionnaire issu de `settings()`.
        images (Iterable | None) : images optionnelles encodées en `input_image` (API Responses).

    Retour :
        str | None : chaîne JSON brute conforme au schéma, ou `None` en cas d'erreur HTTP/réseau.

    Note API :
        Contrairement à Chat Completions (`image_url: {"url": ...}`), l'API Responses d'Azure
        utilise les types `input_text` et `input_image` (chaîne URL directe) et l'en-tête `api-key`.
    """
    target = responses_target(config["AZURE_OPENAI_ENDPOINT"])
    if target is None:
        return None
    host, path = target
    encoded_images = encode_images(images)
    if encoded_images and messages and messages[-1].get("role") == "user":
        # Format multimodal spécifique à l'API Responses (`input_text` + `input_image`).
        user_content = [{"type": "input_text", "text": messages[-1]["content"]}]
        for url in encoded_images:
            user_content.append({"type": "input_image", "image_url": url})
        input_messages = [*messages[:-1], {"role": "user", "content": user_content}]
    else:
        input_messages = messages
    payload = json.dumps({
        "model": config["AZURE_OPENAI_MODEL"] or DEFAULT_MODEL,
        "input": input_messages,
        "max_output_tokens": 768,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "maintidoc_answer",
                "strict": True,
                "schema": prepare_strict_schema(schema),
            }
        },
    })
    connection = http.client.HTTPSConnection(host, timeout=timeout)
    try:
        connection.request(
            "POST",
            path,
            body=payload,
            headers={
                "Content-Type": "application/json",
                "api-key": config["AZURE_OPENAI_API_KEY"],
            },
        )
        response = connection.getresponse()
        if response.status != 200:
            return None
        # Plafonne la lecture à 256 Kio pour éviter toute surcharge mémoire sur réponse anormale.
        data = json.loads(response.read(262_144))
        return _extract_response_text(data)
    except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError):
        return None
    finally:
        connection.close()
