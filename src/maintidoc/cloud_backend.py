"""Utilitaires partagés et garde-fous de souveraineté pour les backends cloud optionnels.

Rôle dans MaintiDoc/SIMANDOC :
    Socle commun des connecteurs cloud (statut : optionnel cloud, actif sur opt-in explicite).
    Factorise la lecture sécurisée des clés dans `.env` / variables d'environnement, l'encodage
    d'images en data URL base64, la normalisation des schémas JSON stricts (Structured Outputs)
    et surtout la politique de non-exfiltration (`text_only_block_reason`) qui interdit d'envoyer
    vers un fournisseur cloud des manuels non approuvés ou des images/OCR sans autorisation explicite.

Position dans l'architecture et la feuille de route :
    - Étape 3 & 5 : garantit la confidentialité documentaire lors de l'usage de LLM cloud
      (Groq, Azure OpenAI) en complément du mode souverain local Ollama.
    - Étape 7 : centralise la configuration `.env` + surcharge par variables d'environnement
      (compatible Docker Compose / secrets cloud).

Fichiers appelants :
    - Internes : `groq_backend.py`, `azure_backend.py`, `cloudflare_bge.py`,
      `roboflow_clip.py`, `voice.py`.
    - Scripts : `scripts/live_call.py`, `scripts/telegram_bot.py`, `scripts/whatsapp_bot.py`.

Dépendances :
    - Bibliothèque standard uniquement (`base64`, `copy`, `os`, `pathlib.Path`) : zéro dépendance
      tierce (remplace `python-dotenv` par un parseur minimaliste auditable et prévisible).

Principales fonctionnalités :
    - Conversion sécurisée d'octets ou de chemins locaux vérifiés en data URL base64 (`image_data_url`).
    - Lecture filtrée de clés spécifiques dans `.env` avec priorité absolue aux variables
      d'environnement du processus (`read_settings`).
    - Nettoyage de schéma Pydantic pour les modes `strict: true` OpenAI/Groq (`prepare_strict_schema`).
    - Barrière de gouvernance cloud (`text_only_block_reason`) avant toute sortie de données vers Internet.

Moment d'intervention dans le cycle de vie :
    À chaque lecture de configuration cloud et juste avant tout appel API externe (synthèse RAG,
    triage, embeddings cloud ou synthèse/transcription vocale).
"""
# Encodage Base64 standard RFC 4648 pour transmettre des images dans des payloads JSON multimodaux.
import base64
# Copie profonde du schéma JSON Pydantic pour ne jamais muter le schéma original en cache.
import copy
# Lecture des variables d'environnement du processus (prioritaires sur le fichier `.env`).
import os
from pathlib import Path

# Fichier `.env` à la racine du dépôt (ignoré par Git pour protéger les clés API locales).
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


def image_data_url(item: bytes | str | Path) -> str | None:
    """Convertit des octets d'image ou un chemin local vérifié en data URL base64 (`data:image/...`).

    Paramètres :
        item (bytes | str | Path) : photo normalisée en mémoire (`bytes`) ou chemin vers une figure
            déjà validée par `citations.citation_image()`.

    Retour :
        str | None : chaîne `data:image/png;base64,...` ou `data:image/jpeg;base64,...`, ou `None`
        si le fichier est illisible ou vide.

    Note technique :
        Détecte le type MIME par la signature magique PNG (`89 50 4E 47 0D 0A 1A 0A`) plutôt que
        par l'extension du nom de fichier.
    """
    if isinstance(item, bytes):
        raw = item
    else:
        try:
            raw = Path(item).read_bytes()
        except OSError:
            return None
    if not raw:
        return None
    # Vérification des 8 octets de signature magique PNG (sinon JPEG, format produit par `photos.py`).
    mime = "image/png" if raw.startswith(b"\x89PNG\r\n\x1a\n") else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def encode_images(images) -> list[str]:
    """Convertit une séquence d'images (octets ou chemins) en liste de data URLs base64 valides."""
    encoded = []
    for item in images or ():
        if url := image_data_url(item):
            encoded.append(url)
    return encoded


def read_settings(keys: tuple[str, ...]) -> dict[str, str]:
    """Lit un sous-ensemble explicite de clés depuis `.env` avec surcharge par `os.environ`.

    Objectif sécurité :
        Ne charge JAMAIS aveuglément tout le fichier `.env` dans `os.environ` ; chaque backend
        ne reçoit que les clés strictement déclarées dans sa constante `SETTINGS` (principe du
        moindre privilège).

    Détails d'implémentation :
        - Utilise `utf-8-sig` pour tolérer un éventuel BOM UTF-8 généré par les éditeurs Windows.
        - Retire les guillemets simples ou doubles symétriques autour des valeurs.
        - Donne toujours priorité à `os.environ` (indispensable pour Docker, CI et tests isolés).

    Paramètres :
        keys (tuple[str, ...]) : liste blanche des noms de variables autorisées.

    Retour :
        dict[str, str] : dictionnaire complet `{clé: valeur_nettoyée}` (chaîne vide si absente).
    """
    values = {}
    try:
        lines = ENV_FILE.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError):
        lines = []
    for line in lines:
        name, separator, raw = line.partition("=")
        if separator and name.strip() in keys:
            value = raw.strip()
            if len(value) >= 2 and value[0] in "\"'" and value[-1] == value[0]:
                value = value[1:-1]
            values[name.strip()] = value
    return {name: os.environ.get(name, values.get(name, "")).strip() for name in keys}


def prepare_strict_schema(schema: dict) -> dict:
    """Adapte un JSON Schema Pydantic aux contraintes du mode `strict: true` (OpenAI / Groq).

    Justification technique :
        Les API Structured Outputs (`response_format` strict d'OpenAI/Azure et Groq) exigent que :
        1) tous les champs de `properties` figurent dans `required`, et
        2) les mots-clés de validation non supportés par la grammaire contrainte (`default`,
           `minLength`, `maxLength`, `maxItems`) soient retirés. La validation finale reste
           ensuite assurée localement par Pydantic (`model_validate_json`).
    """
    prepared = copy.deepcopy(schema)
    prepared["required"] = list(prepared["properties"])
    for field in prepared["properties"].values():
        for keyword in ("default", "minLength", "maxLength", "maxItems"):
            field.pop(keyword, None)
    return prepared


def text_only_block_reason(
    evidence,
    *,
    has_images: bool,
    allowed_docs_csv: str,
    ready: bool,
    allow_images: bool = False,
) -> str | None:
    """Vérifie si les preuves RAG peuvent légalement être envoyées à un LLM cloud (politique DLP).

    Règles de gouvernance (défense contre la fuite de données industrielles) :
        1. Par défaut (`allow_images=False`), bloque toute requête contenant des photos terrain
           (`images_local`) ou des passages issus d'OCR/figures (`ocr_local`) : ces éléments
           restent strictement traités en local par Ollama sauf opt-in explicite
           (`MAINTIDOC_CLOUD_ALLOW_IMAGES=1`).
        2. Exige que le fournisseur soit configuré (`ready=True`) ET qu'une liste blanche explicite
           de manuels autorisés pour le cloud soit définie (`allowed_docs_csv`).
        3. Vérifie que 100 % des preuves récupérées appartiennent à cette liste blanche ; sinon
           retourne `manual_not_approved` (déclenche un repli sûr vers Ollama local).

    Paramètres :
        evidence (list[dict]) : passages RAG sélectionnés pour la synthèse.
        has_images (bool) : `True` si une photo utilisateur ou une figure PDF accompagne l'appel.
        allowed_docs_csv (str) : liste séparée par virgules des `document_id` autorisés pour ce cloud.
        ready (bool) : `True` si la clé API (et l'endpoint) du fournisseur sont présents.
        allow_images (bool) : opt-in explicite autorisant l'envoi d'images/OCR vers le cloud.

    Retour :
        str | None : `None` si l'envoi cloud est autorisé, sinon un code de blocage explicite
        (`images_local`, `ocr_local`, `not_configured`, `manual_not_approved`).
    """
    if not allow_images:
        if has_images:
            return "images_local"
        if any(row.get("modality") not in {"text", "table"} for row in evidence):
            return "ocr_local"
    allowed = {doc.strip() for doc in allowed_docs_csv.split(",") if doc.strip()}
    if not ready or not allowed:
        return "not_configured"
    if not evidence or any(row.get("document_id") not in allowed for row in evidence):
        return "manual_not_approved"
    return None
