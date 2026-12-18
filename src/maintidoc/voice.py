"""Transcription vocale (STT : Groq Whisper + repli Azure Speech) et synthèse vocale neuronale (TTS Azure).

Rôle dans MaintiDoc/SIMANDOC :
    Couche d'interface vocale mains-libres (statut : optionnel cloud multimodal). Permet aux
    techniciens sur le terrain (en atelier, avec gants ou via Telegram/WhatsApp/Web) de dicter
    leurs questions audio et d'écouter un résumé parlé naturel des diagnostics et citations.

Position dans l'architecture et la feuille de route :
    - Étape 5 & 7 : étend la multimodalité au canal audio (notes vocales Telegram/WhatsApp et
      micro/lecture vocale de l'interface Web), en s'appuyant sur des API REST légères avec
      bascule automatique (Groq Whisper -> Azure STT) et voix neuronale de secours.

Fichiers appelants :
    - `scripts/web_api.py` (endpoints STT/TTS de la console Web)
    - `scripts/telegram_bot.py` (transcription des notes vocales `.ogg` + réponses vocales Opus)
    - `scripts/whatsapp_bot.py` (transcription audio WhatsApp + réponses vocales)
    - `tests/test_workflows.py`

Dépendances :
    - Interne : `maintidoc.cloud_backend.read_settings`.
    - Externe : `httpx` (client HTTP moderne gérant proprement les uploads `multipart/form-data`
      pour Whisper et les requêtes REST Azure avec `trust_env=False, follow_redirects=False`).
    - Bibliothèque standard : `re` (nettoyage Markdown -> prose parlée), `xml.sax.saxutils.escape`
      (échappement anti-injection XML dans les documents SSML envoyés à Azure TTS).

Principales fonctionnalités :
    - **Nettoyage Markdown vers prose naturelle** (`clean_text_for_speech`) : supprime code,
      URLs, balises Markdown, emojis et crochets `[1]`, puis coupe proprement à la fin de phrase
      sous `MAX_TTS_CHARS` (1200 caractères).
    - **Résumé parlé structuré** (`build_spoken_reply`) : synthétise réponse RAG, retours MCP
      (nombre d'interventions/tickets) et source principale (manuel + page).
    - **TTS neuronal Azure** (`synthesize_speech`) : génère de l'OGG Opus 24 kHz (format natif
      des notes vocales Telegram/WhatsApp/navigateurs) avec repli automatique de voix.
    - **STT résilient** (`transcribe_audio`) : essaie Groq `whisper-large-v3-turbo` puis bascule
      sur Azure Speech STT si Groq n'est pas configuré ou échoue, avec plafond anti-DoS à 10 Mio.

Moment d'intervention dans le cycle de vie :
    En amont du pipeline (transcription d'une note vocale en texte avant `start_request()`) et en
    aval (synthèse vocale de la réponse finale après validation des citations).
"""
# Expressions régulières précompilées pour convertir le Markdown technique en texte oral fluide.
import re
# Échappement XML strict (`<`, `>`, `&`) empêchant toute injection de balises SSML dans la requête TTS.
from xml.sax.saxutils import escape as xml_escape

# Client HTTP choisi ici (plutôt que `http.client`) pour son support natif du `multipart/form-data` (Groq Whisper).
import httpx

from maintidoc.cloud_backend import read_settings

# Modèle STT rapide multilingue hébergé sur Groq (Whisper Large v3 Turbo).
MODEL = "whisper-large-v3-turbo"
# Plafond anti-DoS : rejette tout fichier audio dépassant 10 Mio avant envoi réseau.
MAX_AUDIO_BYTES = 10 * 1024 * 1024
# Voix neuronale multilingue Azure par défaut (naturelle en français et termes techniques anglais).
DEFAULT_TTS_VOICE = "fr-FR-RemyMultilingualNeural"
# Voix française de secours si la voix multilingue n'est pas déployée dans la région Azure choisie.
FALLBACK_TTS_VOICE = "fr-FR-HenriNeural"
# Codec OGG Opus 24 kHz mono : très léger et lisible nativement par Telegram, WhatsApp et HTML5 Audio.
TTS_OUTPUT_FORMAT = "ogg-24khz-16bit-mono-opus"
# Plafond de longueur orale (~1 minute d'écoute) pour garder des notes vocales concises en atelier.
MAX_TTS_CHARS = 1200

SETTINGS = (
    "GROQ_API_KEY",
    "AZURE_SPEECH_KEY",
    "AZURE_SPEECH_REGION",
    "AZURE_SPEECH_VOICE",
)

# Motifs précompilés pour retirer les artefacts visuels du Markdown incompatibles avec la lecture orale.
_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://\S+")
_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:\-|\+]+\|?\s*$", re.MULTILINE)
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_BULLET_RE = re.compile(r"^\s*[-*•]\s+", re.MULTILINE)
_BOLD_ITALIC_RE = re.compile(r"(\*\*|__|\*|~~)")
_REF_BRACKET_RE = re.compile(r"\[\d+\]")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{2,}")


def settings() -> dict[str, str]:
    """Lit les clés vocales (Groq + Azure AI Speech) depuis `.env` et l'environnement."""
    return read_settings(SETTINGS)


def is_tts_configured(config: dict[str, str] | None = None) -> bool:
    """Indique si la synthèse vocale Azure AI Speech (clé + région) est configurée."""
    cfg = config if config is not None else settings()
    return bool(cfg.get("AZURE_SPEECH_KEY") and cfg.get("AZURE_SPEECH_REGION"))


def is_configured(config: dict[str, str] | None = None) -> bool:
    """Indique si au moins un service vocal (Groq STT ou Azure Speech STT/TTS) est configuré."""
    cfg = config if config is not None else settings()
    return bool(cfg.get("GROQ_API_KEY") or is_tts_configured(cfg))


def clean_text_for_speech(text: str, max_chars: int = MAX_TTS_CHARS) -> str:
    """Transforme une réponse Markdown technique en prose orale fluide et bornée à `max_chars`.

    Étapes de nettoyage :
        1. Supprime les blocs de code, URLs, séparateurs de tableaux Markdown, titres `#`, puces,
           marqueurs gras/italique, renvois numériques `[1]` et emojis Unicode (qui seraient lus
           littéralement par le moteur TTS).
        2. Remplace les séparateurs visuels (`|`, `—`, `·`) et sauts de ligne par des pauses
           de ponctuation naturelles (`, `, `. `) puis normalise la ponctuation redondante.
        3. Si le texte dépasse `max_chars`, tronque préférentiellement sur une fin de phrase (`. `)
           sinon sur un espace afin de ne jamais couper un mot technique en plein milieu.
    """
    if not text:
        return ""
    cleaned = _CODE_BLOCK_RE.sub(" ", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _TABLE_SEP_RE.sub("", cleaned)
    cleaned = _HEADING_RE.sub("", cleaned)
    cleaned = _BULLET_RE.sub("", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _BOLD_ITALIC_RE.sub("", cleaned)
    cleaned = _REF_BRACKET_RE.sub("", cleaned)
    cleaned = cleaned.replace("|", ", ").replace("—", ", ").replace("·", ", ")
    # Supprime les emojis et pictogrammes UI pour éviter que la synthèse vocale ne les épelle.
    cleaned = re.sub(r"[\U00010000-\U0010ffff\u2600-\u27bf]", "", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub(". ", cleaned)
    cleaned = cleaned.replace("\n", ". ")
    # Fusionne les ponctuations consécutives (ex. ".. ", ", .") et normalise les espaces autour.
    cleaned = re.sub(r"[.,;:!?]+(?:\s*[.,;:!?]+)+", ". ", cleaned)
    cleaned = re.sub(r"\s*([.,;:!?])\s*", r"\1 ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.")

    if len(cleaned) <= max_chars:
        return cleaned

    # Troncature intelligente : cherche d'abord la dernière fin de phrase dans la moitié supérieure du budget.
    cut = cleaned.rfind(". ", 0, max_chars)
    if cut < max_chars // 2:
        cut = cleaned.rfind(" ", 0, max_chars)
    if cut <= 0:
        cut = max_chars
    return cleaned[:cut].rstrip(" ,.") + "."


def build_spoken_reply(response: dict, citations: list[dict] | None = None) -> str:
    """Construit un résumé vocal concis à partir de la réponse structurée de l'agent et de ses citations.

    Paramètres :
        response (dict) : dictionnaire retourné par le graphe (réponse RAG, registre MCP, historique/tickets).
        citations (list[dict] | None) : citations vérifiées ; seule la source principale est annoncée
            à l'oral (nom du manuel et numéro de page) pour ne pas surcharger l'écoute.

    Retour :
        str : texte propre prêt à être passé à `synthesize_speech()`.
    """
    parts: list[str] = []
    answer = (response.get("answer") or "").strip()
    if answer:
        parts.append(answer)

    # Ajoute la synthèse du registre MCP si elle complète une réponse documentaire combinée.
    if reg := response.get("register"):
        reg_answer = (reg.get("answer") or "").strip()
        if reg_answer and reg_answer not in answer:
            parts.append(reg_answer)

    if "history" in response and not answer:
        rows = response.get("history") or []
        if rows:
            parts.append(f"Il y a {len(rows)} interventions enregistrées.")
        else:
            parts.append("Aucune intervention enregistrée.")

    if "tickets" in response and not answer:
        rows = response.get("tickets") or []
        if rows:
            parts.append(f"Il y a {len(rows)} tickets ouverts.")
        else:
            parts.append("Aucun ticket ouvert.")

    if citations:
        first = citations[0]
        doc = str(first.get("document_id", "")).replace("_", " ")
        page = first.get("page")
        if doc and page:
            parts.append(f"Source principale : {doc}, page {page}.")

    return clean_text_for_speech("\n".join(parts))


def _ssml(text: str, voice_name: str) -> str:
    """Encapsule le texte échappé XML dans une enveloppe SSML 1.0 pour Azure AI Speech.

    Sécurité :
        `xml_escape(text)` neutralise `<`, `>`, `&` afin qu'un texte issu d'un manuel ou d'un
        ticket ne puisse jamais injecter de balises SSML arbitraires (ex. `<audio src=...>`).
    """
    lang = "-".join(voice_name.split("-")[:2]) if "-" in voice_name else "fr-FR"
    escaped = xml_escape(text)
    return (
        f"<speak version='1.0' xml:lang='{lang}'>"
        f"<voice name='{voice_name}'>{escaped}</voice>"
        f"</speak>"
    )


def synthesize_speech(
    text: str,
    *,
    voice_name: str | None = None,
    output_format: str = TTS_OUTPUT_FORMAT,
    timeout: float = 30.0,
    api_key: str | None = None,
    region: str | None = None,
) -> bytes | None:
    """Synthétise un flux audio OGG Opus via l'API REST Azure AI Speech (avec voix de secours).

    Paramètres :
        text (str) : texte (brut ou Markdown, nettoyé automatiquement par `clean_text_for_speech`).
        voice_name (str | None) : voix neuronale souhaitée (défaut `AZURE_SPEECH_VOICE` ou RemyMultilingual).
        output_format (str) : format audio Azure (`ogg-24khz-16bit-mono-opus` par défaut).
        timeout (float) : délai réseau maximal.
        api_key / region : surcharges optionnelles (tests).

    Retour :
        bytes | None : octets audio OGG Opus prêts à être envoyés au client, ou `None` en cas d'échec.
    """
    cfg = settings()
    key = api_key if api_key is not None else cfg.get("AZURE_SPEECH_KEY", "")
    reg = (region if region is not None else cfg.get("AZURE_SPEECH_REGION", "")).strip()
    chosen_voice = (voice_name or cfg.get("AZURE_SPEECH_VOICE") or DEFAULT_TTS_VOICE).strip()
    spoken = clean_text_for_speech(text)
    if not key or not reg or not spoken:
        return None

    url = f"https://{reg}.tts.speech.microsoft.com/cognitiveservices/v1"
    # Tente la voix configurée puis la voix française standard de secours en cas d'indisponibilité régionale.
    voices_to_try = [chosen_voice]
    if chosen_voice != FALLBACK_TTS_VOICE:
        voices_to_try.append(FALLBACK_TTS_VOICE)

    try:
        # `trust_env=False, follow_redirects=False` : empêche les redirections inattendues et fuites d'en-têtes de clé.
        with httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False) as client:
            for candidate in voices_to_try:
                response = client.post(
                    url,
                    headers={
                        "Ocp-Apim-Subscription-Key": key,
                        "Content-Type": "application/ssml+xml",
                        "X-Microsoft-OutputFormat": output_format,
                        "User-Agent": "SIMANDOC",
                    },
                    content=_ssml(spoken, candidate).encode("utf-8"),
                )
                if response.status_code == 200 and response.content:
                    return response.content
        return None
    except (OSError, httpx.HTTPError, ValueError, TypeError):
        return None


def _transcribe_azure(
    audio_bytes: bytes,
    *,
    mime_type: str = "audio/ogg",
    language: str = "fr-FR",
    timeout: float = 45.0,
    api_key: str = "",
    region: str = "",
) -> str | None:
    """Repli STT via Azure AI Speech REST (`conversation/cognitiveservices/v1`) pour audio court."""
    if not api_key or not region or not audio_bytes:
        return None
    clean_mime = (mime_type or "audio/ogg").split(";", 1)[0].strip() or "audio/ogg"
    # Azure STT exige le paramètre `codecs=opus` pour décoder correctement les flux OGG Opus.
    content_type = "audio/ogg; codecs=opus" if "ogg" in clean_mime else clean_mime
    url = (
        f"https://{region}.stt.speech.microsoft.com/speech/recognition/"
        f"conversation/cognitiveservices/v1?language={language}"
    )
    try:
        with httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False) as client:
            response = client.post(
                url,
                headers={
                    "Ocp-Apim-Subscription-Key": api_key,
                    "Content-Type": content_type,
                    "Accept": "application/json",
                },
                content=audio_bytes,
            )
        if response.status_code != 200:
            return None
        data = response.json()
        text = data.get("DisplayText")
        if isinstance(text, str) and text.strip():
            return text.strip()
        return None
    except (OSError, httpx.HTTPError, ValueError, TypeError):
        return None


def transcribe_audio(
    audio_bytes: bytes,
    *,
    filename: str = "voice.ogg",
    mime_type: str = "audio/ogg",
    timeout: float = 60.0,
    api_key: str | None = None,
) -> str | None:
    """Transcrit un message vocal en texte via Groq Whisper, avec bascule automatique sur Azure STT.

    Paramètres :
        audio_bytes (bytes) : contenu binaire de la note vocale (rejeté au-delà de 10 Mio).
        filename (str) : nom de fichier communiqué au formulaire multipart Groq.
        mime_type (str) : type MIME source (débarrassé de ses paramètres `; codecs=...` pour Groq).
        timeout (float) : délai maximal par tentative.
        api_key (str | None) : clé Groq optionnelle (sinon lue via `settings()`).

    Retour :
        str | None : transcription nettoyée, ou `None` si l'audio est invalide ou si les deux
        services échouent/ne sont pas configurés.
    """
    if not audio_bytes or len(audio_bytes) > MAX_AUDIO_BYTES:
        return None
    cfg = settings()
    key = api_key if api_key is not None else cfg.get("GROQ_API_KEY", "")
    clean_mime = (mime_type or "audio/ogg").split(";", 1)[0].strip() or "audio/ogg"
    # 1) Tentative principale : Groq Whisper Large v3 Turbo (très rapide, excellent en FR/EN technique).
    if key:
        try:
            with httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False) as client:
                response = client.post(
                    "https://api.groq.com/openai/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {key}"},
                    data={"model": MODEL, "response_format": "json"},
                    files={"file": (filename, audio_bytes, clean_mime)},
                )
            if response.status_code == 200:
                text = response.json().get("text")
                if isinstance(text, str) and text.strip():
                    return text.strip()
        except (OSError, httpx.HTTPError, ValueError, TypeError):
            pass

    # 2) Repli transparent : Azure AI Speech STT si la clé et la région Azure sont présentes.
    if is_tts_configured(cfg):
        return _transcribe_azure(
            audio_bytes,
            mime_type=clean_mime,
            timeout=timeout,
            api_key=cfg["AZURE_SPEECH_KEY"],
            region=cfg["AZURE_SPEECH_REGION"],
        )
    return None
