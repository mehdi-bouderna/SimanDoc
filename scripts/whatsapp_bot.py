"""
===============================================================================
SIMANDOC — Serveur Bot WhatsApp (Webhook Meta Cloud API + Bridge Baileys QR)
===============================================================================
Statut du fichier : Interface active (canal mobile terrain WhatsApp, ASGI pur).

Rôle dans l'architecture globale (Étape 5 — Déploiement Multi-Canaux) :
    Ce serveur ASGI Uvicorn expose l'assistant MaintiDoc / SIMANDOC sur WhatsApp
    avec la même architecture agentique (LangGraph + RAG multimodal + MCP HITL)
    et supporte **deux modes de transport complémentaires** :
    1. **Meta WhatsApp Cloud API officielle** (`GET/POST /webhook`) :
       - Vérification initiale de propriété du webhook (`hub.challenge` + `WHATSAPP_VERIFY_TOKEN`).
       - Authentification cryptographique de chaque requête entrante par signature
         **HMAC-SHA256** (`X-Hub-Signature-256`) comparée à temps constant (`hmac.compare_digest`).
       - Boutons interactifs natifs (max 3 boutons) et téléchargement/upload via Graph API v25.0.
    2. **Bridge local Node.js Baileys QR** (`POST /bridge/inbound` & `WHATSAPP_BRIDGE_URL/send`) :
       - Permet de lier directement un numéro WhatsApp par scan de QR code sans
         compte Meta Business ni tunnel HTTPS public.
       - Traduit automatiquement les boutons en instructions texte (`OUI`/`NON`, `/source`, `/audio`)
         et envoie les notes vocales en mode PTT (`ptt: true`, OGG Opus Azure TTS).

Concurrence & non-blocage :
    Les webhooks Meta exigent un acquittement `HTTP 200` en quelques secondes sous
    peine de réémission. Chaque message entrant est donc dédupliqué (`seen_ids`,
    `deque(maxlen=512)`) puis exécuté dans un `Thread(daemon=True)` dédié.

Appelants / Clients :
    - Meta Cloud API (`POST /webhook`) ou le bridge Node.js `scripts/whatsapp_bridge/index.mjs`
      (`POST /bridge/inbound`).
    - Lancé par Uvicorn (`uv run python scripts/whatsapp_bot.py`, port 8001) ou Docker Compose.

Dépendances principales :
    - `uvicorn` (ASGI), `httpx` (appels Graph API / bridge), `PIL` & `pymupdf` (PNG citations).
    - `hmac` & `hashlib` : vérification cryptographique `X-Hub-Signature-256` et `hub.verify_token`.
    - `agent_graph`, `mcp_workflow`, `maintidoc.*` (RBAC, voice STT/TTS, citations).
===============================================================================
"""
# Encodage/décodage Base64 des images et audios échangés en JSON avec le bridge Baileys.
import base64
# File bornée (FIFO de 512 IDs) assurant la déduplication anti-rejeu des événements WhatsApp.
from collections import deque
# Fonction de hachage SHA-256 utilisée pour calculer la signature HMAC des webhooks Meta.
import hashlib
# Calcul et comparaison à temps constant (`compare_digest`) des signatures HMAC et jetons webhook.
import hmac
# Tampon binaire mémoire pour la conversion PNG des figures documentaires.
from io import BytesIO
# Parsing JSON des payloads Meta Cloud API et du bridge local.
import json
# Journalisation applicative.
import logging
# Lecture du port d'écoute `WHATSAPP_PORT`.
import os
# Ajout du répertoire `scripts/` au `sys.path`.
import sys
# Manipulation de chemins système.
from pathlib import Path
# Verrou thread-safe pour `sessions` / `seen_ids` et threads démons pour traiter les messages hors boucle ASGI.
from threading import Lock, Thread
# Horloge monotone pour contrôler l'expiration (5 min) des brouillons de tickets HITL.
from time import monotonic
# Parsing des paramètres de requête du challenge Meta (`hub.mode`, `hub.verify_token`, `hub.challenge`).
from urllib.parse import parse_qs

# Client HTTP synchrone (appels vers Meta Graph API ou vers le bridge local Baileys).
import httpx
# Pillow : ouverture et encodage PNG des figures extraites.
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Graphe multi-agents LangGraph compilé.
from agent_graph import app as graph_app
# Encodeurs cloud optionnels et module vocal (STT Groq Whisper + TTS Azure OGG Opus).
from maintidoc import cloudflare_bge, roboflow_clip, voice
# Contrôle d'accès ACL et résolution vérifiée des sources PDF / images.
from maintidoc.citations import citation_allowed, citation_image, citation_pdf
# Lecture centralisée de la configuration WhatsApp depuis `.env`.
from maintidoc.cloud_backend import read_settings
# Gestion de la mémoire conversationnelle et de la fusion des clarifications.
from maintidoc.conversation import (
    merge_clarification, recent_dialogue, recent_session_context, social_intent,
)
# Primitives RBAC, limites d'entrée et audit.
from maintidoc.security import (
    PHOTO_BYTES, QUESTION_LIMIT, allowed_documents, audit, authenticate,
)
# Façades d'exécution du workflow LangGraph + MCP HITL.
from mcp_workflow import allowed_equipments, resume_ticket, start_request

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
LOGGER = logging.getLogger("maintidoc.whatsapp")

BOT_NAME = "SIMANDOC"
# Version de la Meta Graph API ciblée en mode WhatsApp Cloud API officiel.
GRAPH_VERSION = "v25.0"
WHATSAPP_MAX_TEXT = 3900
SETTINGS = (
    "WHATSAPP_BRIDGE_URL",
    "WHATSAPP_ACCESS_TOKEN",
    "WHATSAPP_PHONE_NUMBER_ID",
    "WHATSAPP_VERIFY_TOKEN",
    "WHATSAPP_APP_SECRET",
    "WHATSAPP_TEST_RECIPIENT",
    "SIMANDOC_CALL_URL",
)

STATUS_BADGES = {
    "answered": "✅ Réponse sourcée",
    "document_excerpt": "📄 Extraits documentaires",
    "needs_clarification": "❓ Clarification requise",
    "insufficient_evidence": "⚠️ Preuves insuffisantes",
    "conversation": "💬 Conversation",
    "conversation_unavailable": "⚠️ Réponse indisponible",
    "clock": "🕒 Horloge locale",
    "catalog": "📚 Manuels accessibles",
    "empty": "ℹ️ Aucun résultat",
    "created": "✅ Ticket créé",
    "already_created": "ℹ️ Ticket déjà créé",
    "ticket_rejected": "🚫 Brouillon refusé",
    "denied": "🔒 Accès refusé",
    "invalid_input": "⚠️ Entrée invalide",
    "mcp_error": "❌ Erreur MCP",
    "timeout": "⏱ Délai dépassé",
    "error": "❌ Erreur",
}

PROVIDER_LABELS = {
    "groq_qwen": "Groq Qwen3.8-27B",
    "azure": "Azure GPT-4.1-mini",
    "groq": "Groq GPT-OSS 20B",
    "ollama": "Qwen local (Ollama)",
}

VOICE_MODE_LABELS = {
    "auto": "Auto (si vocal reçu)",
    "on": "Toujours (audio + texte)",
    "off": "Désactivé (texte seul)",
}


def default_preferences() -> dict[str, str]:
    """Détermine les préférences par défaut d'une session WhatsApp selon les clés configurées."""
    cf = "cloudflare" if cloudflare_bge.is_configured() else "local"
    rf = "roboflow" if roboflow_clip.is_configured() else "local"
    return {
        "provider": "groq_qwen",
        "bge_provider": cf,
        "clip_provider": rf,
        "reranker_provider": cf,
        "voice_reply": "auto" if voice.is_tts_configured() else "off",
    }


def verify_signature(raw_body: bytes, header: str, app_secret: str) -> bool:
    """Vérifie la signature cryptographique HMAC-SHA256 (`X-Hub-Signature-256`) d'un webhook Meta.

    Sécurité : utilise `hmac.compare_digest` (comparaison à temps constant) afin de
    neutraliser les attaques par canal auxiliaire temporel (timing attacks). Si aucun
    `app_secret` n'est configuré (mode local/dev), retourne `True`.

    Paramètres
    ----------
    raw_body : bytes
        Corps HTTP brut exact reçu par le serveur ASGI (avant parsing JSON).
    header : str
        Valeur de l'en-tête `X-Hub-Signature-256` au format `sha256=<hex>`.
    app_secret : str
        Secret d'application Meta (`WHATSAPP_APP_SECRET`).

    Retourne
    --------
    bool
        `True` si la signature correspond au corps reçu, `False` sinon.
    """
    if not app_secret:
        return True
    if not header.startswith("sha256="):
        return False
    expected = hmac.new(app_secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header.split("=", 1)[1].strip())


def split_chunks(text: str, limit: int = WHATSAPP_MAX_TEXT) -> list[str]:
    """Segmente un message long sous la limite WhatsApp en coupant proprement sur les retours à la ligne."""
    text = text.strip()
    if len(text) <= limit:
        return [text]
    chunks, remaining = [], text
    while remaining:
        if len(remaining) <= limit:
            chunks.append(remaining)
            break
        cut = remaining.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = limit
        chunks.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    return chunks


def render_citation_png(actor, citation: dict) -> tuple[bytes | None, str]:
    """Rastérise une page PDF ou figure citée en PNG après revérification RBAC et intégrité SHA-256."""
    import pymupdf

    pdf = citation_pdf(actor, citation)
    image = citation_image(actor, citation)
    caption = f"{citation['document_id']} · Page {citation['page']} ({citation['element_id']})"
    if image:
        with Image.open(image) as figure:
            buf = BytesIO()
            figure.save(buf, format="PNG")
            return buf.getvalue(), f"Figure citée · {caption}"
    if pdf:
        with pymupdf.open(pdf) as doc:
            page = doc[citation["page"] - 1]
            pix = page.get_pixmap(matrix=pymupdf.Matrix(1.2, 1.2))
            return pix.tobytes("png"), f"Page du manuel · {caption}"
    return None, caption


def format_response(response: dict, actor) -> tuple[str, list[dict]]:
    """Formate la réponse MaintiDoc pour WhatsApp et retourne les citations autorisées pour l'acteur."""
    status = response.get("status", "answered")
    badge = STATUS_BADGES.get(status, status)
    timings = response.get("timings") if isinstance(response.get("timings"), dict) else None
    total_s = timings.get("total_s") if timings else None
    trace = response.get("agent_trace") or []

    header = [badge]
    if total_s is not None:
        header.append(f"⏱ {total_s:.2f} s")
    if trace:
        header.append(" → ".join(step["agent"] for step in trace))
    lines = [" | ".join(header)]

    if gen := response.get("generation"):
        if model := gen.get("model"):
            lines.append(f"Modèle : {model}")
        elif gen.get("provider") == "table_lookup":
            lines.append("Lecture directe dans le tableau du manuel")

    lines.append("")
    lines.append(response.get("answer", ""))

    if reg := response.get("register"):
        lines.append("")
        lines.append(f"[MCP] {reg.get('answer', '')}")

    if uncertainties := response.get("uncertainties"):
        lines.append("")
        lines.append("Points d'attention :")
        for item in uncertainties:
            lines.append(f"• {item}")

    if "history" in response:
        rows = response["history"]
        lines.append("")
        if rows:
            lines.append(f"Historique ({len(rows)}) :")
            for row in rows[:10]:
                lines.append(f"• {row.get('ticket_id')} ({row.get('date')}) — {row.get('note')}")
        else:
            lines.append("Aucune intervention enregistrée.")

    if "tickets" in response:
        rows = response["tickets"]
        lines.append("")
        if rows:
            lines.append(f"Tickets ouverts ({len(rows)}) :")
            for row in rows[:10]:
                desc = f" : {row['description']}" if row.get("description") else ""
                lines.append(f"• {row.get('ticket_id')} — {row.get('title')}{desc}")
        else:
            lines.append("Aucun ticket ouvert.")

    citations = [c for c in response.get("citations", []) if citation_allowed(actor, c)]
    if citations:
        lines.append("")
        lines.append(f"Sources citées ({len(citations)}) :")
        for idx, cit in enumerate(citations, 1):
            lines.append(f"[{idx}] {cit['document_id']} · p.{cit['page']} ({cit['element_id']})")
        if support := response.get("support"):
            if quote := support.get("quote", ""):
                lines.append(f"Extrait : « {quote[:220]} »")

    return "\n".join(lines), citations


def format_timings(timings: dict | None) -> str:
    """Met en forme le détail des latences par composant pour la commande `/timings`."""
    if not timings or not timings.get("components"):
        return "Aucun détail de temps disponible."
    total_s = timings.get("total_s")
    lines = [f"⏱ Temps par composant ({total_s:.2f} s total) :" if total_s is not None else "⏱ Temps par composant :"]
    for item in timings["components"]:
        lines.append(f"• {item['component']} : {float(item['duration_s']):.3f} s")
    return "\n".join(lines)


def _recipient_fields(target: str) -> dict[str, str]:
    """Sélectionne la clé d'adressage Meta (`recipient` pour un BSUID, `to` pour un numéro E.164)."""
    key = "recipient" if ("." in target or not target.lstrip("+").isdigit()) else "to"
    return {"messaging_product": "whatsapp", "recipient_type": "individual", key: target}


class WhatsAppClient:
    """Client d'envoi/réception bi-mode : Bridge local Baileys QR prioritaire, sinon Meta Cloud API.

    Dès que `WHATSAPP_BRIDGE_URL` est défini, tous les envois (texte, image PNG,
    note vocale OGG Opus PTT) sont routés en HTTP vers le micro-service Node.js
    `whatsapp_bridge/index.mjs`. Sinon, les requêtes passent par Graph API v25.0.
    """

    def __init__(self):
        """Initialise la session `httpx.Client` sans proxy implicite ni redirection automatique."""
        self.client = httpx.Client(timeout=30.0, trust_env=False, follow_redirects=False)

    def _bridge_url(self) -> str:
        """Retourne l'URL du bridge Baileys si activé dans la configuration, sinon chaîne vide."""
        return read_settings(SETTINGS).get("WHATSAPP_BRIDGE_URL", "").rstrip("/")

    def _cfg(self) -> tuple[str, str, str]:
        """Lit dynamiquement les identifiants Meta Cloud API (jeton, phone_number_id, numéro test)."""
        cfg = read_settings(SETTINGS)
        return (
            cfg["WHATSAPP_ACCESS_TOKEN"],
            cfg["WHATSAPP_PHONE_NUMBER_ID"],
            cfg.get("WHATSAPP_TEST_RECIPIENT", ""),
        )

    def _headers(self, token: str) -> dict[str, str]:
        """Construit l'en-tête d'autorisation Bearer pour la Meta Graph API."""
        return {"Authorization": f"Bearer {token}"}

    def _post_bridge(self, payload: dict) -> bool:
        """Transmet un message sortant au bridge Baileys (`POST /send`). Retourne `False` si le bridge est inactif."""
        bridge = self._bridge_url()
        if not bridge:
            return False
        try:
            resp = self.client.post(f"{bridge}/send", json=payload)
            if resp.status_code >= 400:
                LOGGER.warning("WhatsApp bridge send failed: HTTP %s %s", resp.status_code, resp.text[:200])
        except httpx.HTTPError as error:
            LOGGER.warning("WhatsApp bridge error: %s", error)
        return True

    def _post_message(self, to: str, body: dict) -> httpx.Response | None:
        """Envoie un message via Meta Graph API, avec repli sur `WHATSAPP_TEST_RECIPIENT` pour l'erreur sandbox #131030."""
        token, phone_id, fallback_phone = self._cfg()
        if not token or not phone_id:
            return None
        url = f"https://graph.facebook.com/{GRAPH_VERSION}/{phone_id}/messages"
        headers = {**self._headers(token), "Content-Type": "application/json"}
        resp = self.client.post(url, headers=headers, json={**_recipient_fields(to), **body})
        # La liste blanche gratuite Meta teste les numéros de téléphone, pas les BSUID (code d'erreur #131030).
        if resp.status_code == 400 and "131030" in resp.text and fallback_phone and to != fallback_phone:
            resp = self.client.post(url, headers=headers, json={**_recipient_fields(fallback_phone), **body})
        return resp

    def send_text(self, to: str, text: str) -> None:
        """Envoie un texte (segmenté automatiquement si > 3900 caractères) au destinataire."""
        for chunk in split_chunks(text):
            if self._post_bridge({"to": to, "text": chunk}):
                continue
            resp = self._post_message(to, {"type": "text", "text": {"body": chunk}})
            if resp is not None and resp.status_code >= 400:
                LOGGER.warning("WhatsApp send_text failed: HTTP %s %s", resp.status_code, resp.text[:240])

    def send_buttons(self, to: str, body: str, buttons: list[tuple[str, str]]) -> None:
        """Envoie des boutons de réponse rapide (Cloud API) ou leur équivalent textuel guidé (Bridge Baileys)."""
        if self._bridge_url():
            hints = []
            for btn_id, title in buttons:
                if btn_id.startswith("llm:"):
                    hints.append(f"• /mode {btn_id.split(':', 1)[1]} — {title}")
                elif btn_id == "ticket:approve":
                    hints.append("• Répondez *OUI* pour approuver")
                elif btn_id == "ticket:refuse":
                    hints.append("• Répondez *NON* pour refuser")
                elif btn_id == "src:0":
                    hints.append(f"• /source — {title}")
                elif btn_id == "timings":
                    hints.append("• /timings — Détails temps")
                elif btn_id == "listen":
                    hints.append("• /audio — Écouter la réponse en vocal")
                elif btn_id.startswith("voice:"):
                    hints.append(f"• /voice {btn_id.split(':', 1)[1]} — {title}")
            footer = ("\n\n" + "\n".join(hints)) if hints else ""
            self.send_text(to, body + footer)
            return
        # Contraintes Meta Cloud API pour les boutons interactifs : max 3 boutons, titres <= 20 car., corps <= 1024 car.
        action_buttons = [
            {"type": "reply", "reply": {"id": btn_id, "title": title[:20]}}
            for btn_id, title in buttons[:3]
        ]
        if len(body) > 1000:
            self.send_text(to, body)
            body = "Actions disponibles :"
        resp = self._post_message(
            to,
            {
                "type": "interactive",
                "interactive": {
                    "type": "button",
                    "body": {"text": body},
                    "action": {"buttons": action_buttons},
                },
            },
        )
        if resp is not None and resp.status_code >= 400:
            LOGGER.warning("WhatsApp send_buttons failed: HTTP %s %s", resp.status_code, resp.text[:240])
            self.send_text(to, body)

    def send_image_png(self, to: str, png_bytes: bytes, caption: str = "") -> None:
        """Envoie une image PNG (aperçu de citation) via le bridge en Base64 ou upload média Meta."""
        if self._post_bridge({
            "to": to,
            "image_base64": base64.b64encode(png_bytes).decode("ascii"),
            "caption": caption[:1024],
        }):
            return
        token, phone_id, _ = self._cfg()
        if not token or not phone_id:
            return
        upload = self.client.post(
            f"https://graph.facebook.com/{GRAPH_VERSION}/{phone_id}/media",
            headers=self._headers(token),
            data={"messaging_product": "whatsapp", "type": "image/png"},
            files={"file": ("source.png", png_bytes, "image/png")},
        )
        if upload.status_code >= 400:
            LOGGER.warning("WhatsApp media upload failed: HTTP %s %s", upload.status_code, upload.text[:240])
            return
        media_id = upload.json().get("id")
        if not media_id:
            return
        resp = self._post_message(to, {"type": "image", "image": {"id": media_id, "caption": caption[:1024]}})
        if resp is not None and resp.status_code >= 400:
            LOGGER.warning("WhatsApp send_image failed: HTTP %s %s", resp.status_code, resp.text[:240])

    def send_voice_ogg(self, to: str, ogg_bytes: bytes) -> None:
        """Envoie une réponse vocale neurale Azure TTS en OGG Opus (note vocale PTT sous Baileys)."""
        if self._post_bridge({
            "to": to,
            "audio_base64": base64.b64encode(ogg_bytes).decode("ascii"),
            "ptt": True,
        }):
            return
        token, phone_id, _ = self._cfg()
        if not token or not phone_id:
            return
        upload = self.client.post(
            f"https://graph.facebook.com/{GRAPH_VERSION}/{phone_id}/media",
            headers=self._headers(token),
            data={"messaging_product": "whatsapp", "type": "audio/ogg"},
            files={"file": ("simandoc.ogg", ogg_bytes, "audio/ogg")},
        )
        if upload.status_code >= 400:
            LOGGER.warning("WhatsApp audio upload failed: HTTP %s %s", upload.status_code, upload.text[:240])
            return
        media_id = upload.json().get("id")
        if not media_id:
            return
        resp = self._post_message(to, {"type": "audio", "audio": {"id": media_id}})
        if resp is not None and resp.status_code >= 400:
            LOGGER.warning("WhatsApp send_voice failed: HTTP %s %s", resp.status_code, resp.text[:240])

    def download_media(self, media_id: str, max_bytes: int) -> tuple[bytes | None, str]:
        """Télécharge un média Cloud API en 2 étapes (métadonnées + téléchargement binaire borné)."""
        token, _, _ = self._cfg()
        if not token:
            return None, ""
        meta = self.client.get(
            f"https://graph.facebook.com/{GRAPH_VERSION}/{media_id}",
            headers=self._headers(token),
        )
        if meta.status_code != 200:
            return None, ""
        info = meta.json()
        media_url = info.get("url")
        mime = info.get("mime_type", "")
        if not media_url or (info.get("file_size") or 0) > max_bytes:
            return None, mime
        file_resp = self.client.get(media_url, headers=self._headers(token))
        if file_resp.status_code != 200 or len(file_resp.content) > max_bytes:
            return None, mime
        return file_resp.content, mime


class SimanDocWhatsApp:
    """Orchestrateur métier WhatsApp thread-safe gérant sessions, déduplication, commandes et HITL."""

    def __init__(self):
        """Initialise le client WhatsApp, le cache des sessions par expéditeur et l'anneau de déduplication."""
        self.wa = WhatsAppClient()
        self.sessions: dict[str, dict] = {}
        self.seen_ids: deque[str] = deque(maxlen=512)
        self.lock = Lock()

    def mark_seen(self, message_id: str) -> bool:
        """Enregistre `message_id` de manière atomique ; retourne `False` si déjà traité (anti-doublon webhook)."""
        if not message_id:
            return True
        with self.lock:
            if message_id in self.seen_ids:
                return False
            self.seen_ids.append(message_id)
            return True

    def _session(self, sender: str) -> dict:
        """Retourne (ou initialise sous verrou) la session dédiée à l'expéditeur WhatsApp (`sender`)."""
        with self.lock:
            if sender not in self.sessions:
                self.sessions[sender] = {
                    "token": None,
                    "messages": [],
                    "clarification": None,
                    "pending_ticket": None,
                    "last_citations": [],
                    "last_timings": None,
                    "last_spoken": "",
                    **default_preferences(),
                }
            return self.sessions[sender]

    def _actor(self, session: dict):
        token = session.get("token")
        if not token:
            return None
        try:
            return authenticate(token)
        except PermissionError:
            session["token"] = None
            return None

    def _clear_pending(self, session: dict, actor=None) -> None:
        pending = session.get("pending_ticket")
        if pending:
            if actor:
                audit("ticket_approval", actor, "cancelled")
            graph_app.checkpointer.delete_thread(pending["config"]["configurable"]["thread_id"])
        session["pending_ticket"] = None
        session["clarification"] = None

    def _mode_text(self, session: dict) -> str:
        voice_mode = VOICE_MODE_LABELS.get(session.get("voice_reply", "off"), "Désactivé")
        tts_line = voice_mode if voice.is_tts_configured() else "non configuré"
        return (
            f"⚙️ Configuration {BOT_NAME} (WhatsApp)\n"
            f"• Modèle : {PROVIDER_LABELS.get(session['provider'], session['provider'])}\n"
            f"• BGE-M3 : {session['bge_provider']}\n"
            f"• CLIP : {session['clip_provider']}\n"
            f"• Reranker : {session['reranker_provider']}\n"
            f"• Transcription (STT) : {'actif' if voice.is_configured() else 'non configuré'}\n"
            f"• Réponse audio (Azure TTS) : {tts_line}"
        )

    def _send_voice_reply(self, sender: str, spoken_text: str) -> bool:
        if not voice.is_tts_configured() or not spoken_text:
            return False
        ogg_bytes = voice.synthesize_speech(spoken_text)
        if not ogg_bytes:
            return False
        self.wa.send_voice_ogg(sender, ogg_bytes)
        return True

    def handle_command(self, sender: str, text: str) -> None:
        """Exécute les commandes texte WhatsApp (`/login`, `/logout`, `/new`, `/mode`, `/voice`, `/audio`, `/manuals`, `/timings`, `/source`, `/call`)."""
        session = self._session(sender)
        parts = text.strip().split(None, 1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in {"/start", "/help", "aide", "help"}:
            call_url = read_settings(SETTINGS).get("SIMANDOC_CALL_URL", "")
            call_line = f"\n• /call — Lien appel vocal/vidéo ({call_url})" if call_url else ""
            self.wa.send_text(
                sender,
                f"👋 Bienvenue sur {BOT_NAME} (MaintiDoc WhatsApp) !\n\n"
                "Commandes :\n"
                "• /login <votre_code> — Se connecter\n"
                "• /manuals — Lister vos manuels autorisés\n"
                "• /mode — Choisir le modèle (Groq Qwen3.8, Azure, Ollama)\n"
                "• /voice [on|auto|off] — Activer/désactiver les réponses vocales IA\n"
                "• /audio — Écouter la dernière réponse en message vocal\n"
                "• /source — Afficher l'image de la dernière source citée\n"
                "• /timings — Temps d'exécution par composant\n"
                "• /new — Nouvelle demande (efface le contexte)\n"
                "• /logout — Se déconnecter"
                f"{call_line}\n\n"
                "Envoyez une question texte, une photo 📷 ou un message vocal 🎙️.",
            )
            return

        if cmd == "/login":
            if not arg:
                self.wa.send_text(sender, "Usage : /login <votre_code_MaintiDoc>")
                return
            try:
                actor = authenticate(arg)
            except PermissionError:
                self.wa.send_text(sender, "🔒 Code MaintiDoc invalide.")
                return
            audit("login", actor)
            self._clear_pending(session, actor)
            session["token"] = arg
            session["messages"].clear()
            docs = allowed_documents(actor)
            eqs = allowed_equipments(actor)
            self.wa.send_text(
                sender,
                f"✅ Connecté en tant que {actor.name} (rôle : {actor.role})\n"
                f"• Manuels : {', '.join(docs) or 'aucun'}\n"
                f"• Équipements MCP : {', '.join(eqs) or 'aucun (lecture seule)'}\n\n"
                + self._mode_text(session),
            )
            return

        if cmd == "/logout":
            actor = self._actor(session)
            self._clear_pending(session, actor)
            session["token"] = None
            session["messages"].clear()
            session["last_citations"] = []
            session["last_timings"] = None
            self.wa.send_text(sender, "👋 Session fermée.")
            return

        actor = self._actor(session)
        if not actor:
            self.wa.send_text(sender, "🔒 Connectez-vous d'abord avec : /login <votre_code_MaintiDoc>")
            return

        if cmd == "/new":
            self._clear_pending(session, actor)
            session["messages"].clear()
            self.wa.send_text(sender, "🧹 Contexte réinitialisé. Posez votre nouvelle question.")
            return

        if cmd == "/call":
            call_url = read_settings(SETTINGS).get("SIMANDOC_CALL_URL", "")
            self.wa.send_text(
                sender,
                f"📹 Lien appel vocal/vidéo {BOT_NAME} :\n{call_url}"
                if call_url else "ℹ️ Aucun lien d'appel configuré (définissez SIMANDOC_CALL_URL dans .env).",
            )
            return

        if cmd == "/mode":
            choice = arg.lower()
            if choice in PROVIDER_LABELS:
                session["provider"] = choice
                self.wa.send_text(sender, f"✅ Modèle sélectionné : {PROVIDER_LABELS[choice]}")
                return
            self.wa.send_buttons(
                sender,
                self._mode_text(session) + "\n\nChoisissez le modèle :",
                [
                    ("llm:groq_qwen", "Groq Qwen3.8-27B"),
                    ("llm:azure", "Azure GPT-4.1-mini"),
                    ("llm:ollama", "Qwen local"),
                ],
            )
            return

        if cmd == "/voice":
            if not voice.is_tts_configured():
                self.wa.send_text(sender, "⚠️ La synthèse vocale nécessite AZURE_SPEECH_KEY et AZURE_SPEECH_REGION dans .env.")
                return
            choice = arg.lower()
            if choice in {"on", "oui", "always", "toujours"}:
                session["voice_reply"] = "on"
                self.wa.send_text(sender, f"🔊 Réponses audio IA : {VOICE_MODE_LABELS['on']}")
                return
            if choice in {"off", "non", "stop", "texte"}:
                session["voice_reply"] = "off"
                self.wa.send_text(sender, f"🔇 Réponses audio IA : {VOICE_MODE_LABELS['off']}")
                return
            if choice == "auto":
                session["voice_reply"] = "auto"
                self.wa.send_text(sender, f"🔊 Réponses audio IA : {VOICE_MODE_LABELS['auto']}")
                return
            if choice:
                self.wa.send_text(sender, "Usage : /voice on | /voice auto | /voice off")
                return
            cur = VOICE_MODE_LABELS.get(session.get("voice_reply", "off"), "Désactivé")
            self.wa.send_buttons(
                sender,
                f"🔊 Réponses audio IA (Azure Speech) : {cur}\n\nChoisissez un mode :",
                [
                    ("voice:auto", "Auto (si vocal reçu)"),
                    ("voice:on", "Toujours (audio + texte)"),
                    ("voice:off", "Désactivé (texte seul)"),
                ],
            )
            return

        if cmd in {"/audio", "/listen", "/ecouter"}:
            spoken = session.get("last_spoken") or ""
            if not voice.is_tts_configured():
                self.wa.send_text(sender, "⚠️ La synthèse vocale n'est pas configurée.")
                return
            if not spoken:
                self.wa.send_text(sender, "Aucune réponse récente à lire.")
                return
            if not self._send_voice_reply(sender, spoken):
                self.wa.send_text(sender, "⚠️ Impossible de générer la réponse audio.")
            return

        if cmd == "/manuals":
            docs = allowed_documents(actor)
            eqs = allowed_equipments(actor)
            self.wa.send_text(
                sender,
                f"📚 Manuels accessibles ({actor.name}) :\n"
                + ("\n".join(f"• {d}" for d in docs) if docs else "Aucun manuel.")
                + (f"\n\n🔧 Équipements MCP :\n" + "\n".join(f"• {e}" for e in eqs) if eqs else ""),
            )
            return

        if cmd == "/timings":
            self.wa.send_text(sender, format_timings(session.get("last_timings")))
            return

        if cmd == "/source":
            cits = session.get("last_citations") or []
            if not cits:
                self.wa.send_text(sender, "Aucune source citée récemment.")
                return
            png, caption = render_citation_png(actor, cits[0])
            if png:
                self.wa.send_image_png(sender, png, caption=caption)
            else:
                self.wa.send_text(sender, "⚠️ Source indisponible ou accès refusé.")
            return

        self.wa.send_text(sender, "Commande inconnue. Envoyez /help pour la liste des commandes.")

    def handle_button(self, sender: str, button_id: str) -> None:
        """Traite les actions issues des boutons interactifs Cloud API ou des confirmations `OUI`/`NON`."""
        session = self._session(sender)
        actor = self._actor(session)
        if not actor:
            self.wa.send_text(sender, "🔒 Session expirée. Reconnectez-vous avec /login <code_MaintiDoc>.")
            return

        if button_id.startswith("llm:"):
            choice = button_id.split(":", 1)[1]
            if choice in PROVIDER_LABELS:
                session["provider"] = choice
                self.wa.send_text(sender, f"✅ Modèle sélectionné : {PROVIDER_LABELS[choice]}")
            return

        if button_id.startswith("voice:"):
            mode = button_id.split(":", 1)[1]
            if mode in VOICE_MODE_LABELS:
                session["voice_reply"] = mode
                self.wa.send_text(sender, f"🔊 Réponses audio IA : {VOICE_MODE_LABELS[mode]}")
            return

        if button_id == "listen":
            spoken = session.get("last_spoken") or ""
            if not spoken or not self._send_voice_reply(sender, spoken):
                self.wa.send_text(sender, "⚠️ Impossible de générer la réponse audio.")
            return

        if button_id == "timings":
            self.wa.send_text(sender, format_timings(session.get("last_timings")))
            return

        if button_id == "src:0":
            cits = session.get("last_citations") or []
            if not cits:
                self.wa.send_text(sender, "Source expirée.")
                return
            png, caption = render_citation_png(actor, cits[0])
            if png:
                self.wa.send_image_png(sender, png, caption=caption)
            else:
                self.wa.send_text(sender, "⚠️ Source indisponible ou accès refusé.")
            return

        if button_id in {"ticket:approve", "ticket:refuse"}:
            pending = session.get("pending_ticket")
            if not pending:
                self.wa.send_text(sender, "Aucun brouillon en attente.")
                return
            approved = button_id == "ticket:approve"
            try:
                reply = resume_ticket(graph_app, pending["config"], pending["draft"], approved, token=session["token"])
            except (PermissionError, ValueError) as error:
                self.wa.send_text(sender, f"⚠️ {error}")
            else:
                text, _ = format_response(reply, actor)
                self.wa.send_text(sender, text)
            finally:
                graph_app.checkpointer.delete_thread(pending["config"]["configurable"]["thread_id"])
                session["pending_ticket"] = None

    def handle_request(
        self,
        sender: str,
        text: str | None,
        photo_bytes: bytes | None,
        *,
        from_voice: bool = False,
    ) -> None:
        """Soumet une requête WhatsApp (texte, photo ou vocal transcrit) au graphe LangGraph avec HITL.

        En présence d'un brouillon de ticket en attente (non expiré), accepte également
        les confirmations textuelles naturelles (`oui`/`ok`/`valider` vs `non`/`annuler`)
        pour une compatibilité fluide avec le mode Bridge Baileys.
        """
        session = self._session(sender)
        actor = self._actor(session)
        if not actor:
            self.wa.send_text(sender, "🔒 Connectez-vous d'abord avec : /login <votre_code_MaintiDoc>")
            return

        pending = session.get("pending_ticket")
        if pending:
            if pending["config"]["configurable"]["approval_deadline"] <= monotonic():
                self._clear_pending(session, actor)
            else:
                decision = (text or "").strip().lower()
                if decision in {"oui", "yes", "ok", "approuver", "valider"}:
                    self.handle_button(sender, "ticket:approve")
                    return
                if decision in {"non", "no", "refuser", "annuler"}:
                    self.handle_button(sender, "ticket:refuse")
                    return
                self.wa.send_text(sender, "⏳ Un brouillon de ticket attend votre décision : répondez *OUI* pour approuver, *NON* pour refuser, ou /new pour annuler.")
                return

        if photo_bytes and not text:
            session["clarification"] = {"question": "Analyse cette photo.", "photo": photo_bytes}
            self.wa.send_text(sender, "📷 Photo reçue ! Quelle est votre question sur cette photo ?")
            return

        message = (text or "").strip()
        if not message:
            return
        if len(message) > QUESTION_LIMIT:
            self.wa.send_text(sender, f"⚠️ Question trop longue (maximum {QUESTION_LIMIT} caractères).")
            return

        question, photo = merge_clarification(session["clarification"], message, photo_bytes)
        try:
            output, config = start_request(
                graph_app,
                question,
                photo,
                token=session["token"],
                provider=session["provider"],
                clip_provider=session["clip_provider"],
                bge_provider=session["bge_provider"],
                reranker_provider=session["reranker_provider"],
                chat_history=recent_dialogue(session["messages"], session["provider"]),
                session_context=recent_session_context(
                    session["messages"], clarification=session["clarification"],
                ),
            )
        except (PermissionError, ValueError) as error:
            self.wa.send_text(sender, f"⚠️ {error}")
            return

        interruptions = output.get("__interrupt__", ())
        if interruptions:
            draft = interruptions[0].value["draft"]
            session["clarification"] = None
            session["pending_ticket"] = {"config": config, "draft": draft}
            self.wa.send_buttons(
                sender,
                "📝 Vérifier le brouillon de ticket\n"
                "Aucun ticket n'a encore été créé. Confirmez-vous ?\n\n"
                f"• Équipement : {draft['equipment_id']}\n"
                f"• Titre : {draft['title']}\n"
                f"• Description : {draft['description']}",
                [("ticket:approve", "✅ Approuver"), ("ticket:refuse", "❌ Refuser")],
            )
            return

        response = output["result"]
        session["messages"] = [*session["messages"][-14:], ("user", message), ("assistant", response)]
        if response["status"] == "needs_clarification" and not response.get("restart"):
            session["clarification"] = {
                "question": question,
                "photo": output.get("user_photo"),
                "prompt": response.get("answer", ""),
            }
        elif not social_intent(message):
            session["clarification"] = None

        reply_text, citations = format_response(response, actor)
        spoken_text = voice.build_spoken_reply(response, citations)
        session["last_citations"] = citations
        session["last_timings"] = response.get("timings")
        session["last_spoken"] = spoken_text

        voice_mode = session.get("voice_reply", "off")
        should_speak = bool(
            voice.is_tts_configured()
            and spoken_text
            and (voice_mode == "on" or (voice_mode == "auto" and from_voice))
        )

        buttons = []
        if citations:
            buttons.append(("src:0", f"📄 Source p.{citations[0]['page']}"))
        if voice.is_tts_configured() and spoken_text and not should_speak:
            buttons.append(("listen", "🔊 Écouter"))
        if session["last_timings"] and session["last_timings"].get("components"):
            buttons.append(("timings", "⏱ Détails temps"))
        if buttons:
            self.wa.send_buttons(sender, reply_text, buttons)
        else:
            self.wa.send_text(sender, reply_text)
        if should_speak:
            self._send_voice_reply(sender, spoken_text)

    def process_message(self, message: dict) -> None:
        """Point d'entrée thread-worker pour un message entrant au format Meta WhatsApp Cloud API."""
        sender = message.get("from") or message.get("from_user_id") or ""
        msg_id = message.get("id", "")
        if not sender or not self.mark_seen(msg_id):
            return
        msg_type = message.get("type")
        LOGGER.info("WhatsApp inbound message type=%s", msg_type)
        try:
            if msg_type == "text":
                body = (message.get("text") or {}).get("body", "").strip()
                if body.startswith("/") or body.lower() in {"aide", "help"}:
                    self.handle_command(sender, body)
                else:
                    self.handle_request(sender, body, None)
            elif msg_type == "interactive":
                interactive = message.get("interactive") or {}
                btn = interactive.get("button_reply") or interactive.get("list_reply") or {}
                if btn_id := btn.get("id"):
                    self.handle_button(sender, btn_id)
            elif msg_type == "image":
                img = message.get("image") or {}
                caption = (img.get("caption") or "").strip()
                photo_bytes, _ = self.wa.download_media(img.get("id", ""), PHOTO_BYTES)
                if not photo_bytes:
                    self.wa.send_text(sender, "⚠️ Photo trop volumineuse (5 Mio max) ou impossible à télécharger.")
                    return
                self.handle_request(sender, caption, photo_bytes)
            elif msg_type == "audio":
                session = self._session(sender)
                if not self._actor(session):
                    self.wa.send_text(sender, "🔒 Connectez-vous d'abord avec : /login <votre_code_MaintiDoc>")
                    return
                if not voice.is_configured():
                    self.wa.send_text(sender, "⚠️ La transcription vocale nécessite GROQ_API_KEY dans .env.")
                    return
                audio = message.get("audio") or {}
                audio_bytes, mime = self.wa.download_media(audio.get("id", ""), voice.MAX_AUDIO_BYTES)
                if not audio_bytes:
                    self.wa.send_text(sender, "⚠️ Audio trop volumineux (10 Mio max) ou impossible à télécharger.")
                    return
                mime = mime or audio.get("mime_type") or "audio/ogg"
                ext = "mp3" if "mpeg" in mime else "m4a" if "mp4" in mime else "ogg"
                transcript = voice.transcribe_audio(audio_bytes, filename=f"voice.{ext}", mime_type=mime)
                if not transcript:
                    self.wa.send_text(sender, "⚠️ Impossible de transcrire le message vocal. Réessayez.")
                    return
                self.wa.send_text(sender, f"🎙️ Transcription : « {transcript} »")
                self.handle_request(sender, transcript, None, from_voice=True)
        except Exception:
            LOGGER.exception("Failed processing WhatsApp message")

    def process_bridge_event(self, event: dict) -> None:
        """Point d'entrée thread-worker pour un événement entrant relayé par le bridge Node.js Baileys."""
        sender = str(event.get("sender") or "")
        msg_id = str(event.get("id") or "")
        if not sender or not self.mark_seen(msg_id):
            return
        msg_type = event.get("type")
        LOGGER.info("WhatsApp bridge inbound type=%s", msg_type)
        try:
            if msg_type == "text":
                body = str(event.get("text") or "").strip()
                if body.startswith("/") or body.lower() in {"aide", "help"}:
                    self.handle_command(sender, body)
                else:
                    self.handle_request(sender, body, None)
            elif msg_type == "image":
                raw = base64.b64decode(event.get("media_base64") or "")
                if not raw or len(raw) > PHOTO_BYTES:
                    self.wa.send_text(sender, "⚠️ Photo trop volumineuse (5 Mio max).")
                    return
                caption = str(event.get("text") or "").strip()
                self.handle_request(sender, caption, raw)
            elif msg_type == "audio":
                session = self._session(sender)
                if not self._actor(session):
                    self.wa.send_text(sender, "🔒 Connectez-vous d'abord avec : /login <votre_code_MaintiDoc>")
                    return
                if not voice.is_configured():
                    self.wa.send_text(sender, "⚠️ La transcription vocale nécessite GROQ_API_KEY dans .env.")
                    return
                audio_bytes = base64.b64decode(event.get("media_base64") or "")
                if not audio_bytes or len(audio_bytes) > voice.MAX_AUDIO_BYTES:
                    self.wa.send_text(sender, "⚠️ Audio trop volumineux (10 Mio max).")
                    return
                mime = str(event.get("mime_type") or "audio/ogg")
                ext = "mp3" if "mpeg" in mime else "m4a" if "mp4" in mime else "ogg"
                transcript = voice.transcribe_audio(audio_bytes, filename=f"voice.{ext}", mime_type=mime)
                if not transcript:
                    self.wa.send_text(sender, "⚠️ Impossible de transcrire le message vocal. Réessayez.")
                    return
                self.wa.send_text(sender, f"🎙️ Transcription : « {transcript} »")
                self.handle_request(sender, transcript, None, from_voice=True)
        except Exception:
            LOGGER.exception("Failed processing WhatsApp bridge event")


BOT = SimanDocWhatsApp()


async def _send_response(send, status: int, body: bytes, content_type: str = "application/json") -> None:
    """Envoie une réponse HTTP ASGI complète."""
    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [(b"content-type", content_type.encode("ascii"))],
    })
    await send({"type": "http.response.body", "body": body})


async def _read_body(receive, limit: int = 1024 * 1024) -> bytes:
    """Lit le corps de requête ASGI avec plafond de taille strict (protection contre l'épuisement mémoire)."""
    chunks = []
    size = 0
    while True:
        event = await receive()
        chunk = event.get("body", b"")
        size += len(chunk)
        if size > limit:
            raise ValueError("Payload too large")
        chunks.append(chunk)
        if not event.get("more_body", False):
            break
    return b"".join(chunks)


async def asgi_app(scope, receive, send):
    """Application ASGI 3.0 exposant `/health`, `/bridge/inbound` (Baileys) et `/webhook` (Meta Cloud API).

    Sécurité :
    - `GET /webhook` : vérifie `hub.verify_token` par comparaison à temps constant avant de renvoyer `hub.challenge`.
    - `POST /webhook` : rejette (HTTP 403) toute requête dont la signature HMAC-SHA256 `X-Hub-Signature-256` est invalide.
    - Déporte chaque message dans un `Thread(daemon=True)` pour répondre immédiatement `200 OK` au webhook.
    """
    if scope["type"] == "lifespan":
        while True:
            event = await receive()
            if event["type"] == "lifespan.startup":
                LOGGER.info("SIMANDOC WhatsApp webhook ready on /webhook")
                await send({"type": "lifespan.startup.complete"})
            elif event["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return
        return
    if scope["type"] != "http":
        return

    method = scope["method"]
    path = scope["path"].rstrip("/") or "/"
    if method == "GET" and path == "/health":
        await _send_response(send, 200, b'{"status":"ok","bot":"SIMANDOC-WhatsApp"}')
        return

    if method == "POST" and path == "/bridge/inbound":
        try:
            raw_body = await _read_body(receive, limit=16 * 1024 * 1024)
            event = json.loads(raw_body.decode("utf-8"))
        except ValueError:
            await _send_response(send, 400, b'{"error":"invalid_payload"}')
            return
        Thread(target=BOT.process_bridge_event, args=(event,), daemon=True).start()
        await _send_response(send, 200, b'{"status":"ok"}')
        return

    if path != "/webhook":
        await _send_response(send, 404, b'{"error":"not_found"}')
        return

    cfg = read_settings(SETTINGS)
    if method == "GET":
        params = parse_qs(scope.get("query_string", b"").decode("utf-8", errors="replace"))
        mode = (params.get("hub.mode") or [""])[0]
        token = (params.get("hub.verify_token") or [""])[0]
        challenge = (params.get("hub.challenge") or [""])[0]
        expected = cfg.get("WHATSAPP_VERIFY_TOKEN", "")
        if mode == "subscribe" and expected and hmac.compare_digest(token, expected):
            await _send_response(send, 200, challenge.encode("utf-8"), "text/plain; charset=utf-8")
            return
        await _send_response(send, 403, b"Forbidden", "text/plain")
        return

    if method == "POST":
        try:
            raw_body = await _read_body(receive)
        except ValueError:
            await _send_response(send, 413, b'{"error":"payload_too_large"}')
            return
        headers = {k.lower(): v.decode("latin1") for k, v in scope.get("headers", ())}
        if not verify_signature(raw_body, headers.get(b"x-hub-signature-256", ""), cfg.get("WHATSAPP_APP_SECRET", "")):
            await _send_response(send, 403, b'{"error":"invalid_signature"}')
            return
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except ValueError:
            await _send_response(send, 400, b'{"error":"invalid_json"}')
            return
        for entry in payload.get("entry") or ():
            for change in entry.get("changes") or ():
                value = change.get("value") or {}
                for status_item in value.get("statuses") or ():
                    st = status_item.get("status")
                    errs = [
                        {"code": e.get("code"), "title": e.get("title"), "details": (e.get("error_data") or {}).get("details")}
                        for e in (status_item.get("errors") or ())
                    ]
                    if errs or st == "failed":
                        LOGGER.warning("WhatsApp delivery status=%s errors=%s", st, errs)
                    else:
                        LOGGER.info("WhatsApp delivery status=%s", st)
                for message in value.get("messages") or ():
                    Thread(target=BOT.process_message, args=(message,), daemon=True).start()
        await _send_response(send, 200, b'{"status":"ok"}')
        return

    await _send_response(send, 405, b'{"error":"method_not_allowed"}')


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("WHATSAPP_PORT", "8001"))
    uvicorn.run(asgi_app, host="0.0.0.0", port=port, log_level="warning")
