"""
===============================================================================
SIMANDOC (SimanDocBot) — Interface Bot Telegram (Long-Polling + Vocal + HITL)
===============================================================================
Statut du fichier : Interface active (canal mobile terrain Telegram).

Rôle dans l'architecture globale (Étape 5 — Déploiement Multi-Canaux) :
    Ce module déploie l'assistant MaintiDoc / SIMANDOC sur Telegram pour les
    techniciens en mobilité sur site industriel. Il réutilise exactement le
    même graphe multi-agents LangGraph (`agent_graph.app`), la même politique
    RBAC et le même serveur MCP que l'interface web.

Choix d'architecture technique :
    - **Long-polling HTTP (`getUpdates`, timeout 30 s)** via `httpx.Client`
      plutôt qu'un webhook : aucun nom de domaine public ni certificat TLS
      entrant n'est requis, tout en éliminant toute dépendance SDK tierce lourde.
    - **Confidentialité des accès** : refus strict des groupes (`chat.type != "private"`)
      et **suppression automatique du message `/login <code_personnel>`** dès
      réception (`deleteMessage`) pour éviter que le secret ne reste visible
      dans l'historique de discussion.
    - **Multimodalité complète** : texte, photos terrain (max 5 Mio), messages
      vocaux transcrits par Groq Whisper / Azure STT (`maintidoc.voice`) et
      réponses vocales neurales Azure TTS en OGG Opus (`sendVoice`).
    - **Sources vérifiées & HITL** : aperçu PNG des pages PDF citées via
      PyMuPDF après revérification ACL (`src:idx`), et boutons inline
      Approuver/Refuser (`ticket:approve` / `ticket:refuse`) pour les tickets MCP.

Appelants / Clients :
    Lancé via `uv run python scripts/telegram_bot.py` ou le service Docker
    `telegram-bot` (requiert `TELEGRAM_BOT_TOKEN` dans `.env`).

Dépendances principales :
    - `httpx` : client HTTP synchrone (TLS direct, `trust_env=False`, pas de redirections).
    - `PIL` (Pillow) & `pymupdf` (import paresseux) : rastérisation PNG des citations.
    - `agent_graph`, `mcp_workflow`, `maintidoc.*` (RBAC, citations, voice STT/TTS).
===============================================================================
"""
# Tampon mémoire pour convertir les figures extraites en octets PNG sans fichier temporaire.
from io import BytesIO
# Journalisation applicative (réduction du bruit HTTP d'httpx/httpcore).
import logging
# Manipulation du `sys.path` pour importer les modules frères de `scripts/`.
import sys
# Temporisation entre deux tentatives en cas d'erreur réseau sur le long-polling Telegram.
import time
# Manipulation de chemins système.
from pathlib import Path
# Horloge monotone utilisée pour vérifier l'expiration (5 min) des brouillons HITL en attente.
from time import monotonic

# Client HTTP robuste pour communiquer directement avec la Bot API Telegram (JSON + multipart).
import httpx
# Pillow : chargement et export PNG des figures techniques citées.
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Graphe multi-agents LangGraph compilé avec checkpointer mémoire.
from agent_graph import app
# Connecteurs d'encodeurs cloud (Cloudflare/Roboflow) et pipeline vocal STT/TTS (`maintidoc.voice`).
from maintidoc import cloudflare_bge, roboflow_clip, voice
# Contrôle d'accès ACL et résolution physique vérifiée des PDF et figures citées.
from maintidoc.citations import citation_allowed, citation_image, citation_pdf
# Lecture sécurisée des variables `.env` (`TELEGRAM_BOT_TOKEN`).
from maintidoc.cloud_backend import read_settings
# Mémoire conversationnelle récente et fusion des clarifications multi-tours.
from maintidoc.conversation import (
    merge_clarification, recent_dialogue, recent_session_context, social_intent,
)
# Politique RBAC, limites de taille photo/question, journal d'audit et authentification.
from maintidoc.security import (
    PHOTO_BYTES, QUESTION_LIMIT, ROLES, allowed_documents, audit, authenticate,
)
# Point d'entrée du workflow LangGraph + MCP (démarrage et reprise HITL).
from mcp_workflow import allowed_equipments, resume_ticket, start_request

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
LOGGER = logging.getLogger("maintidoc.telegram")

BOT_NAME = "SIMANDOC"
# Marge de sécurité sous la limite officielle Telegram de 4096 caractères par message texte.
TELEGRAM_MAX_TEXT = 3900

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
    "groq_qwen": "Groq Qwen3.8-27B (Texte & Vision)",
    "azure": "Azure GPT-4.1-mini (Texte & Vision)",
    "groq": "Groq GPT-OSS 20B",
    "ollama": "Qwen local (Ollama)",
    "ollama_finetuned": "Qwen fine-tuné (local)",
}

VOICE_MODE_LABELS = {
    "auto": "Auto (si vocal reçu)",
    "on": "Toujours (audio + texte)",
    "off": "Désactivé (texte seul)",
}


def default_preferences() -> dict[str, str]:
    """Détermine les préférences initiales de session selon les services cloud configurés.

    Active par défaut les encodeurs cloud (Cloudflare BGE/Reranker, Roboflow CLIP)
    s'ils sont disponibles, ainsi que le mode vocal `auto` (réponse audio si l'opérateur
    envoie un message vocal) dès qu'Azure TTS est configuré.
    """
    cf = "cloudflare" if cloudflare_bge.is_configured() else "local"
    rf = "roboflow" if roboflow_clip.is_configured() else "local"
    return {
        "provider": "groq_qwen",
        "bge_provider": cf,
        "clip_provider": rf,
        "reranker_provider": cf,
        "voice_reply": "auto" if voice.is_tts_configured() else "off",
    }


def split_chunks(text: str, limit: int = TELEGRAM_MAX_TEXT) -> list[str]:
    """Découpe un texte long en segments conformes à la limite Telegram en privilégiant les sauts de ligne."""
    text = text.strip()
    if len(text) <= limit:
        return [text]
    chunks = []
    remaining = text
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
    """Rastérise une page PDF ou une figure citée en octets PNG après revérification RBAC et SHA-256.

    Paramètres
    ----------
    actor : Actor
        Opérateur authentifié demandant l'aperçu via le bouton inline `src:idx`.
    citation : dict
        Métadonnées de la citation (`document_id`, `page`, `element_id`).

    Retourne
    --------
    tuple[bytes | None, str]
        `(octets_PNG_ou_None, légende)` ; retourne `None` si l'accès est refusé ou le fichier altéré.
    """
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
    """Formate la réponse structurée LangGraph en message lisible Telegram et filtre les citations RBAC.

    Retourne
    --------
    tuple[str, list[dict]]
        `(texte_prêt_à_envoyer, citations_autorisées)` pour alimenter les boutons d'aperçu PNG.
    """
    status = response.get("status", "answered")
    badge = STATUS_BADGES.get(status, status)
    timings = response.get("timings") if isinstance(response.get("timings"), dict) else None
    total_s = timings.get("total_s") if timings else None
    trace = response.get("agent_trace") or []

    header_parts = [badge]
    if total_s is not None:
        header_parts.append(f"⏱ {total_s:.2f} s")
    if trace:
        header_parts.append(" → ".join(step["agent"] for step in trace))
    lines = [" | ".join(header_parts)]

    if gen := response.get("generation"):
        model = gen.get("model")
        if model:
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
            quote = support.get("quote", "")
            if quote:
                lines.append(f"Extrait : « {quote[:220]} »")

    return "\n".join(lines), citations


def format_timings(timings: dict | None) -> str:
    """Met en forme la ventilation des temps d'exécution par composant pour le bouton `⏱ Détails temps`."""
    if not timings or not timings.get("components"):
        return "Aucun détail de temps disponible."
    total_s = timings.get("total_s")
    lines = [f"⏱ Temps par composant ({total_s:.2f} s total) :" if total_s is not None else "⏱ Temps par composant :"]
    for item in timings["components"]:
        lines.append(f"• {item['component']} : {float(item['duration_s']):.3f} s")
    return "\n".join(lines)


class TelegramClient:
    """Client HTTP minimaliste pour la Telegram Bot API (sans SDK tiers).

    Utilise `httpx.Client(trust_env=False, follow_redirects=False)` pour éviter toute
    interception proxy involontaire ou redirection de jeton. Gère les envois texte,
    photo PNG, note vocale OGG Opus, téléchargement borné de fichiers et callbacks inline.
    """

    def __init__(self, token: str):
        """Initialise les URLs de base de la Bot API et la session HTTP persistante."""
        self.token = token
        self.base = f"https://api.telegram.org/bot{token}"
        self.file_base = f"https://api.telegram.org/file/bot{token}"
        self.client = httpx.Client(timeout=45.0, trust_env=False, follow_redirects=False)

    def call(self, method: str, payload: dict | None = None, *, timeout: float | None = None) -> dict:
        """Invoque une méthode JSON de la Telegram Bot API et vérifie le drapeau `ok`."""
        resp = self.client.post(f"{self.base}/{method}", json=payload or {}, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        if not data.get("ok"):
            raise RuntimeError(f"Telegram API error on {method}")
        return data.get("result")

    def send_text(self, chat_id: int, text: str, reply_markup: dict | None = None) -> None:
        """Envoie un message texte découpé en morceaux, en attachant les boutons inline au dernier bloc."""
        chunks = split_chunks(text)
        for index, chunk in enumerate(chunks):
            payload = {"chat_id": chat_id, "text": chunk}
            if reply_markup and index == len(chunks) - 1:
                payload["reply_markup"] = reply_markup
            self.call("sendMessage", payload)

    def send_photo(self, chat_id: int, png_bytes: bytes, caption: str = "") -> None:
        """Envoie un aperçu PNG de page ou figure documentaire via `sendPhoto` multipart."""
        resp = self.client.post(
            f"{self.base}/sendPhoto",
            data={"chat_id": str(chat_id), "caption": caption[:1024]},
            files={"photo": ("source.png", png_bytes, "image/png")},
        )
        resp.raise_for_status()

    def send_voice(self, chat_id: int, ogg_bytes: bytes, caption: str = "") -> None:
        """Envoie une note vocale synthétisée par Azure TTS au format natif `audio/ogg` (Opus)."""
        data = {"chat_id": str(chat_id)}
        if caption:
            data["caption"] = caption[:1024]
        resp = self.client.post(
            f"{self.base}/sendVoice",
            data=data,
            files={"voice": ("simandoc.ogg", ogg_bytes, "audio/ogg")},
        )
        resp.raise_for_status()

    def download_file(self, file_id: str, max_bytes: int) -> bytes | None:
        """Télécharge un média Telegram (photo ou vocal) en appliquant un double contrôle de taille maximale."""
        info = self.call("getFile", {"file_id": file_id})
        file_path = info.get("file_path")
        file_size = info.get("file_size") or 0
        if not file_path or file_size > max_bytes:
            return None
        resp = self.client.get(f"{self.file_base}/{file_path}", timeout=30.0)
        resp.raise_for_status()
        return resp.content if len(resp.content) <= max_bytes else None

    def send_action(self, chat_id: int, action: str = "typing") -> None:
        """Affiche un indicateur d'activité (`typing`, `record_voice`, `upload_photo`) dans le client Telegram."""
        try:
            self.call("sendChatAction", {"chat_id": chat_id, "action": action}, timeout=5.0)
        except Exception:
            pass

    def delete_message(self, chat_id: int, message_id: int) -> None:
        """Supprime un message côté Telegram (utilisé immédiatement sur `/login` pour effacer le code secret)."""
        try:
            self.call("deleteMessage", {"chat_id": chat_id, "message_id": message_id}, timeout=5.0)
        except Exception:
            pass

    def answer_callback(self, callback_id: str, text: str = "") -> None:
        """Acquitte un clic sur bouton inline pour faire disparaître le sablier côté client Telegram."""
        try:
            self.call("answerCallbackQuery", {"callback_query_id": callback_id, "text": text[:180]}, timeout=5.0)
        except Exception:
            pass

    def clear_buttons(self, chat_id: int, message_id: int) -> None:
        """Retire les boutons inline d'un brouillon de ticket après décision pour prévenir tout double-clic."""
        try:
            self.call("editMessageReplyMarkup", {"chat_id": chat_id, "message_id": message_id, "reply_markup": {"inline_keyboard": []}}, timeout=5.0)
        except Exception:
            pass


class SimanDocBot:
    """Contrôleur applicatif du bot Telegram gérant sessions RBAC, commandes, médias et HITL."""

    def __init__(self, token: str):
        """Initialise le client Telegram et la table des sessions isolées par `chat_id`."""
        self.tg = TelegramClient(token)
        self.sessions: dict[int, dict] = {}

    def _session(self, chat_id: int) -> dict:
        """Retourne (ou crée) l'état de session dédié à une conversation privée Telegram."""
        if chat_id not in self.sessions:
            self.sessions[chat_id] = {
                "token": None,
                "messages": [],
                "clarification": None,
                "pending_ticket": None,
                "last_citations": [],
                "last_timings": None,
                "last_spoken": "",
                **default_preferences(),
            }
        return self.sessions[chat_id]

    def _actor(self, session: dict):
        """Revalide le jeton RBAC en session ; purge le jeton en cas de révocation."""
        token = session.get("token")
        if not token:
            return None
        try:
            return authenticate(token)
        except PermissionError:
            session["token"] = None
            return None

    def _clear_pending(self, session: dict, actor=None) -> None:
        """Annule tout brouillon de ticket HITL et libère le thread correspondant dans le checkpointer LangGraph."""
        pending = session.get("pending_ticket")
        if pending:
            if actor:
                audit("ticket_approval", actor, "cancelled")
            app.checkpointer.delete_thread(pending["config"]["configurable"]["thread_id"])
        session["pending_ticket"] = None
        session["clarification"] = None

    def _voice_keyboard(self, session: dict) -> dict:
        """Construit le clavier inline de sélection du mode vocal TTS (`auto`, `on`, `off`)."""
        cur = session.get("voice_reply", "off")
        return {
            "inline_keyboard": [[
                {"text": ("● " if cur == "auto" else "○ ") + "Auto", "callback_data": "voice:auto"},
                {"text": ("● " if cur == "on" else "○ ") + "Toujours", "callback_data": "voice:on"},
                {"text": ("● " if cur == "off" else "○ ") + "Désactivé", "callback_data": "voice:off"},
            ]]
        }

    def _mode_keyboard(self, session: dict) -> dict:
        """Construit le clavier inline de configuration (modèle LLM, encodeurs Cloud/Local, TTS)."""
        rows = []
        for key, label in PROVIDER_LABELS.items():
            mark = "● " if session["provider"] == key else "○ "
            rows.append([{"text": f"{mark}{label}", "callback_data": f"llm:{key}"}])
        cloud_on = (
            session["bge_provider"] == "cloudflare"
            and session["clip_provider"] == "roboflow"
            and session["reranker_provider"] == "cloudflare"
        )
        rows.append([
            {"text": ("● " if cloud_on else "○ ") + "Encodeurs Cloud (rapide)", "callback_data": "enc:cloud"},
            {"text": ("● " if not cloud_on else "○ ") + "Encodeurs Local", "callback_data": "enc:local"},
        ])
        if voice.is_tts_configured():
            cur = session.get("voice_reply", "off")
            rows.append([
                {"text": ("● " if cur == "auto" else "○ ") + "Vocal : Auto", "callback_data": "voice:auto"},
                {"text": ("● " if cur == "on" else "○ ") + "Vocal : On", "callback_data": "voice:on"},
                {"text": ("● " if cur == "off" else "○ ") + "Vocal : Off", "callback_data": "voice:off"},
            ])
        return {"inline_keyboard": rows}

    def _mode_text(self, session: dict) -> str:
        """Formate le résumé textuel des moteurs actifs (LLM, BGE-M3, CLIP, Reranker, STT/TTS)."""
        voice_mode = VOICE_MODE_LABELS.get(session.get("voice_reply", "off"), "Désactivé")
        tts_line = voice_mode if voice.is_tts_configured() else "non configuré"
        return (
            f"⚙️ Configuration {BOT_NAME}\n"
            f"• Modèle : {PROVIDER_LABELS.get(session['provider'], session['provider'])}\n"
            f"• BGE-M3 : {session['bge_provider']}\n"
            f"• CLIP : {session['clip_provider']}\n"
            f"• Reranker : {session['reranker_provider']}\n"
            f"• Transcription (STT) : {'actif' if voice.is_configured() else 'non configuré'}\n"
            f"• Réponse audio (Azure TTS) : {tts_line}"
        )

    def _send_voice_reply(self, chat_id: int, spoken_text: str) -> bool:
        """Synthétise `spoken_text` via Azure TTS en OGG Opus et l'envoie comme note vocale Telegram."""
        if not voice.is_tts_configured() or not spoken_text:
            return False
        self.tg.send_action(chat_id, "record_voice")
        ogg_bytes = voice.synthesize_speech(spoken_text)
        if not ogg_bytes:
            return False
        self.tg.send_voice(chat_id, ogg_bytes)
        return True

    def handle_command(self, chat_id: int, message_id: int, text: str) -> None:
        """Traite les commandes slash (`/start`, `/login`, `/logout`, `/new`, `/mode`, `/voice`, `/manuals`)."""
        session = self._session(chat_id)
        parts = text.strip().split(None, 1)
        cmd = parts[0].split("@", 1)[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in {"/start", "/help"}:
            self.tg.send_text(
                chat_id,
                f"👋 Bienvenue sur {BOT_NAME} (MaintiDoc) !\n\n"
                "Assistant documentaire multimodal et agentique pour la maintenance industrielle.\n\n"
                "Commandes :\n"
                "• /login <votre_code> — Se connecter (votre message est supprimé automatiquement)\n"
                "• /manuals — Lister vos manuels autorisés\n"
                "• /mode — Choisir le modèle (Groq Qwen3.8-27B, Azure, Ollama) et Cloud/Local\n"
                "• /voice [on|off|auto] — Activer ou désactiver les réponses audio IA (Azure Speech)\n"
                "• /new — Nouvelle demande (efface le contexte)\n"
                "• /logout — Se déconnecter\n\n"
                "Vous pouvez envoyer :\n"
                "• Une question texte\n"
                "• Une photo (avec ou sans légende)\n"
                "• Un message vocal 🎙️\n"
                "• Une demande MCP (historique, tickets ouverts, ou création de ticket avec validation)",
            )
            return

        if cmd == "/login":
            # Mesure d'hygiène cryptographique : efface aussitôt le message contenant le jeton en clair.
            self.tg.delete_message(chat_id, message_id)
            if not arg:
                self.tg.send_text(chat_id, "Usage : /login <votre_code_MaintiDoc>")
                return
            try:
                actor = authenticate(arg)
            except PermissionError:
                self.tg.send_text(chat_id, "🔒 Code MaintiDoc invalide.")
                return
            audit("login", actor)
            self._clear_pending(session, actor)
            session["token"] = arg
            session["messages"].clear()
            docs = allowed_documents(actor)
            eqs = allowed_equipments(actor)
            self.tg.send_text(
                chat_id,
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
            self.tg.send_text(chat_id, "👋 Session fermée.")
            return

        actor = self._actor(session)
        if not actor:
            self.tg.send_text(chat_id, "🔒 Connectez-vous d'abord avec : /login <votre_code_MaintiDoc>")
            return

        if cmd == "/new":
            self._clear_pending(session, actor)
            session["messages"].clear()
            self.tg.send_text(chat_id, "🧹 Contexte réinitialisé. Posez votre nouvelle question.")
            return

        if cmd == "/mode":
            self.tg.send_text(chat_id, self._mode_text(session), reply_markup=self._mode_keyboard(session))
            return

        if cmd == "/voice":
            if not voice.is_tts_configured():
                self.tg.send_text(chat_id, "⚠️ La synthèse vocale nécessite AZURE_SPEECH_KEY et AZURE_SPEECH_REGION dans .env.")
                return
            choice = arg.lower()
            if choice in {"on", "oui", "always", "toujours"}:
                session["voice_reply"] = "on"
            elif choice in {"off", "non", "stop", "texte"}:
                session["voice_reply"] = "off"
            elif choice in {"auto"}:
                session["voice_reply"] = "auto"
            elif choice:
                self.tg.send_text(chat_id, "Usage : /voice on | /voice auto | /voice off")
                return
            cur = VOICE_MODE_LABELS[session["voice_reply"]]
            self.tg.send_text(
                chat_id,
                f"🔊 Réponses audio IA (Azure Speech) : {cur}\n\n"
                "• Auto — répond en audio quand vous envoyez un vocal\n"
                "• Toujours — répond en audio + texte à chaque question\n"
                "• Désactivé — texte uniquement (bouton Écouter disponible)",
                reply_markup=self._voice_keyboard(session),
            )
            return

        if cmd == "/manuals":
            docs = allowed_documents(actor)
            eqs = allowed_equipments(actor)
            self.tg.send_text(
                chat_id,
                f"📚 Manuels accessibles ({actor.name}) :\n"
                + ("\n".join(f"• {d}" for d in docs) if docs else "Aucun manuel.")
                + (f"\n\n🔧 Équipements MCP :\n" + "\n".join(f"• {e}" for e in eqs) if eqs else ""),
            )
            return

        self.tg.send_text(chat_id, "Commande inconnue. Tapez /help pour la liste des commandes.")

    def handle_request(
        self,
        chat_id: int,
        text: str | None,
        photo_bytes: bytes | None,
        *,
        from_voice: bool = False,
    ) -> None:
        """Soumet une question (texte, photo ou transcription vocale) au graphe multi-agents LangGraph.

        Gère successivement :
        1. Contrôle d'authentification et blocage si un brouillon HITL non expiré attend décision.
        2. Cas photo sans légende : mémorise la photo et invite le technicien à préciser sa question.
        3. Appel `start_request` avec fusion de clarification et mémoire conversationnelle.
        4. En cas d'interruption HITL (`__interrupt__`) : affiche le brouillon + boutons Approuver/Refuser.
        5. Sinon : envoie la réponse formatée, les boutons d'aperçu PNG (`src:idx`), le bouton
           `🔊 Écouter` ou l'envoi automatique de la note vocale Azure TTS (`should_speak`).
        """
        session = self._session(chat_id)
        actor = self._actor(session)
        if not actor:
            self.tg.send_text(chat_id, "🔒 Connectez-vous d'abord avec : /login <votre_code_MaintiDoc>")
            return

        pending = session.get("pending_ticket")
        if pending:
            if pending["config"]["configurable"]["approval_deadline"] <= monotonic():
                self._clear_pending(session, actor)
            else:
                self.tg.send_text(chat_id, "⏳ Un brouillon de ticket attend votre décision (Approuver ou Refuser), ou tapez /new pour annuler.")
                return

        if photo_bytes and not text:
            session["clarification"] = {"question": "Analyse cette photo.", "photo": photo_bytes}
            self.tg.send_text(chat_id, "📷 Photo reçue ! Quelle est votre question sur cette photo ?")
            return

        message = (text or "").strip()
        if not message:
            return
        if len(message) > QUESTION_LIMIT:
            self.tg.send_text(chat_id, f"⚠️ Question trop longue (maximum {QUESTION_LIMIT} caractères).")
            return

        question, photo = merge_clarification(session["clarification"], message, photo_bytes)
        self.tg.send_action(chat_id, "typing")
        try:
            output, config = start_request(
                app,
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
            self.tg.send_text(chat_id, f"⚠️ {error}")
            return

        interruptions = output.get("__interrupt__", ())
        if interruptions:
            draft = interruptions[0].value["draft"]
            session["clarification"] = None
            session["pending_ticket"] = {"config": config, "draft": draft}
            markup = {
                "inline_keyboard": [[
                    {"text": "✅ Approuver et créer", "callback_data": "ticket:approve"},
                    {"text": "❌ Refuser", "callback_data": "ticket:refuse"},
                ]]
            }
            self.tg.send_text(
                chat_id,
                "📝 Vérifier le brouillon de ticket\n"
                "Aucun ticket n'a encore été créé. Confirmez-vous ?\n\n"
                f"• Équipement : {draft['equipment_id']}\n"
                f"• Titre : {draft['title']}\n"
                f"• Description : {draft['description']}",
                reply_markup=markup,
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
            buttons.append([
                {"text": f"📄 p.{c['page']} · {c['document_id'][:14]}", "callback_data": f"src:{idx}"}
                for idx, c in enumerate(citations[:3])
            ])
        action_row = []
        if voice.is_tts_configured() and spoken_text and not should_speak:
            action_row.append({"text": "🔊 Écouter", "callback_data": "listen"})
        if session["last_timings"] and session["last_timings"].get("components"):
            action_row.append({"text": "⏱ Détails temps", "callback_data": "timings"})
        if action_row:
            buttons.append(action_row)
        markup = {"inline_keyboard": buttons} if buttons else None
        self.tg.send_text(chat_id, reply_text, reply_markup=markup)
        if should_speak:
            self._send_voice_reply(chat_id, spoken_text)

    def handle_callback(self, callback: dict) -> None:
        """Gère les interactions sur les claviers inline (choix LLM/encodeurs/voix, écoute TTS, sources PNG, HITL)."""
        callback_id = callback["id"]
        data = callback.get("data", "")
        msg = callback.get("message") or {}
        chat = msg.get("chat") or {}
        chat_id = chat.get("id")
        message_id = msg.get("message_id")
        if chat.get("type") != "private" or chat_id is None:
            self.tg.answer_callback(callback_id, "Utilisez une conversation privée.")
            return

        session = self._session(chat_id)
        actor = self._actor(session)
        if not actor:
            self.tg.answer_callback(callback_id, "Session expirée. Reconnectez-vous avec /login.")
            return

        if data.startswith("llm:"):
            choice = data.split(":", 1)[1]
            if choice in PROVIDER_LABELS:
                session["provider"] = choice
                self.tg.answer_callback(callback_id, f"Modèle : {PROVIDER_LABELS[choice]}")
                self.tg.send_text(chat_id, self._mode_text(session), reply_markup=self._mode_keyboard(session))
            return

        if data.startswith("enc:"):
            mode = data.split(":", 1)[1]
            if mode == "cloud":
                session["bge_provider"] = "cloudflare" if cloudflare_bge.is_configured() else "local"
                session["clip_provider"] = "roboflow" if roboflow_clip.is_configured() else "local"
                session["reranker_provider"] = "cloudflare" if cloudflare_bge.is_configured() else "local"
            else:
                session["bge_provider"] = "local"
                session["clip_provider"] = "local"
                session["reranker_provider"] = "local"
            self.tg.answer_callback(callback_id, f"Encodeurs : {mode}")
            self.tg.send_text(chat_id, self._mode_text(session), reply_markup=self._mode_keyboard(session))
            return

        if data.startswith("voice:"):
            mode = data.split(":", 1)[1]
            if mode in VOICE_MODE_LABELS:
                session["voice_reply"] = mode
                self.tg.answer_callback(callback_id, f"Audio : {VOICE_MODE_LABELS[mode]}")
                self.tg.send_text(
                    chat_id,
                    f"🔊 Réponses audio IA : {VOICE_MODE_LABELS[mode]}",
                    reply_markup=self._voice_keyboard(session),
                )
            return

        if data == "listen":
            spoken = session.get("last_spoken") or ""
            if not spoken or not voice.is_tts_configured():
                self.tg.answer_callback(callback_id, "Aucun texte à lire.")
                return
            self.tg.answer_callback(callback_id, "Génération de l'audio…")
            if not self._send_voice_reply(chat_id, spoken):
                self.tg.send_text(chat_id, "⚠️ Impossible de générer la réponse audio.")
            return

        if data == "timings":
            self.tg.answer_callback(callback_id)
            self.tg.send_text(chat_id, format_timings(session.get("last_timings")))
            return

        if data.startswith("src:"):
            try:
                idx = int(data.split(":", 1)[1])
                citation = session["last_citations"][idx]
            except (ValueError, IndexError):
                self.tg.answer_callback(callback_id, "Source expirée.")
                return
            self.tg.answer_callback(callback_id, "Envoi de la source…")
            self.tg.send_action(chat_id, "upload_photo")
            png, caption = render_citation_png(actor, citation)
            if png:
                self.tg.send_photo(chat_id, png, caption=caption)
            else:
                self.tg.send_text(chat_id, "⚠️ Source indisponible ou accès refusé.")
            return

        if data in {"ticket:approve", "ticket:refuse"}:
            pending = session.get("pending_ticket")
            if not pending:
                self.tg.answer_callback(callback_id, "Aucun brouillon en attente.")
                if message_id:
                    self.tg.clear_buttons(chat_id, message_id)
                return
            approved = data == "ticket:approve"
            self.tg.answer_callback(callback_id, "Traitement en cours…")
            if message_id:
                self.tg.clear_buttons(chat_id, message_id)
            try:
                reply = resume_ticket(app, pending["config"], pending["draft"], approved, token=session["token"])
            except (PermissionError, ValueError) as error:
                self.tg.send_text(chat_id, f"⚠️ {error}")
            else:
                text, _ = format_response(reply, actor)
                self.tg.send_text(chat_id, text)
            finally:
                app.checkpointer.delete_thread(pending["config"]["configurable"]["thread_id"])
                session["pending_ticket"] = None
            return

        self.tg.answer_callback(callback_id)

    def handle_message(self, message: dict) -> None:
        """Dispatche un message entrant Telegram : commandes `/...`, photos, messages vocaux (STT) ou texte."""
        chat = message.get("chat") or {}
        chat_id = chat.get("id")
        message_id = message.get("message_id")
        if chat_id is None:
            return
        # Sécurité RBAC : bloque tout salon de groupe pour éviter la fuite de données ou de codes `/login`.
        if chat.get("type") != "private":
            self.tg.send_text(chat_id, f"🔒 Pour protéger vos accès, utilisez {BOT_NAME} uniquement en discussion privée.")
            return

        text = (message.get("text") or "").strip()
        if text.startswith("/"):
            self.handle_command(chat_id, message_id, text)
            return

        photo_bytes = None
        if photos := message.get("photo"):
            # Telegram fournit plusieurs résolutions : sélectionne la plus haute respectant PHOTO_BYTES (5 Mio).
            chosen = next((p for p in reversed(photos) if (p.get("file_size") or 0) <= PHOTO_BYTES), photos[-1])
            photo_bytes = self.tg.download_file(chosen["file_id"], PHOTO_BYTES)
            if photo_bytes is None:
                self.tg.send_text(chat_id, "⚠️ Photo trop volumineuse (5 Mio max) ou impossible à télécharger.")
                return
            caption = (message.get("caption") or "").strip()
            self.handle_request(chat_id, caption, photo_bytes)
            return

        if voice_msg := (message.get("voice") or message.get("audio")):
            # Pipeline vocal entrant : téléchargement borné -> transcription Groq Whisper / Azure STT -> requête RAG/MCP.
            session = self._session(chat_id)
            if not self._actor(session):
                self.tg.send_text(chat_id, "🔒 Connectez-vous d'abord avec : /login <votre_code_MaintiDoc>")
                return
            if not voice.is_configured():
                self.tg.send_text(chat_id, "⚠️ La transcription vocale nécessite GROQ_API_KEY dans .env.")
                return
            self.tg.send_action(chat_id, "typing")
            audio_bytes = self.tg.download_file(voice_msg["file_id"], voice.MAX_AUDIO_BYTES)
            if not audio_bytes:
                self.tg.send_text(chat_id, "⚠️ Audio trop volumineux (10 Mio max) ou impossible à télécharger.")
                return
            mime = voice_msg.get("mime_type") or "audio/ogg"
            ext = "mp3" if "mpeg" in mime else "m4a" if "mp4" in mime else "ogg"
            transcript = voice.transcribe_audio(audio_bytes, filename=f"voice.{ext}", mime_type=mime)
            if not transcript:
                self.tg.send_text(chat_id, "⚠️ Impossible de transcrire le message vocal. Réessayez.")
                return
            self.tg.send_text(chat_id, f"🎙️ Transcription : « {transcript} »")
            self.handle_request(chat_id, transcript, None, from_voice=True)
            return

        if text:
            self.handle_request(chat_id, text, None)

    def run_forever(self) -> None:
        """Démarre la boucle de long-polling Telegram (`getUpdates`, timeout 30 s) avec reprise sur erreur."""
        me = self.tg.call("getMe")
        LOGGER.info("SIMANDOC Telegram bot ready: @%s (%s)", me.get("username"), me.get("first_name"))
        try:
            self.tg.call("setMyCommands", {"commands": [
                {"command": "start", "description": "Accueil et aide"},
                {"command": "login", "description": "Se connecter avec votre code MaintiDoc"},
                {"command": "manuals", "description": "Manuels accessibles à votre compte"},
                {"command": "mode", "description": "Choisir le modèle LLM et Cloud/Local"},
                {"command": "voice", "description": "Activer/désactiver les réponses audio IA"},
                {"command": "new", "description": "Nouvelle demande (effacer le contexte)"},
                {"command": "logout", "description": "Se déconnecter"},
            ]})
        except Exception:
            pass

        # `offset` acquitte auprès de Telegram tous les `update_id` déjà traités (évite les doublons).
        offset = None
        while True:
            try:
                payload = {"timeout": 30, "allowed_updates": ["message", "callback_query"]}
                if offset is not None:
                    payload["offset"] = offset
                updates = self.tg.call("getUpdates", payload, timeout=40.0)
                for update in updates or ():
                    offset = update["update_id"] + 1
                    try:
                        if "message" in update:
                            self.handle_message(update["message"])
                        elif "callback_query" in update:
                            self.handle_callback(update["callback_query"])
                    except Exception:
                        LOGGER.exception("Failed handling Telegram update")
            except KeyboardInterrupt:
                break
            except Exception:
                LOGGER.warning("Telegram polling error, retrying in 3s...")
                time.sleep(3)


def main() -> None:
    """Point d'entrée CLI : lit `TELEGRAM_BOT_TOKEN` et lance la boucle `SimanDocBot.run_forever`."""
    token = read_settings(("TELEGRAM_BOT_TOKEN",))["TELEGRAM_BOT_TOKEN"]
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN est requis dans .env pour lancer SimanDocBot.")
    SimanDocBot(token).run_forever()


if __name__ == "__main__":
    main()
