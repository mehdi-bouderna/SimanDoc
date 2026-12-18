"""
===============================================================================
SIMANDOC / MaintiDoc — Serveur Web API ASGI & SPA React (assistant-ui)
===============================================================================
Statut du fichier : Interface active (backend principal de l'application web
                    SIMANDOC, servi par Uvicorn en ASGI pur).

Rôle dans l'architecture globale (Étape 5 — Déploiement, Streaming & Sécurité) :
    Ce serveur unifié constitue la passerelle unique entre le frontend SPA
    React/Vite (`web/dist`) et l'ensemble des services backend de MaintiDoc :
    - Authentification RBAC et gestion de sessions Bearer (`SessionStore`).
    - Orchestration multi-agents LangGraph avec streaming temps réel SSE
      (`/api/chat/stream`) des étapes d'exécution (`emit_progress` / `progress_sink`).
    - Validation humaine (HITL) des tickets MCP (`/api/ticket/decision`).
    - Persistance chiffrée au repos des conversations (`maintidoc.chat_store`
      sur SQLite + chiffrement Fernet/DPAPI avec isolation stricte par utilisateur).
    - Rendu sécurisé en pixels PNG des pages PDF et figures citées (`/api/citation-image`)
      via PyMuPDF + Pillow (contrôle ACL systématique, anti-fuite de PDF brut).
    - Transcription vocale STT (`/api/voice`) et relais WebSocket bidirectionnel
      Gemini 4 Live (`/api/live` délégué à `live_call.py`).

Choix d'architecture (ASGI pur sur Uvicorn, sans dépendance FastAPI) :
    Écrire une application ASGI 3.0 native (`asgi_app(scope, receive, send)`)
    permet de gérer dans un seul fichier léger et sans couche magique :
    HTTP REST, Server-Sent Events (SSE), WebSockets (`/api/live`), fichiers
    statiques SPA (y compris les modèles 3D `.glb` de l'avatar) et protection
    anti-path-traversal.

Appelants / Clients :
    - Frontend React (`web/src/...`) compilé dans `web/dist`.
    - Lancé par Uvicorn (`uv run python scripts/web_api.py`, port 8000 par défaut)
      ou via le service `web-api` de Docker Compose.

Dépendances principales :
    - `uvicorn` : serveur ASGI haute performance (importé au lancement `__main__`).
    - `asyncio` : gestion asynchrone + déportation dans des threads (`asyncio.to_thread`)
      pour ne pas bloquer la boucle événementielle ASGI et éviter tout conflit avec
      `asyncio.run()` utilisé en interne par le client MCP stdio.
    - `PIL` (Pillow) & `pymupdf` (import paresseux) : rendu PNG des sources citées.
    - `agent_graph`, `mcp_workflow`, `live_call`, `check_mcp_history`, `maintidoc.*`.
===============================================================================
"""
# Boucle événementielle asynchrone : exécution concurrente HTTP/SSE/WS et déportation vers threads (`to_thread`).
import asyncio
# Décodage Base64 des photos technicien (`image_base64`) et notes vocales (`audio_base64`) envoyées par le SPA.
import base64
# Tampon mémoire pour convertir les figures Pillow en octets PNG sans fichier temporaire.
from io import BytesIO
# Sérialisation/désérialisation JSON des requêtes REST et des événements SSE (`data: {...}\n\n`).
import json
# Journalisation applicative (réduction du bruit des clients HTTP sous-jacents).
import logging
# Déduction des types MIME pour servir correctement les assets statiques du build Vite (JS, CSS, SVG, etc.).
import mimetypes
# Lecture des variables d'environnement (`SIMANDOC_WEB_PORT`).
import os
# Manipulation sécurisée des chemins (résolution `WEB_DIST` et contrôle anti-traversée de répertoire).
from pathlib import Path
# Génération cryptographiquement sûre d'identifiants de session (256 bits) et de jetons de citation éphémères.
import secrets
# Ajout du dossier `scripts/` au `sys.path` pour importer les modules frères (`agent_graph`, `live_call`, etc.).
import sys
# Verrou thread-safe protégeant l'accès concurrent au magasin de sessions en mémoire (`SessionStore`).
from threading import Lock
# Horloge monotone pour calculer l'expiration des sessions (12 h) et des brouillons HITL (5 min).
from time import monotonic
# Parsing des paramètres de requête URL (`?sid=...`, `?cid=...`) et encodage sûr des URLs de citations.
from urllib.parse import parse_qs, urlencode

# Pillow : ouverture et ré-encodage PNG des figures documentaires citées.
from PIL import Image

# Résolution des répertoires du projet et du bundle SPA statique (`web/dist`).
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
WEB_DIST = PROJECT_ROOT / "web" / "dist"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Graphe multi-agents LangGraph compilé (avec checkpointer mémoire pour les interruptions HITL).
from agent_graph import app as graph_app
# Clients MCP asynchrones utilisés par l'onglet Tickets/Historique de l'interface web.
from check_mcp_history import fetch_history, fetch_open_tickets
# Pont WebSocket temps réel Gemini 4 Live monté sur `/api/live`.
import live_call
# Modules métier MaintiDoc : backends LLM/embeddings, historique chiffré SQLite (`chat_store`) et module vocal.
from maintidoc import (
    FINETUNED_OLLAMA_MODEL, OLLAMA_MODEL, azure_backend, chat_store, cloudflare_bge, groq_backend, roboflow_clip, voice,
)
# Validation ACL et résolution physique des fichiers PDF/figures référencés par les citations.
from maintidoc.citations import citation_allowed, citation_image, citation_pdf
# Mémoire conversationnelle multi-tours et fusion des clarifications utilisateur.
from maintidoc.conversation import (
    merge_clarification, recent_dialogue, recent_session_context, social_intent,
)
# Primitives de sécurité RBAC, ContextVar `credential` (jeton MCP) et `progress_sink` (streaming d'étapes SSE).
from maintidoc.security import (
    PHOTO_BYTES, QUESTION_LIMIT, ROLES, allowed_documents, audit, authenticate, credential, progress_sink,
)
# Façades d'exécution du workflow LangGraph + MCP (démarrage de requête et validation/refus HITL).
from mcp_workflow import allowed_equipments, resume_ticket, start_request

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
LOGGER = logging.getLogger("maintidoc.web_api")

# Durée de vie d'inactivité maximale d'une session web avant purge automatique (12 heures).
SESSION_TTL = 12 * 3600


class SessionStore:
    """Magasin de sessions utilisateurs en mémoire, protégé contre les accès concurrents.

    Chaque session associe un identifiant aléatoire Bearer (`sid`) au jeton RBAC
    de l'opérateur, à l'ID de conversation SQLite active, à la mémoire récente
    multi-tours, à l'éventuel brouillon de ticket HITL en attente et au cache
    borné des citations autorisées pour le rendu PNG (`/api/citation-image`).
    """

    def __init__(self):
        """Initialise le dictionnaire de sessions et son verrou `threading.Lock`."""
        self.sessions: dict[str, dict] = {}
        self.lock = Lock()

    def create(self, token: str, actor) -> str:
        """Crée une nouvelle session authentifiée et retourne son identifiant Bearer.

        Paramètres
        ----------
        token : str
            Code personnel MaintiDoc validé par `authenticate`.
        actor : Actor
            Acteur RBAC authentifié.

        Retourne
        --------
        str
            Identifiant aléatoire URL-safe (32 octets d'entropie).
        """
        sid = secrets.token_urlsafe(32)
        with self.lock:
            self._prune_locked()
            self.sessions[sid] = {
                "token": token,
                "conversation_id": None,
                "pending_draft_msg_id": None,
                "messages": [],
                "clarification": None,
                "pending_ticket": None,
                "citations": {},
                "updated_at": monotonic(),
            }
        return sid

    def get(self, sid: str) -> dict | None:
        """Récupère une session active et rafraîchit son horodatage d'activité (sliding TTL).

        Paramètres
        ----------
        sid : str
            Identifiant de session issu de l'en-tête Bearer, `X-Session-Id` ou `?sid=`.

        Retourne
        --------
        dict | None
            Dictionnaire de session ou `None` si inexistant ou expiré.
        """
        if not sid:
            return None
        with self.lock:
            self._prune_locked()
            session = self.sessions.get(sid)
            if session:
                session["updated_at"] = monotonic()
            return session

    def delete(self, sid: str) -> dict | None:
        """Supprime explicitement une session (lors de `/api/logout`)."""
        with self.lock:
            return self.sessions.pop(sid, None)

    def _prune_locked(self) -> None:
        """Évince les sessions inactives depuis plus de `SESSION_TTL` secondes (appelé sous verrou)."""
        now = monotonic()
        expired = [k for k, v in self.sessions.items() if now - v["updated_at"] > SESSION_TTL]
        for key in expired:
            self.sessions.pop(key, None)


# Instance singleton partagée par toutes les requêtes HTTP et WebSocket de ce processus ASGI.
STORE = SessionStore()


def _actor(session: dict):
    """Ré-authentifie le jeton stocké dans la session à chaque requête API.

    Justification sécurité : garantit qu'un compte révoqué ou modifié dans `users.json`
    perd immédiatement ses droits sans attendre l'expiration du TTL de session.
    """
    token = session.get("token")
    if not token:
        return None
    try:
        return authenticate(token)
    except PermissionError:
        session["token"] = None
        return None


def _clear_pending(session: dict, actor=None) -> None:
    """Annule tout brouillon HITL et toute clarification en attente pour la session.

    Supprime le thread LangGraph du checkpointer afin qu'aucune reprise tardive
    ou rejeu d'approbation ne reste possible après déconnexion ou changement de chat.
    """
    pending = session.get("pending_ticket")
    if pending:
        if actor:
            audit("ticket_approval", actor, "cancelled")
        graph_app.checkpointer.delete_thread(pending["config"]["configurable"]["thread_id"])
    session["pending_ticket"] = None
    session["pending_draft_msg_id"] = None
    session["clarification"] = None


def _ensure_conversation(session: dict, actor, first_message: str) -> tuple[str, dict | None]:
    """Retourne l'ID de conversation SQLite chiffrée active, ou en crée une si nécessaire.

    Retourne
    --------
    tuple[str, dict | None]
        `(conversation_id, métadonnées_créées_ou_None)` afin que le frontend mette à jour
        sa barre latérale d'historique dès le premier tour.
    """
    conv_id = session.get("conversation_id")
    if conv_id:
        return conv_id, None
    created = chat_store.create_conversation(actor.name, first_message)
    session["conversation_id"] = created["id"]
    return created["id"], created


def _rehydrate_history_messages(session: dict, actor, stored: list[dict]) -> list[dict]:
    """Réhydrate une conversation chargée depuis SQLite chiffré pour l'UI et la mémoire multi-tours.

    Étapes :
    1. Re-génère des identifiants éphémères (`cid`) pour chaque citation autorisée afin que
       les aperçus PNG fonctionnent sur les anciennes conversations rechargées.
    2. Reconstruit la fenêtre de mémoire courte (`session["messages"][-16:]`) transmise aux
       tours suivants du graphe multi-agents.

    Paramètres
    ----------
    session : dict
        Session active de l'utilisateur.
    actor : Actor
        Acteur RBAC authentifié (utilisé pour revérifier les ACL de citations).
    stored : list[dict]
        Messages déchiffrés renvoyés par `chat_store.get_conversation_messages`.

    Retourne
    --------
    list[dict]
        Messages formatés pour le frontend React.
    """
    ui_items = []
    mem_messages = []
    for row in stored:
        payload = row.get("payload") or {}
        if row["role"] == "user":
            ui_items.append({
                "id": row["id"],
                "role": "user",
                "text": row["text"],
                "created_at": row["created_at"],
            })
            mem_messages.append(("user", row["text"]))
        else:
            item = {
                "id": row["id"],
                "role": "assistant",
                "text": row["text"],
                "created_at": row["created_at"],
            }
            if "result" in payload and isinstance(payload["result"], dict):
                res = dict(payload["result"])
                raw_cits = res.get("citations") or []
                res["citations"] = _serialize_citations(session, actor, raw_cits)
                item["result"] = res
                mem_messages.append(("assistant", res))
            if "ticketDraft" in payload:
                item["ticketDraft"] = payload["ticketDraft"]
            if "ticketResolved" in payload:
                item["ticketResolved"] = payload["ticketResolved"]
            ui_items.append(item)
    session["messages"] = mem_messages[-16:]
    return ui_items


async def _fetch_actor_tickets(actor, token: str) -> dict:
    """Agrège les tickets ouverts et l'historique MCP pour tous les équipements autorisés de l'acteur.

    Le jeton RBAC est propagé via le `ContextVar` `credential` et réinitialisé dans un
    bloc `finally` pour isoler les requêtes concurrentes au sein de la boucle ASGI.

    Retourne
    --------
    dict
        `{"can_read": bool, "tickets": list, "history": list}`.
    """
    if not ROLES[actor.role][1]:
        return {"can_read": False, "tickets": [], "history": []}
    equipments = allowed_equipments(actor)
    all_tickets = []
    all_history = []
    handle = credential.set(token)
    try:
        for eq_id in equipments:
            try:
                t_rows = await fetch_open_tickets(eq_id)
                for row in t_rows:
                    all_tickets.append({"equipment_id": eq_id, **row})
            except Exception:
                pass
            try:
                h_rows = await fetch_history(eq_id)
                for row in h_rows:
                    all_history.append({"equipment_id": eq_id, **row})
            except Exception:
                pass
    finally:
        credential.reset(handle)
    return {"can_read": True, "tickets": all_tickets, "history": all_history}


def _actor_payload(actor) -> dict:
    """Sérialise le profil et le périmètre RBAC de l'opérateur (sans jamais exposer son jeton)."""
    _, _, can_create = ROLES.get(actor.role, (set(), False, False))
    return {
        "name": actor.name,
        "role": actor.role,
        "documents": list(allowed_documents(actor)),
        "equipments": list(allowed_equipments(actor)),
        "can_create_tickets": bool(can_create),
    }


def _config_payload() -> dict:
    """Expose au frontend la disponibilité des moteurs (LLM, BGE, CLIP, STT, Gemini Live) sans aucune clé secrète."""
    cf = cloudflare_bge.is_configured()
    rf = roboflow_clip.is_configured()
    groq_ok = bool(groq_backend.settings().get("GROQ_API_KEY"))
    azure_cfg = azure_backend.settings()
    azure_ok = bool(
        azure_cfg.get("AZURE_OPENAI_API_KEY")
        and azure_backend.responses_target(azure_cfg.get("AZURE_OPENAI_ENDPOINT", ""))
    )
    return {
        "defaults": {
            "provider": "groq_qwen" if groq_ok else ("azure" if azure_ok else "ollama"),
            "bge_provider": "cloudflare" if cf else "local",
            "clip_provider": "roboflow" if rf else "local",
            "reranker_provider": "cloudflare" if cf else "local",
        },
        "providers": [
            {"id": "groq_qwen", "label": "Groq · Qwen3.8-27B (Texte & Vision)", "available": groq_ok, "cloud": True},
            {"id": "azure", "label": "Azure · GPT-4.1-mini (Texte & Vision)", "available": azure_ok, "cloud": True},
            {"id": "groq", "label": "Groq · GPT-OSS 20B (Texte rapide)", "available": groq_ok, "cloud": True},
            {"id": "ollama", "label": f"Local · {OLLAMA_MODEL} (Texte & Vision)", "available": True, "cloud": False},
            {"id": "ollama_finetuned", "label": f"Local · {FINETUNED_OLLAMA_MODEL} (Fine-tuné)", "available": True, "cloud": False},
        ],
        "retrieval": {
            "cloudflare": cf,
            "roboflow": rf,
        },
        "voice_enabled": voice.is_configured(),
        "live_video_enabled": live_call.is_configured(),
    }


def _serialize_citations(session: dict, actor, citations: list[dict]) -> list[dict]:
    """Filtre les citations par ACL et génère des jetons opaques (`cid`) pour leur aperçu PNG.

    Sécurité anti-IDOR / anti-fuite :
    - Le frontend ne reçoit jamais de chemin de fichier local, seulement un identifiant
      aléatoire `cid` lié à la session courante (`/api/citation-image?cid=...`).
    - Le cache de citations par session est borné à 80 entrées (éviction FIFO).
    """
    safe = []
    for cit in citations:
        if not citation_allowed(actor, cit):
            continue
        cid = secrets.token_urlsafe(8)
        session["citations"][cid] = dict(cit)
        # Borne la taille du cache de citations par session (politique FIFO) pour éviter toute fuite mémoire.
        if len(session["citations"]) > 80:
            oldest = next(iter(session["citations"]))
            session["citations"].pop(oldest, None)
        safe.append({
            "id": cid,
            "document_id": cit.get("document_id"),
            "page": cit.get("page"),
            "element_id": cit.get("element_id"),
            "source_type": cit.get("source_type"),
            "excerpt": (cit.get("excerpt") or "")[:360],
            "image_url": f"/api/citation-image?{urlencode({'cid': cid})}",
        })
    return safe


def _render_citation_png(actor, citation: dict) -> bytes | None:
    """Rastérise une figure ou une page PDF citée en octets PNG après contrôle d'accès strict.

    Appelée dans un thread (`asyncio.to_thread`) depuis `/api/citation-image` car le
    rendu PyMuPDF est CPU-bound. Renvoie `None` si l'acteur n'a pas les droits ou si
    l'empreinte SHA-256 du fichier source ne correspond plus au manifeste.
    """
    import pymupdf

    if not citation_allowed(actor, citation):
        return None
    image = citation_image(actor, citation)
    if image:
        with Image.open(image) as fig:
            buf = BytesIO()
            fig.save(buf, format="PNG")
            return buf.getvalue()
    pdf = citation_pdf(actor, citation)
    if pdf:
        with pymupdf.open(pdf) as doc:
            page = doc[citation["page"] - 1]
            # Facteur d'échelle 1.4x pour une bonne lisibilité des schémas/tableaux techniques.
            pix = page.get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4))
            return pix.tobytes("png")
    return None


def _sanitize_result(session: dict, actor, response: dict) -> dict:
    """Nettoie et normalise la réponse du graphe avant envoi JSON au client web (liste blanche de champs)."""
    citations = _serialize_citations(session, actor, response.get("citations") or [])
    out = {
        "status": response.get("status", "answered"),
        "answer": response.get("answer", ""),
        "citations": citations,
        "agent_trace": response.get("agent_trace") or [],
        "timings": response.get("timings"),
        "generation": response.get("generation"),
        "support": response.get("support"),
        "uncertainties": response.get("uncertainties") or [],
    }
    if "history" in response:
        out["history"] = response["history"]
    if "tickets" in response:
        out["tickets"] = response["tickets"]
    if "register" in response and isinstance(response["register"], dict):
        out["register"] = {
            "status": response["register"].get("status"),
            "answer": response["register"].get("answer"),
            "history": response["register"].get("history"),
            "tickets": response["register"].get("tickets"),
        }
    return out


async def _send(
    send,
    status: int,
    body: bytes,
    content_type: str = "application/json; charset=utf-8",
    cache_control: str | None = None,
) -> None:
    """Envoie une réponse HTTP complète via le protocole ASGI (`http.response.start` + `body`).

    Ajoute systématiquement `X-Content-Type-Options: nosniff` et désactive le cache
    navigateur (`no-store`) pour toutes les réponses JSON sensibles.
    """
    cc = cache_control or ("no-store" if content_type.startswith("application/json") else "public, max-age=300")
    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [
            (b"content-type", content_type.encode("ascii")),
            (b"cache-control", cc.encode("ascii")),
            (b"x-content-type-options", b"nosniff"),
        ],
    })
    await send({"type": "http.response.body", "body": body})


async def _send_json(send, status: int, payload: dict) -> None:
    """Sérialise un dictionnaire Python en UTF-8 JSON et l'envoie avec le code HTTP donné."""
    await _send(send, status, json.dumps(payload, ensure_ascii=False).encode("utf-8"))


async def _read_body(receive, limit: int = 16 * 1024 * 1024) -> bytes:
    """Lit le corps HTTP ASGI par morceaux en imposant une limite stricte d'octets (anti-DoS)."""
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


def _session_id(headers: dict[bytes, str], params: dict[str, list[str]] | None = None) -> str:
    """Extrait l'identifiant de session Bearer depuis `Authorization`, `X-Session-Id` ou `?sid=`.

    Remarque : le paramètre de requête `?sid=` est nécessaire pour les connexions
    WebSocket (`/api/live`) et les balises `<img>` (`/api/citation-image`) où le
    navigateur ne permet pas d'ajouter un en-tête `Authorization` personnalisé.
    """
    auth = headers.get(b"authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    if token := headers.get(b"x-session-id", "").strip():
        return token
    if params and (vals := params.get("sid")):
        return vals[0].strip()
    return ""


async def _serve_static(send, path: str) -> None:
    """Sert les fichiers statiques du SPA React (`web/dist`) avec protection anti-path-traversal.

    Toute route inconnue retombe sur `index.html` (routage côté client React). Les modèles
    3D d'avatar `.glb` reçoivent le type MIME `model/gltf-binary` et un cache de 24 heures.
    """
    if not WEB_DIST.exists():
        await _send(
            send,
            503,
            b"SIMANDOC web frontend not built yet. Run npm run build inside web/.",
            "text/plain; charset=utf-8",
        )
        return
    rel = path.lstrip("/") or "index.html"
    candidate = (WEB_DIST / rel).resolve()
    # Vérification stricte de confinement dans WEB_DIST (bloque `../etc/passwd` ou équivalent).
    try:
        candidate.relative_to(WEB_DIST.resolve())
    except ValueError:
        await _send_json(send, 403, {"error": "forbidden"})
        return
    if not candidate.is_file():
        candidate = WEB_DIST / "index.html"
    if not candidate.is_file():
        await _send_json(send, 404, {"error": "not_found"})
        return
    ctype, _ = mimetypes.guess_type(str(candidate))
    cache_cc = None
    if candidate.suffix.lower() == ".glb":
        ctype = "model/gltf-binary"
        cache_cc = "public, max-age=86400"
    await _send(send, 200, candidate.read_bytes(), ctype or "application/octet-stream", cache_control=cache_cc)


async def asgi_app(scope, receive, send):
    """Point d'entrée ASGI 3.0 principal gérant Lifespan, WebSockets (`/api/live`), API REST/SSE et SPA.

    Routes exposées :
    - `WS  /api/live`               : appel vocal/vidéo temps réel Gemini 4 Live (authentifié).
    - `GET /health`, `/api/config`  : sonde de santé et capacités disponibles (public, sans secrets).
    - `POST /api/login`             : authentification RBAC -> émission d'un `session_id` Bearer.
    - `GET /api/me`, `POST /api/logout`, `/api/new-chat` : gestion de session et contexte.
    - `GET/DELETE /api/conversations[/{id}]` : historique chiffré SQLite (`chat_store`).
    - `GET /api/tickets`            : lecture MCP des tickets ouverts et historiques du périmètre.
    - `GET /api/citation-image`     : rendu PNG sécurisé d'une page/figure citée.
    - `POST /api/voice`             : transcription audio (Groq Whisper / Azure STT).
    - `POST /api/ticket/decision`   : validation ou refus HITL d'un brouillon de ticket en attente.
    - `POST /api/chat` & `/api/chat/stream` : exécution du graphe multi-agents (JSON ou SSE temps réel).
    - `GET /*`                      : distribution du bundle statique SPA React.
    """
    if scope["type"] == "lifespan":
        while True:
            event = await receive()
            if event["type"] == "lifespan.startup":
                LOGGER.info("SIMANDOC Web API (assistant-ui) ready")
                await send({"type": "lifespan.startup.complete"})
            elif event["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return
        return
    # -----------------------------------------------------------------------
    # 2. Canal WebSocket : appel vocal/vidéo temps réel Gemini 4 Live (/api/live)
    # -----------------------------------------------------------------------
    if scope["type"] == "websocket":
        path = scope["path"] or "/"
        if path != "/api/live":
            await send({"type": "websocket.close", "code": 4404})
            return
        headers = {k.lower(): v.decode("latin1") for k, v in scope.get("headers", ())}
        params = parse_qs(scope.get("query_string", b"").decode("utf-8", errors="replace"))
        # Contrôle RBAC avant même d'accepter le handshake WebSocket (code 4401 si non autorisé).
        sid = _session_id(headers, params)
        session = STORE.get(sid)
        actor = _actor(session) if session else None
        if not session or not actor:
            await send({"type": "websocket.close", "code": 4401})
            return
        voice_name = (params.get("voice") or ["Aoede"])[0]
        await live_call.handle_live_websocket(
            scope,
            receive,
            send,
            session=session,
            actor=actor,
            serialize_citations=_serialize_citations,
            voice_name=voice_name,
        )
        return
    if scope["type"] != "http":
        return

    method = scope["method"]
    path = scope["path"] or "/"
    headers = {k.lower(): v.decode("latin1") for k, v in scope.get("headers", ())}
    params = parse_qs(scope.get("query_string", b"").decode("utf-8", errors="replace"))

    if method == "GET" and path.rstrip("/") == "/health":
        await _send_json(send, 200, {"status": "ok", "app": "SIMANDOC-Web"})
        return

    if method == "GET" and path == "/api/config":
        await _send_json(send, 200, _config_payload())
        return

    if method == "POST" and path == "/api/login":
        try:
            data = json.loads((await _read_body(receive, limit=16_384)).decode("utf-8"))
        except ValueError:
            await _send_json(send, 400, {"error": "Requête JSON invalide."})
            return
        key = str(data.get("key") or "").strip()
        if not key:
            await _send_json(send, 401, {"error": "Veuillez saisir votre code MaintiDoc."})
            return
        try:
            actor = authenticate(key)
        except PermissionError:
            await _send_json(send, 401, {"error": "Code MaintiDoc invalide."})
            return
        audit("login", actor)
        sid = STORE.create(key, actor)
        await _send_json(send, 200, {"session_id": sid, "actor": _actor_payload(actor), "config": _config_payload()})
        return

    # -----------------------------------------------------------------------
    # Barrière d'authentification Bearer pour tous les endpoints privés `/api/*`
    # -----------------------------------------------------------------------
    if path.startswith("/api/"):
        sid = _session_id(headers, params)
        session = STORE.get(sid)
        actor = _actor(session) if session else None
        if not session or not actor:
            await _send_json(send, 401, {"error": "Session expirée ou non authentifiée."})
            return

        if method == "GET" and path == "/api/me":
            await _send_json(send, 200, {"actor": _actor_payload(actor), "config": _config_payload()})
            return

        if method == "POST" and path == "/api/logout":
            _clear_pending(session, actor)
            STORE.delete(sid)
            await _send_json(send, 200, {"status": "logged_out"})
            return

        if method == "POST" and path == "/api/new-chat":
            _clear_pending(session, actor)
            session["conversation_id"] = None
            session["messages"].clear()
            await _send_json(send, 200, {"status": "cleared"})
            return

        if method == "GET" and path == "/api/conversations":
            convs = await asyncio.to_thread(chat_store.list_conversations, actor.name)
            await _send_json(send, 200, {"conversations": convs})
            return

        if path.startswith("/api/conversations/"):
            conv_id = path.split("/api/conversations/", 1)[1].strip("/")
            if not conv_id:
                await _send_json(send, 400, {"error": "Identifiant de conversation manquant."})
                return
            if method == "GET":
                stored = await asyncio.to_thread(chat_store.get_conversation_messages, actor.name, conv_id)
                if stored is None:
                    await _send_json(send, 404, {"error": "Conversation introuvable."})
                    return
                _clear_pending(session, actor)
                session["conversation_id"] = conv_id
                ui_items = _rehydrate_history_messages(session, actor, stored)
                await _send_json(send, 200, {"conversation_id": conv_id, "messages": ui_items})
                return
            if method == "DELETE":
                deleted = await asyncio.to_thread(chat_store.delete_conversation, actor.name, conv_id)
                if session.get("conversation_id") == conv_id:
                    _clear_pending(session, actor)
                    session["conversation_id"] = None
                    session["messages"].clear()
                await _send_json(send, 200, {"deleted": deleted})
                return

        if method == "GET" and path == "/api/tickets":
            payload = await _fetch_actor_tickets(actor, session["token"])
            await _send_json(send, 200, payload)
            return

        if method == "GET" and path == "/api/citation-image":
            cid = (params.get("cid") or [""])[0]
            citation = session["citations"].get(cid)
            if not citation:
                await _send_json(send, 404, {"error": "Source introuvable."})
                return
            png = await asyncio.to_thread(_render_citation_png, actor, citation)
            if not png:
                await _send_json(send, 403, {"error": "Accès refusé ou image indisponible."})
                return
            await _send(send, 200, png, "image/png")
            return

        if method == "POST" and path == "/api/voice":
            if not voice.is_configured():
                await _send_json(send, 503, {"error": "Transcription vocale non configurée (GROQ_API_KEY)."})
                return
            try:
                data = json.loads((await _read_body(receive, limit=16 * 1024 * 1024)).decode("utf-8"))
                raw = base64.b64decode(data.get("audio_base64") or "")
            except (ValueError, TypeError):
                await _send_json(send, 400, {"error": "Audio invalide."})
                return
            if not raw or len(raw) > voice.MAX_AUDIO_BYTES:
                await _send_json(send, 400, {"error": "Audio vide ou trop volumineux (10 Mio max)."})
                return
            mime = str(data.get("mime_type") or "audio/webm")
            ext = "webm" if "webm" in mime else "mp4" if "mp4" in mime else "wav" if "wav" in mime else "ogg"
            transcript = await asyncio.to_thread(
                voice.transcribe_audio, raw, filename=f"voice.{ext}", mime_type=mime,
            )
            if not transcript:
                await _send_json(send, 502, {"error": "Impossible de transcrire l'audio."})
                return
            await _send_json(send, 200, {"transcript": transcript})
            return

        # -------------------------------------------------------------------
        # Validation humaine (HITL) d'un brouillon de ticket MCP en attente
        # -------------------------------------------------------------------
        if method == "POST" and path == "/api/ticket/decision":
            pending = session.get("pending_ticket")
            if not pending:
                await _send_json(send, 404, {"error": "Aucun brouillon en attente."})
                return
            try:
                data = json.loads((await _read_body(receive, limit=16_384)).decode("utf-8"))
            except ValueError:
                await _send_json(send, 400, {"error": "Requête JSON invalide."})
                return
            approved = bool(data.get("approved"))
            draft = pending["draft"]
            draft_msg_id = session.get("pending_draft_msg_id")
            try:
                # Déportation dans un thread (`asyncio.to_thread`) indispensable : `resume_ticket`
                # appelle en interne `asyncio.run(...)` pour le client MCP stdio, ce qui lèverait
                # une RuntimeError s'il était exécuté directement sur la boucle ASGI active.
                reply = await asyncio.to_thread(
                    resume_ticket, graph_app, pending["config"], draft, approved,
                    token=session["token"],
                )
            except (PermissionError, ValueError) as error:
                await _send_json(send, 400, {"error": str(error)})
                return
            finally:
                # Purge systématique du thread LangGraph (idempotence & libération mémoire).
                graph_app.checkpointer.delete_thread(pending["config"]["configurable"]["thread_id"])
                session["pending_ticket"] = None
                session["pending_draft_msg_id"] = None
            sanitized = _sanitize_result(session, actor, reply)
            conv_id = session.get("conversation_id")
            if conv_id:
                # Persistance chiffrée SQLite : marque le brouillon comme résolu puis enregistre le résultat final.
                if draft_msg_id:
                    await asyncio.to_thread(
                        chat_store.update_message_payload,
                        actor.name, conv_id, draft_msg_id,
                        {"ticketDraft": draft, "ticketResolved": "approved" if approved else "refused"},
                    )
                await asyncio.to_thread(
                    chat_store.append_message,
                    actor.name, conv_id, "assistant", sanitized.get("answer", ""),
                    {"result": sanitized},
                )
            await _send_json(send, 200, {"type": "response", "result": sanitized, "conversation_id": conv_id})
            return

        # -------------------------------------------------------------------
        # Exécution du graphe multi-agents : JSON synchrone ou streaming SSE
        # -------------------------------------------------------------------
        if method == "POST" and path in {"/api/chat", "/api/chat/stream"}:
            stream_mode = path == "/api/chat/stream"
            try:
                data = json.loads((await _read_body(receive, limit=12 * 1024 * 1024)).decode("utf-8"))
            except ValueError:
                await _send_json(send, 400, {"error": "Requête JSON invalide."})
                return
            # Empêche l'envoi d'une nouvelle question tant qu'un brouillon HITL actif (< 5 min) n'est pas tranché.
            pending = session.get("pending_ticket")
            if pending:
                if pending["config"]["configurable"]["approval_deadline"] <= monotonic():
                    _clear_pending(session, actor)
                else:
                    await _send_json(send, 409, {"error": "Veuillez d'abord approuver ou refuser le brouillon de ticket en attente."})
                    return
            message = str(data.get("text") or "").strip()
            photo_b64 = data.get("image_base64") or ""
            photo_bytes = None
            if photo_b64:
                if "," in photo_b64:
                    photo_b64 = photo_b64.split(",", 1)[1]
                try:
                    photo_bytes = base64.b64decode(photo_b64)
                except ValueError:
                    await _send_json(send, 400, {"error": "Image invalide."})
                    return
                if len(photo_bytes) > PHOTO_BYTES:
                    await _send_json(send, 400, {"error": "Photo trop volumineuse (5 Mio max)."})
                    return
            if not message and photo_bytes:
                message = "Analyse cette photo."
            if not message:
                await _send_json(send, 400, {"error": "Message vide."})
                return
            if len(message) > QUESTION_LIMIT:
                await _send_json(send, 400, {"error": f"Question trop longue ({QUESTION_LIMIT} caractères max)."})
                return

            defaults = _config_payload()["defaults"]
            provider = str(data.get("provider") or defaults["provider"])
            bge_provider = str(data.get("bge_provider") or defaults["bge_provider"])
            clip_provider = str(data.get("clip_provider") or defaults["clip_provider"])
            reranker_provider = str(data.get("reranker_provider") or defaults["reranker_provider"])
            question, photo = merge_clarification(session["clarification"], message, photo_bytes)
            chat_hist = recent_dialogue(session["messages"], provider)
            sess_ctx = recent_session_context(session["messages"], clarification=session["clarification"])

            def _run_pipeline(on_step=None):
                """Exécute `start_request` dans un thread travailleur en branchant le `progress_sink`."""
                # Le ContextVar `progress_sink` permet aux agents d'appeler `emit_progress(label)`
                # sans couplage direct avec la couche HTTP/SSE.
                handle = progress_sink.set(on_step) if on_step is not None else None
                try:
                    return start_request(
                        graph_app,
                        question,
                        photo,
                        token=session["token"],
                        provider=provider,
                        clip_provider=clip_provider,
                        bge_provider=bge_provider,
                        reranker_provider=reranker_provider,
                        chat_history=chat_hist,
                        session_context=sess_ctx,
                    )
                finally:
                    if handle is not None:
                        progress_sink.reset(handle)

            if not stream_mode:
                try:
                    # Exécution hors boucle ASGI (non bloquante + compatible avec `asyncio.run` interne MCP).
                    output, config = await asyncio.to_thread(_run_pipeline, None)
                except (PermissionError, ValueError) as error:
                    await _send_json(send, 400, {"error": str(error)})
                    return
            else:
                # Ouverture d'un flux Server-Sent Events (SSE) sans mise en tampon proxy (`x-accel-buffering: no`).
                await send({
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"content-type", b"text/event-stream; charset=utf-8"),
                        (b"cache-control", b"no-cache, no-store"),
                        (b"x-accel-buffering", b"no"),
                    ],
                })

                async def _emit_sse(event_obj: dict, *, more_body: bool = True) -> None:
                    chunk = f"data: {json.dumps(event_obj, ensure_ascii=False)}\n\n".encode("utf-8")
                    await send({"type": "http.response.body", "body": chunk, "more_body": more_body})

                loop = asyncio.get_running_loop()
                # File asynchrone pont entre le thread synchrone LangGraph et le flux SSE ASGI.
                step_queue: asyncio.Queue[tuple[str, object]] = asyncio.Queue()

                def _push_step(label: str) -> None:
                    # Callback thread-safe appelé depuis le thread LangGraph (`emit_progress`).
                    loop.call_soon_threadsafe(step_queue.put_nowait, ("step", label))

                async def _worker_task() -> None:
                    try:
                        res_tuple = await asyncio.to_thread(_run_pipeline, _push_step)
                        await step_queue.put(("ok", res_tuple))
                    except (PermissionError, ValueError) as err:
                        await step_queue.put(("err", str(err)))
                    except Exception:
                        await step_queue.put(("err", "Erreur interne pendant le traitement."))

                task = asyncio.create_task(_worker_task())
                output = config = None
                err_msg = None
                # Boucle de diffusion en temps réel des événements `step` jusqu'à réception de `ok` ou `err`.
                while True:
                    kind, payload_val = await step_queue.get()
                    if kind == "step":
                        await _emit_sse({"type": "step", "label": str(payload_val)})
                    elif kind == "err":
                        err_msg = str(payload_val)
                        break
                    elif kind == "ok":
                        output, config = payload_val  # type: ignore[misc]
                        break
                await task
                if err_msg is not None:
                    await _emit_sse({"type": "error", "error": err_msg}, more_body=False)
                    return

            # Persistance chiffrée SQLite (via thread) du tour utilisateur et de la conversation.
            conv_id, created_conv = await asyncio.to_thread(_ensure_conversation, session, actor, message)
            await asyncio.to_thread(chat_store.append_message, actor.name, conv_id, "user", message)

            # Cas 1 : Interruption HITL LangGraph -> sauvegarde du brouillon et attente de `/api/ticket/decision`.
            interruptions = output.get("__interrupt__", ())
            if interruptions:
                draft = interruptions[0].value["draft"]
                session["clarification"] = None
                session["pending_ticket"] = {"config": config, "draft": draft}
                draft_text = "Aucun ticket n'a encore été créé. Vérifiez le brouillon ci-dessous avant de confirmer."
                draft_msg_id = await asyncio.to_thread(
                    chat_store.append_message,
                    actor.name, conv_id, "assistant", draft_text,
                    {"ticketDraft": draft},
                )
                session["pending_draft_msg_id"] = draft_msg_id
                final_payload = {
                    "type": "ticket_draft",
                    "draft": draft,
                    "conversation_id": conv_id,
                    "conversation": created_conv,
                }
            # Cas 2 : Réponse finale (RAG, MCP lecture, conversation ou demande de clarification).
            else:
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

                sanitized = _sanitize_result(session, actor, response)
                await asyncio.to_thread(
                    chat_store.append_message,
                    actor.name, conv_id, "assistant", sanitized.get("answer", ""),
                    {"result": sanitized},
                )
                final_payload = {
                    "type": "response",
                    "result": sanitized,
                    "conversation_id": conv_id,
                    "conversation": created_conv,
                }

            if stream_mode:
                chunk = f"data: {json.dumps({'type': 'done', 'payload': final_payload}, ensure_ascii=False)}\n\n".encode("utf-8")
                await send({"type": "http.response.body", "body": chunk, "more_body": False})
            else:
                await _send_json(send, 200, final_payload)
            return

        await _send_json(send, 404, {"error": "Endpoint introuvable."})
        return

    if method == "GET":
        await _serve_static(send, path)
        return

    await _send_json(send, 405, {"error": "method_not_allowed"})


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("SIMANDOC_WEB_PORT", "8000"))
    uvicorn.run(asgi_app, host="0.0.0.0", port=port, log_level="warning")
