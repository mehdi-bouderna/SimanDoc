"""
===============================================================================
SIMANDOC / MaintiDoc — Passerelle WebSocket Temps Réel Gemini 4 Live
===============================================================================
Statut du fichier : Interface active (module d'appel audio/vidéo temps réel
                    monté sur `/api/live` par `scripts/web_api.py`).

Rôle dans l'architecture globale (Étape 5 — Multimodalité Temps Réel & Sécurité) :
    Ce module implémente un proxy WebSocket bidirectionnel authentifié entre le
    navigateur de l'opérateur (micro PCM 16 kHz + flux caméra JPEG + avatar 3D)
    et l'API Google Gemini 4 Live (`models/gemini-4-live`, `BidiGenerateContent`).

    Choix d'architecture sécurité (Zero-Trust côté navigateur) :
    - La clé `GEMINI_API_KEY` ne quitte JAMAIS le serveur backend.
    - Chaque outil appelé par le modèle (`toolCall`) est exécuté côté serveur
      sous l'identité RBAC de la session active (`actor` + `session["token"]`).
    - La création de ticket applique le MÊME contrôle Human-in-the-Loop (HITL)
      et le MÊME jeton d'approbation HMAC-SHA256 (`issue_approval`) que le chat :
      validation possible à l'oral (`confirm_pending_ticket`) OU par clic sur
      le bouton à l'écran (`ticket_decision`), jamais de création silencieuse.

Flux média & protocole :
    Navigateur ──(PCM 16 kHz + JPEG caméra + clics HITL)──► `live_call.py`
                                                                 │ (WSS + tools)
                                                                 ▼
                                                        `models/gemini-4-live`
    Navigateur ◄──(PCM 24 kHz + transcriptions + citations + brouillon)──┘

Appelants / Clients :
    Appelé exclusivement par `scripts/web_api.py` lors de la connexion WebSocket
    authentifiée sur `/api/live?sid=<session_id>&voice=<Aoede|...>`.

Dépendances principales :
    - `websockets` : client WebSocket asynchrone vers l'endpoint Google Gemini Live.
    - `asyncio` : relais bidirectionnel simultané (`client_to_gemini` & `gemini_to_client`).
    - `langsmith` (`@traceable` + `agent_tracing_context`) : observabilité des appels d'outils.
    - `rag_worker` : recherche documentaire hybride RBAC (`retrieve`).
    - `check_mcp_history` & `maintidoc.mcp_server` : lecture/création MCP et signature HMAC.
===============================================================================
"""
# Concurrence asynchrone : deux coroutines parallèles relaient les flux dans les deux sens + `to_thread` pour le RAG.
import asyncio
# Encodage/décodage JSON des trames WebSocket client et des messages protocolaires Gemini Live.
import json
# Journalisation des ouvertures, fermetures anormales et erreurs de flux temps réel.
import logging
# Accès environnement système (conservé pour compatibilité utilitaire).
import os
# Ajout du répertoire `scripts/` au `sys.path` pour résoudre les imports frères.
import sys
# Manipulation de chemins système.
from pathlib import Path
# Typage de la fonction de sérialisation sécurisée des citations injectée par `web_api.py`.
from typing import Callable
# Génération d'un nonce unique par approbation HITL (anti-rejeu / idempotence MCP).
from uuid import uuid4

# LangSmith : décoration `@traceable` pour tracer chaque outil exécuté durant un appel vidéo.
from langsmith import traceable
# Client WebSocket asynchrone pour la connexion WSS persistante vers Gemini 4 Live.
import websockets

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Opérations MCP asynchrones (historique, tickets ouverts, soumission de ticket signé).
from check_mcp_history import fetch_history, fetch_open_tickets, submit_ticket
# Détection de la disponibilité des encodeurs cloud (Cloudflare BGE/Reranker, Roboflow CLIP) pour latence minimale.
from maintidoc import cloudflare_bge, roboflow_clip
# Lecture centralisée de la configuration (.env / variables d'environnement).
from maintidoc.cloud_backend import read_settings
# Émission du jeton cryptographique HMAC-SHA256 liant acteur + brouillon exact + opération MCP.
from maintidoc.mcp_server import issue_approval
# Contrôle d'accès RBAC (rôles, manuels autorisés, vérification outil/équipement, validation de brouillon, audit).
from maintidoc.security import ROLES, allowed_documents, audit, credential, tool_actor, validate_draft
# Propagation du contexte de traçabilité LangSmith avec filtrage des secrets (`safe_trace_inputs`).
from maintidoc.tracing import agent_tracing_context, safe_trace_inputs
# Résolution de la liste des équipements MCP accessibles au rôle de l'opérateur.
from mcp_workflow import allowed_equipments
# Moteur RAG multimodal hybride (BGE-M3 + CLIP + Qdrant + Reranker).
import rag_worker

LOGGER = logging.getLogger("maintidoc.live_call")
# Modèle multimodal natif bidirectionnel Google Gemini 4 Live (audio PCM + vidéo + function calling).
GEMINI_LIVE_MODEL = "models/gemini-4-live"
# Endpoint WebSocket officiel BidiGenerateContent de l'API Gemini v1beta.
GEMINI_WS_BASE = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)
# Liste blanche des voix pré-entraînées autorisées pour la synthèse vocale temps réel.
ALLOWED_VOICES = {"Aoede", "Puck", "Charon", "Kore", "Fenrir"}


def gemini_api_key() -> str:
    """Lit la clé `GEMINI_API_KEY` côté serveur (jamais transmise au navigateur)."""
    return read_settings(("GEMINI_API_KEY",)).get("GEMINI_API_KEY", "").strip()


def is_configured() -> bool:
    """Indique si la fonctionnalité d'appel vidéo temps réel Gemini 4 Live est activée."""
    return bool(gemini_api_key())


def _system_instruction(actor) -> str:
    """Construit les consignes système personnalisées au périmètre RBAC de l'opérateur connecté.

    Injecte le nom, le rôle, les manuels et les équipements autorisés, et impose :
    - Le refus poli des sujets hors maintenance industrielle.
    - L'appel obligatoire à `search_manuals` avant d'énoncer toute valeur ou procédure technique.
    - Le protocole HITL en deux temps (`propose_ticket` puis `confirm_pending_ticket`).
    """
    docs = ", ".join(allowed_documents(actor)) or "aucun"
    eqs = ", ".join(allowed_equipments(actor)) or "aucun"
    return (
        "Tu es SIMANDOC (MaintiDoc), un assistant vocal et vidéo temps réel dédié uniquement "
        "à la maintenance industrielle. Réponds dans la langue de l'utilisateur (français par défaut), "
        "de façon claire, naturelle et concise (adaptée à l'oral).\n"
        f"Utilisateur connecté : {actor.name} (rôle : {actor.role}).\n"
        f"Manuels autorisés : {docs}.\n"
        f"Équipements MCP autorisés : {eqs}.\n"
        "Règles strictes :\n"
        "1. Salutations et échanges simples : réponds chaleureusement en une ou deux phrases.\n"
        "2. Questions hors maintenance industrielle (culture générale, IA générative, sport, météo, etc.) : "
        "ne réponds jamais au sujet hors domaine ; décline poliment en rappelant que tu es SIMANDOC, "
        "assistant dédié uniquement à la maintenance industrielle.\n"
        "3. Questions techniques ou sur un équipement/schéma : appelle TOUJOURS l'outil search_manuals "
        "avant de citer des valeurs, tensions, normes, voyants LED ou procédures. Ne devine jamais.\n"
        "4. Historique ou tickets d'un équipement : appelle get_equipment_history ou get_open_tickets.\n"
        "5. Création d'un ticket de maintenance : appelle d'abord propose_ticket(equipment_id, title, description) "
        "pour afficher le brouillon à l'écran, lis le résumé à l'utilisateur et demande-lui de confirmer. "
        "Ne confirme jamais tout seul : appelle confirm_pending_ticket(approved=true) UNIQUEMENT après que "
        "l'utilisateur a explicitement confirmé (ou approved=false s'il refuse/annule).\n"
        "6. Si l'utilisateur montre un équipement, un voyant ou une capture à la caméra, décris ce que tu observes "
        "puis vérifie dans les manuels avec search_manuals avant de conclure."
    )


def _tool_declarations() -> list[dict]:
    """Déclare les 5 outils (Function Calling) exposés à Gemini 4 Live.

    Outils déclarés (tous protégés par RBAC côté serveur) :
    1. `search_manuals` : recherche RAG dans les manuels autorisés.
    2. `get_equipment_history` : consultation MCP de l'historique d'interventions.
    3. `get_open_tickets` : consultation MCP des tickets ouverts.
    4. `propose_ticket` : prépare et affiche un brouillon HITL (sans écriture).
    5. `confirm_pending_ticket` : finalise ou annule le brouillon après accord explicite.
    """
    return [
        {
            "functionDeclarations": [
                {
                    "name": "search_manuals",
                    "description": (
                        "Search the user's authorized industrial maintenance manuals (Siemens SIMATIC S7, "
                        "SINAMICS G120, APC Smart-UPS) for technical specifications, LED states, wiring, "
                        "safety precautions, or troubleshooting procedures."
                    ),
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "query": {
                                "type": "STRING",
                                "description": "Precise technical search query in French or English.",
                            }
                        },
                        "required": ["query"],
                    },
                },
                {
                    "name": "get_equipment_history",
                    "description": "Read the maintenance intervention history for an authorized equipment ID (e.g. SIMATIC-S7-02, SINAMICS-G120-01, APC-UPS-01).",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "equipment_id": {
                                "type": "STRING",
                                "description": "Equipment identifier, e.g. SIMATIC-S7-02.",
                            }
                        },
                        "required": ["equipment_id"],
                    },
                },
                {
                    "name": "get_open_tickets",
                    "description": "List open maintenance tickets for an authorized equipment ID.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "equipment_id": {
                                "type": "STRING",
                                "description": "Equipment identifier, e.g. SIMATIC-S7-02.",
                            }
                        },
                        "required": ["equipment_id"],
                    },
                },
                {
                    "name": "propose_ticket",
                    "description": (
                        "Prepare a maintenance ticket draft for human-in-the-loop approval and display it on screen. "
                        "Always call this first when the user asks to create/open a ticket, then ask the user to confirm."
                    ),
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "equipment_id": {
                                "type": "STRING",
                                "description": "Authorized equipment identifier (e.g. SIMATIC-S7-02, SINAMICS-G120-01, APC-UPS-01).",
                            },
                            "title": {
                                "type": "STRING",
                                "description": "Short clear maintenance ticket title (max 120 chars).",
                            },
                            "description": {
                                "type": "STRING",
                                "description": "Detailed description of the observed fault or maintenance request.",
                            },
                        },
                        "required": ["equipment_id", "title", "description"],
                    },
                },
                {
                    "name": "confirm_pending_ticket",
                    "description": (
                        "Finalize or cancel the currently pending ticket draft ONLY after the user explicitly "
                        "confirms or refuses it."
                    ),
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "approved": {
                                "type": "BOOLEAN",
                                "description": "true if the user explicitly confirmed creating the ticket, false if refused/cancelled.",
                            }
                        },
                        "required": ["approved"],
                    },
                },
            ]
        }
    ]


@traceable(run_type="tool", name="live_search_manuals", process_inputs=safe_trace_inputs)
def _run_search_manuals(query: str, actor) -> tuple[dict, list[dict]]:
    """Exécute la recherche documentaire RAG filtrée sur les manuels autorisés de `actor`.

    Appelée dans un thread (`asyncio.to_thread`) lors d'un `toolCall` `search_manuals`.
    Privilégie automatiquement les encodeurs cloud (Cloudflare/Roboflow) s'ils sont
    configurés afin de minimiser la latence vocale en temps réel.

    Retourne
    --------
    tuple[dict, list[dict]]
        `(résultats_pour_Gemini, citations_brutes_pour_affichage_écran)`.
    """
    docs = list(allowed_documents(actor))
    if not docs:
        return {"error": "Aucun manuel autorisé pour cet utilisateur."}, []
    bge = "cloudflare" if cloudflare_bge.is_configured() else "local"
    clip = "roboflow" if roboflow_clip.is_configured() else "local"
    rerank = "cloudflare" if cloudflare_bge.is_configured() else "local"
    records, _ = rag_worker.retrieve(
        query, None, actor, docs, clip_provider=clip, bge_provider=bge, reranker_provider=rerank,
    )
    if not records:
        return {"results": [], "message": "Aucun extrait trouvé dans les manuels autorisés."}, []
    excerpts = []
    citations = []
    # Limite aux 4 extraits les plus pertinents pour garder le contexte vocal concis et rapide.
    for row in records[:4]:
        ref = rag_worker.reference(row)
        citations.append({**ref, "source_type": row.get("modality", "text"), "excerpt": (row.get("text") or "")[:360]})
        excerpts.append({
            "document_id": ref["document_id"],
            "page": ref["page"],
            "element_id": ref["element_id"],
            "text": (row.get("text") or "")[:700],
        })
    return {"results": excerpts}, citations


@traceable(run_type="tool", name="live_mcp_tool", process_inputs=safe_trace_inputs)
async def _run_mcp_tool(tool_name: str, equipment_id: str, actor, token: str) -> dict:
    """Exécute une lecture MCP (`get_equipment_history` ou `get_open_tickets`) sous contrôle RBAC.

    Vérifie à la fois le droit global du rôle (`ROLES[actor.role][1]`) et le droit
    spécifique sur `equipment_id` (`tool_actor`) avant d'interroger le serveur MCP.
    """
    eq_id = str(equipment_id or "").strip().upper()
    if not ROLES[actor.role][1]:
        audit(tool_name, actor, "denied")
        return {"error": "Accès refusé au registre MCP pour ce rôle."}
    try:
        tool_actor(tool_name, eq_id, token)
    except PermissionError:
        return {"error": f"Accès refusé pour l'équipement {eq_id}."}
    handle = credential.set(token)
    try:
        rows = await (fetch_history(eq_id) if tool_name == "get_equipment_history" else fetch_open_tickets(eq_id))
        return {"equipment_id": eq_id, "items": rows}
    except Exception:
        return {"error": f"Impossible de consulter le registre MCP pour {eq_id}."}
    finally:
        credential.reset(handle)


@traceable(run_type="tool", name="live_propose_ticket", process_inputs=safe_trace_inputs)
def _validate_live_draft(args: dict, actor, token: str) -> tuple[dict | None, str | None]:
    """Valide un brouillon de ticket proposé en appel vidéo (RBAC + bornes de champs) sans l'écrire.

    Retourne `(draft, None)` si le brouillon est conforme et autorisé, ou `(None, message_erreur)`.
    """
    if not ROLES[actor.role][2]:
        audit("create_ticket", actor, "denied")
        return None, "Votre rôle n'a pas la permission de créer des tickets."
    eq_id = str(args.get("equipment_id") or "").strip().upper()
    title = " ".join(str(args.get("title") or "").split())[:120]
    description = " ".join(str(args.get("description") or "").split())[:1500]
    draft = {"equipment_id": eq_id, "title": title, "description": description}
    try:
        validate_draft(**draft)
        tool_actor("create_ticket", eq_id, token)
    except ValueError as err:
        return None, str(err)
    except PermissionError:
        allowed = ", ".join(allowed_equipments(actor)) or "aucun"
        return None, f"Accès refusé pour {eq_id}. Équipements autorisés : {allowed}."
    return draft, None


@traceable(run_type="tool", name="live_confirm_ticket", process_inputs=safe_trace_inputs)
async def _finalize_live_draft(draft: dict, approved: bool, actor, token: str) -> dict:
    """Finalise la décision HITL (approbation ou refus) pour le brouillon en attente.

    Sécurité : applique exactement le même mécanisme cryptographique que le chat texte :
    si `approved=True`, émet un jeton d'approbation HMAC (`issue_approval`) lié au
    brouillon exact, à l'acteur et à un identifiant d'opération unique (`uuid4().hex`),
    puis appelle `submit_ticket` sur le serveur MCP.
    """
    if not approved:
        audit("ticket_approval", actor, "refused")
        return {"status": "ticket_rejected", "message": "Brouillon refusé. Aucun ticket créé."}
    handle = credential.set(token)
    try:
        approval_token = issue_approval(draft, token, uuid4().hex)
        reply = await submit_ticket(draft, approval_token)
        status = reply.get("status", "error")
        if status in {"created", "already_created"}:
            tid = reply.get("ticket_id", "")
            return {
                "status": status,
                "ticket_id": tid,
                "equipment_id": draft["equipment_id"],
                "message": f"Ticket créé avec succès : {tid} pour {draft['equipment_id']}.",
            }
        return {"status": "ticket_blocked", "message": "Le serveur MCP a refusé cette approbation."}
    except PermissionError:
        return {"status": "denied", "message": "Vous n'avez pas la permission de créer ce ticket."}
    except Exception:
        audit("mcp_create", actor, "error")
        return {"status": "mcp_error", "message": "Erreur lors de la création du ticket MCP."}
    finally:
        credential.reset(handle)


async def handle_live_websocket(
    scope,
    receive,
    send,
    *,
    session: dict,
    actor,
    serialize_citations: Callable[[dict, object, list[dict]], list[dict]],
    voice_name: str = "Aoede",
) -> None:
    """Gère une session WebSocket complète d'appel vocal/vidéo temps réel avec Gemini 4 Live.

    Étapes clés :
    1. Vérifie `GEMINI_API_KEY`, accepte la connexion WebSocket ASGI et ouvre le tunnel WSS
       vers `models/gemini-4-live`.
    2. Envoie le message `setup` configurant :
       - Sortie audio PCM 24 kHz (`responseModalities: ["AUDIO"]`) et voix choisie.
       - Instructions système RBAC + transcription entrée/sortie (`input/outputAudioTranscription`).
       - Détection d'activité vocale (VAD, silence 550 ms) et compression glissante de
         fenêtre de contexte (`contextWindowCompression.slidingWindow`) pour éviter la
         saturation sur les appels longs avec vidéo.
       - Déclaration des 5 outils RAG/MCP.
    3. Lance deux coroutines concurrentes (`client_to_gemini` et `gemini_to_client`) et arrête
       proprement les deux dès que l'un des côtés se déconnecte (`FIRST_COMPLETED`).

    Paramètres
    ----------
    scope, receive, send : primitives ASGI WebSocket.
    session : dict
        Session web authentifiée contenant le jeton RBAC et le cache de citations.
    actor : Actor
        Opérateur authentifié (détermine droits RAG et MCP).
    serialize_citations : Callable
        Callback de `web_api.py` générant les URLs sécurisées `/api/citation-image?cid=...`.
    voice_name : str, défaut "Aoede"
        Voix pré-entraînée souhaitée (filtrée contre `ALLOWED_VOICES`).
    """
    key = gemini_api_key()
    if not key:
        await send({"type": "websocket.close", "code": 4403, "reason": "GEMINI_API_KEY missing"})
        return

    chosen_voice = voice_name if voice_name in ALLOWED_VOICES else "Aoede"
    await send({"type": "websocket.accept"})

    async def send_client(payload: dict) -> None:
        await send({"type": "websocket.send", "text": json.dumps(payload, ensure_ascii=False)})

    url = f"{GEMINI_WS_BASE}?key={key}"
    try:
        # Connexion WSS persistante vers Google Gemini Live (max_size 8 Mio pour les trames audio/outils).
        async with websockets.connect(url, open_timeout=15, max_size=8 * 1024 * 1024) as gemini_ws:
            setup_msg = {
                "setup": {
                    "model": GEMINI_LIVE_MODEL,
                    "generationConfig": {
                        # Sortie audio PCM 24 kHz en streaming natif (faible latence + lip-sync avatar 3D).
                        "responseModalities": ["AUDIO"],
                        "speechConfig": {
                            "voiceConfig": {
                                "prebuiltVoiceConfig": {"voiceName": chosen_voice}
                            }
                        },
                    },
                    "systemInstruction": {"parts": [{"text": _system_instruction(actor)}]},
                    # Active la transcription temps réel de la parole opérateur et de la réponse IA.
                    "inputAudioTranscription": {},
                    "outputAudioTranscription": {},
                    "realtimeInputConfig": {
                        # VAD serveur : considère la fin de tour de parole après 550 ms de silence.
                        "automaticActivityDetection": {
                            "silenceDurationMs": 550,
                        }
                    },
                    # Fenêtre glissante compressée : indispensable pour les appels vidéo prolongés.
                    "contextWindowCompression": {"slidingWindow": {}},
                    "tools": _tool_declarations(),
                }
            }
            await gemini_ws.send(json.dumps(setup_msg))
            audit("live_call_start", actor)
            # État partagé entre validation vocale (`gemini_to_client`) et clic bouton (`client_to_gemini`).
            pending_state: dict[str, dict | None] = {"draft": None}

            async def client_to_gemini() -> None:
                """Relaie les flux du navigateur (audio PCM 16 kHz, frames JPEG, clics HITL, texte) vers Gemini."""
                while True:
                    event = await receive()
                    ev_type = event.get("type")
                    if ev_type == "websocket.disconnect":
                        break
                    raw = event.get("text")
                    if not raw:
                        continue
                    try:
                        msg = json.loads(raw)
                    except ValueError:
                        continue
                    mtype = msg.get("type")
                    # Flux microphone PCM 16 kHz mono encodé en Base64.
                    if mtype == "audio" and msg.get("data"):
                        await gemini_ws.send(json.dumps({
                            "realtimeInput": {
                                "audio": {
                                    "mimeType": "audio/pcm;rate=16000",
                                    "data": msg["data"],
                                }
                            }
                        }))
                    # Captures périodiques caméra (ou partage d'écran) en JPEG Base64.
                    elif mtype == "video" and msg.get("data"):
                        await gemini_ws.send(json.dumps({
                            "realtimeInput": {
                                "video": {
                                    "mimeType": "image/jpeg",
                                    "data": msg["data"],
                                }
                            }
                        }))
                    # Validation/refus HITL déclenché par clic sur le bouton de l'interface (alternative à la voix).
                    elif mtype == "ticket_decision":
                        draft = pending_state.get("draft")
                        if not draft:
                            continue
                        pending_state["draft"] = None
                        approved = bool(msg.get("approved"))
                        with agent_tracing_context(
                            tags=["simandoc", "live_video", "ticket_button", "approved" if approved else "refused"],
                            metadata={"actor": actor.name, "role": actor.role, "equipment_id": draft["equipment_id"]},
                        ):
                            res = await _finalize_live_draft(draft, approved, actor, session["token"])
                        await send_client({"type": "ticket_result", **res})
                        # Informe Gemini de la décision prise à l'écran pour que l'avatar la confirme oralement.
                        note = (
                            f"[Système : l'opérateur vient d'approuver le brouillon à l'écran. {res['message']}]"
                            if approved
                            else "[Système : l'opérateur a refusé le brouillon à l'écran. Aucun ticket créé.]"
                        )
                        await gemini_ws.send(json.dumps({
                            "clientContent": {
                                "turns": [{"role": "user", "parts": [{"text": note}]}],
                                "turnComplete": True,
                            }
                        }))
                    elif mtype == "text" and msg.get("text"):
                        await gemini_ws.send(json.dumps({
                            "clientContent": {
                                "turns": [{"role": "user", "parts": [{"text": str(msg["text"])[:1000]}]}],
                                "turnComplete": True,
                            }
                        }))

            async def gemini_to_client() -> None:
                """Relaie les réponses Gemini (audio 24 kHz, transcriptions, barge-in) et exécute les `toolCall` RBAC."""
                async for raw in gemini_ws:
                    text_data = raw if isinstance(raw, str) else raw.decode("utf-8", errors="replace")
                    try:
                        data = json.loads(text_data)
                    except ValueError:
                        continue

                    if "setupComplete" in data:
                        await send_client({"type": "ready", "model": GEMINI_LIVE_MODEL, "voice": chosen_voice})
                        continue

                    # Exécution serveur des appels d'outils (RAG / MCP / HITL) sous identité RBAC stricte.
                    if tool_call := data.get("toolCall"):
                        responses = []
                        for call in tool_call.get("functionCalls") or ():
                            call_id = call.get("id", "")
                            name = call.get("name", "")
                            args = call.get("args") or {}
                            await send_client({"type": "tool_start", "name": name})
                            with agent_tracing_context(
                                tags=["simandoc", "live_video", "gemini-4-live", name],
                                metadata={"actor": actor.name, "role": actor.role, "voice": chosen_voice},
                            ):
                                if name == "search_manuals":
                                    query = str(args.get("query") or "").strip()
                                    # Déportation dans un thread pour ne pas interrompre le flux audio temps réel.
                                    result_obj, raw_cits = await asyncio.to_thread(_run_search_manuals, query, actor)
                                    if raw_cits:
                                        safe_cits = serialize_citations(session, actor, raw_cits)
                                        await send_client({"type": "citations", "citations": safe_cits})
                                elif name in {"get_equipment_history", "get_open_tickets"}:
                                    result_obj = await _run_mcp_tool(
                                        name, str(args.get("equipment_id") or ""), actor, session["token"],
                                    )
                                elif name == "propose_ticket":
                                    # Étape 1 HITL : valide et affiche le brouillon à l'écran, aucune écriture MCP.
                                    draft, err = _validate_live_draft(args, actor, session["token"])
                                    if err or not draft:
                                        result_obj = {"status": "error", "error": err or "Brouillon invalide."}
                                    else:
                                        pending_state["draft"] = draft
                                        await send_client({"type": "ticket_draft", "draft": draft})
                                        result_obj = {
                                            "status": "pending_approval",
                                            "draft": draft,
                                            "instruction": (
                                                "Le brouillon est affiché à l'écran. Résume-le brièvement à "
                                                "l'opérateur et demande-lui de confirmer (à l'oral ou via le bouton Approuver)."
                                            ),
                                        }
                                elif name == "confirm_pending_ticket":
                                    # Étape 2 HITL (confirmation vocale) : signe et soumet si `approved=True`.
                                    draft = pending_state.get("draft")
                                    if not draft:
                                        result_obj = {"status": "error", "error": "Aucun brouillon de ticket en attente."}
                                    else:
                                        pending_state["draft"] = None
                                        approved = bool(args.get("approved"))
                                        result_obj = await _finalize_live_draft(draft, approved, actor, session["token"])
                                        await send_client({"type": "ticket_result", **result_obj})
                                else:
                                    result_obj = {"error": f"Outil inconnu: {name}"}
                            await send_client({"type": "tool_end", "name": name})
                            responses.append({
                                "id": call_id,
                                "name": name,
                                "response": result_obj,
                            })
                        # Renvoi synchrone des résultats d'outils à Gemini pour qu'il formule la réponse orale.
                        await gemini_ws.send(json.dumps({"toolResponse": {"functionResponses": responses}}))
                        continue

                    # Contenu généré par le modèle : interruption (barge-in), transcriptions et trames PCM 24 kHz.
                    if server_content := data.get("serverContent"):
                        if server_content.get("interrupted"):
                            await send_client({"type": "interrupted"})
                        if in_tr := server_content.get("inputTranscription"):
                            if txt := (in_tr.get("text") or ""):
                                await send_client({"type": "transcript", "role": "user", "text": txt})
                        if out_tr := server_content.get("outputTranscription"):
                            if txt := (out_tr.get("text") or ""):
                                await send_client({"type": "transcript", "role": "assistant", "text": txt})
                        if model_turn := server_content.get("modelTurn"):
                            for part in model_turn.get("parts") or ():
                                inline = part.get("inlineData") or {}
                                mime = inline.get("mimeType", "")
                                if mime.startswith("audio/pcm") and inline.get("data"):
                                    await send_client({"type": "audio", "data": inline["data"]})
                        if server_content.get("turnComplete"):
                            await send_client({"type": "turn_complete"})

            # Exécution simultanée des deux flux ; la fermeture d'un côté annule proprement l'autre.
            t_in = asyncio.create_task(client_to_gemini())
            t_out = asyncio.create_task(gemini_to_client())
            done, pending = await asyncio.wait({t_in, t_out}, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            for task in done:
                exc = task.exception()
                if isinstance(exc, websockets.ConnectionClosed) and exc.code != 1000:
                    LOGGER.warning("Gemini 4 Live WS closed: code=%s reason=%s", exc.code, exc.reason)
                    try:
                        await send_client({
                            "type": "error",
                            "message": f"Gemini 4 Live fermé (code {exc.code}{': ' + exc.reason if exc.reason else ''}).",
                        })
                    except Exception:
                        pass
                elif exc and not isinstance(exc, (asyncio.CancelledError, websockets.ConnectionClosed)):
                    LOGGER.warning("Live call stream error: %s", exc)
    except Exception as error:
        LOGGER.warning("Gemini 4 Live connection failed: %s", type(error).__name__)
        try:
            await send_client({"type": "error", "message": "Connexion Gemini 4 Live interrompue."})
        except Exception:
            pass
    finally:
        try:
            await send({"type": "websocket.close", "code": 1000})
        except Exception:
            pass
