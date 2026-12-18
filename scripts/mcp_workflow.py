"""Sous-agent MCP, workflow Human-in-the-Loop (HITL) et points d'entrée sécurisés MaintiDoc.

Statut du fichier : Actif cœur (exécuté en ligne pour l'ensemble des requêtes entrantes via
``start_request()`` et pour toutes les opérations GMAO MCP + validation humaine de tickets via
``resume_ticket()``).

Position dans l'architecture globale MaintiDoc :
    Étapes 4 & 5 — Multi-agents (sous-agent MCP), validation humaine Human-in-the-Loop (HITL) et
    gouvernance de sécurité des requêtes.
    Ce module assure deux responsabilités complémentaires :
      1. **Sous-graphe MCP Agent** (``build_mcp_agent``) :
         - Lecture du registre GMAO (``read_history``, ``read_open_tickets``) avec double contrôle
           RBAC (rôle global + autorisation sur l'équipement) et appels asynchrones via
           ``scripts/check_mcp_history.py``.
         - Préparation de brouillon de ticket (``prepare_ticket``) supportant aussi bien un format
           structuré ``EQ | titre | description`` que le **langage naturel libre** (parsing et
           nettoyage automatique du titre et de la description).
         - Barrière **Human-in-the-Loop** (``approve_ticket``) reposant sur ``langgraph.types.interrupt``
           qui suspend l'exécution jusqu'à validation explicite d'un humain, suivie d'une émission de
           jeton cryptographique d'approbation (``issue_approval``) et d'une soumission idempotente.
      2. **Façades gouvernées** (``start_request``, ``resume_ticket``, ``ask_from_terminal``) :
         - Authentification, validation stricte des entrées et quotas (``consume_request``).
         - Budgets temporels globaux propagés par ``ContextVar`` (``request_deadline``, ``credential``).
         - Reprise sécurisée anti-tampering / anti-rejeu / anti-expiration (``RESUME_LOCK``,
           vérification du propriétaire, comparaison exacte du brouillon, expiration 300 s) via
           ``Command(resume=...)``.

Appelants :
    - ``scripts/agent_graph.py`` (construit ``mcp_agent`` et utilise ``result`` / ``ask_from_terminal``).
    - ``app.py`` (interface Streamlit appelant ``start_request`` et ``resume_ticket``).
    - ``scripts/api.py`` (API REST appelant ``start_request`` en lecture seule).

Dépendances principales :
    - ``langgraph`` (``StateGraph``, ``END``, ``Command``, ``interrupt``) : sous-graphe MCP et
      mécanisme natif de suspension/reprise Human-in-the-Loop.
    - ``langchain_core.runnables.RunnableConfig`` : accès au ``thread_id`` du checkpointer.
    - ``asyncio`` : pont vers les coroutines clientes MCP (``fetch_history``, ``fetch_open_tickets``,
      ``submit_ticket``).
    - ``maintidoc.{mcp_server, photos, security, conversation, tracing}``.
"""
# Bibliothèque standard : exécution des coroutines clientes MCP depuis les nœuds synchrones LangGraph
import asyncio
# Bibliothèque standard : affichage JSON du brouillon de ticket en mode terminal
import json
# Bibliothèque standard : parsing langage naturel des demandes de tickets et validation de ticket_id
import re
# Bibliothèque standard : verrou global `RESUME_LOCK` empêchant deux reprises concurrentes d'un brouillon
from threading import Lock
# Bibliothèque standard : deadlines monotones (insensibles au changement d'heure système) et timings
from time import monotonic, perf_counter
# Bibliothèque standard : génération d'un `thread_id` unique par requête pour le checkpointer LangGraph
from uuid import uuid4

# LangChain Core : type de configuration LangGraph portant `configurable.thread_id`
from langchain_core.runnables import RunnableConfig
# LangGraph : construction du sous-graphe MCP et primitives Human-in-the-Loop :
# - interrupt(payload) : met le graphe en pause, sauvegarde l'état dans InMemorySaver et renvoie le brouillon
# - Command(resume=...) : reprend l'exécution exactement après `interrupt()` avec la décision humaine
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt

# Client MCP stdio asynchrone (Étape 5) pour interroger `maintidoc.mcp_server`
from check_mcp_history import fetch_history, fetch_open_tickets, submit_ticket
# Listes blanches des fournisseurs de modèles locaux et cloud
from maintidoc import BGE_PROVIDERS, CLIP_PROVIDERS, LOCAL_DOCUMENT_MODELS, RERANKER_PROVIDERS
# Règles déterministes de routage et de sélection des historiques
from maintidoc.conversation import select_route, uses_document_search, uses_triage
# Émission du jeton d'approbation cryptographique signé (lié au brouillon, à l'acteur et au thread_id)
from maintidoc.mcp_server import issue_approval
# Validation anti-DoS/format et normalisation de la photo terrain avant encodage/VLM
from maintidoc.photos import validated_photo
# Socle sécurité : regex d'équipement, RBAC, timeouts (MCP 10s, global), quotas, audit, ContextVars
from maintidoc.security import (
    EQUIPMENT_ID, FAMILIES, MCP_SECONDS, PROCESS_SECONDS, QUESTION_LIMIT, ROLES, audit,
    authenticate, configured_timeout, consume_request, credential, emit_progress, remaining_budget,
    request_deadline, tool_actor, validate_draft,
)
# Contexte de traçabilité LangSmith (tags et métadonnées filtrées)
from maintidoc.tracing import agent_tracing_context


# Verrou sérialisant les appels à `resume_ticket()` : protège contre les double-clics UI ou
# requêtes concurrentes tentant de reprendre simultanément le même brouillon en attente.
RESUME_LOCK = Lock()


def equipment_id(question: str) -> str | None:
    """Extrait un identifiant d'équipement unique (ex. ``SIMATIC-S7-02``) depuis un texte.

    Retourne l'identifiant normalisé en majuscules uniquement s'il y a **exactement un**
    équipement distinct mentionné ; retourne ``None`` si aucun ou plusieurs équipements sont
    détectés (évite d'agir sur le mauvais équipement en cas d'ambiguïté).
    """
    matches = {match.group().upper() for match in EQUIPMENT_ID.finditer(question)}
    return next(iter(matches)) if len(matches) == 1 else None


def result(status: str, answer: str, **details) -> dict:
    """Construit l'enveloppe standard ``{"result": {...}}`` retournée par les nœuds LangGraph."""
    return {"result": {
        "status": status, "answer": answer, "citations": [], "uncertainties": [], **details
    }}


# Correspondance entre familles d'équipements et identifiants GMAO d'exemple pour guider
# l'utilisateur dans les messages de clarification sans divulguer d'équipements hors de son RBAC.
EQUIPMENT_BY_FAMILY = {
    "plc_automation": ("SIMATIC-S7-02",),
    "power_ups": ("APC-UPS-01",),
    "motor_drives": ("SINAMICS-G120-01",),
}


def allowed_equipments(actor) -> list[str]:
    """Retourne les identifiants d'équipements appartenant aux groupes RBAC de ``actor``."""
    return [
        eq_id
        for family, group in FAMILIES.items()
        if group in actor.groups
        for eq_id in EQUIPMENT_BY_FAMILY.get(family, ())
    ]


def missing_equipment(actor=None) -> dict:
    """Construit une demande de clarification listant uniquement les équipements autorisés pour ``actor``."""
    examples = ", ".join(allowed_equipments(actor)) if actor else "SIMATIC-S7-02"
    return result("needs_clarification", f"Indiquez un identifiant d’équipement ({examples or 'SIMATIC-S7-02'}).")


def equipment_id_from_context(context: list[dict[str, str]] | None) -> str | None:
    """Recherche le dernier identifiant d'équipement univoque mentionné dans ``session_context``."""
    for entry in reversed(context or ()):
        if identifier := equipment_id(str(entry.get("content", ""))):
            return identifier
    return None


def read_register(state, tool, fetch, field, label):
    """Exécute une lecture sécurisée du registre GMAO via MCP (historique ou tickets ouverts).

    Objectif :
        Factoriser le contrôle d'accès RBAC à deux niveaux, la résolution d'identifiant
        d'équipement, l'appel asynchrone MCP (``asyncio.run(fetch(identifier))``), la validation
        de structure de réponse et la journalisation d'audit.

    Paramètres :
        state (dict) : état LangGraph courant.
        tool (str) : nom de l'outil MCP (``get_equipment_history`` ou ``get_open_tickets``).
        fetch (Callable) : coroutine cliente MCP correspondante.
        field (str) : clé de sortie dans le résultat (``"history"`` ou ``"tickets"``).
        label (str) : préfixe de réponse lisible (ex. ``"Historique de"``).

    Retour :
        dict : enveloppe ``result`` au statut ``answered``, ``empty``, ``needs_clarification``,
        ``denied``, ``timeout`` ou ``mcp_error``.
    """
    t0 = perf_counter()
    actor = authenticate(credential.get())
    # Contrôle RBAC niveau 1 : vérifie que le rôle de l'utilisateur autorise la lecture du registre
    if not ROLES[actor.role][1]:
        audit(tool, actor, "denied")
        return result("denied", "Vous n’avez pas accès à ce registre.",
                      timings={"components": [{"component": f"MCP · Contrôle accès ({tool})", "duration_s": round(perf_counter() - t0, 3)}]})
    # Résolution de l'équipement dans la question courante, sinon dans le contexte de session récent
    identifier = equipment_id(state["question"]) or equipment_id_from_context(state.get("session_context"))
    if not identifier:
        return missing_equipment(actor)
    # Contrôle RBAC niveau 2 : vérifie l'autorisation spécifique de l'acteur sur CET équipement
    try:
        tool_actor(tool, identifier, credential.get())
    except PermissionError:
        return result("denied", "Vous n’avez pas accès à ce registre.",
                      timings={"components": [{"component": f"MCP · Contrôle accès ({tool})", "duration_s": round(perf_counter() - t0, 3)}]})
    t_mcp = perf_counter()
    emit_progress(f"Consultation du registre MCP ({identifier})")
    try:
        # Pont synchrone -> asynchrone vers le client MCP stdio (`check_mcp_history.py`)
        rows = asyncio.run(fetch(identifier))
        # Validation défensive du schéma retourné par le sous-processus serveur MCP
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError("Réponse MCP invalide")
    except TimeoutError:
        audit("mcp_read", actor, "timeout")
        return result("timeout", "Délai dépassé pendant la consultation du registre MCP.",
                      timings={"components": [{"component": f"MCP · {tool} ({identifier})", "duration_s": round(perf_counter() - t_mcp, 3)}]})
    except Exception:
        audit("mcp_read", actor, "error")
        return result("mcp_error", "Impossible de consulter le registre MCP.",
                      timings={"components": [{"component": f"MCP · {tool} ({identifier})", "duration_s": round(perf_counter() - t_mcp, 3)}]})
    return result(
        "answered" if rows else "empty",
        f"{label} {identifier}",
        timings={"components": [{"component": f"MCP · {tool} ({identifier})", "duration_s": round(perf_counter() - t_mcp, 3)}]},
        **{field: rows},
    )


def read_history(state):
    """Nœud MCP Agent : lit l'historique d'interventions GMAO d'un équipement."""
    return read_register(state, "get_equipment_history", fetch_history, "history", "Historique de")


def read_open_tickets(state):
    """Nœud MCP Agent : lit les tickets actuellement ouverts pour un équipement."""
    return read_register(state, "get_open_tickets", fetch_open_tickets, "tickets", "Tickets ouverts pour")


def _extract_natural_issue(question: str, identifier: str) -> str:
    """Extrait la description du problème depuis une demande de ticket en langage naturel.

    Objectif :
        Permettre au technicien de formuler naturellement sa demande (ex. : « Peux-tu créer un
        ticket pour SIMATIC-S7-02 car la LED ERROR clignote en rouge ») sans lui imposer de
        syntaxe technique rigide, tout en retirant les formules de politesse, l'identifiant
        d'équipement et les connecteurs d'amorce (« car », « motif : »).

    Paramètres :
        question (str) : message complet (éventuellement fusionné avec une clarification).
        identifier (str) : identifiant d'équipement déjà résolu à retirer du texte.

    Retour :
        str : description nettoyée du symptôme ou de l'incident (éventuellement vide).
    """
    text = " ".join(question.replace("\n", " ").split())
    # Si une clarification a été annexée ("...\nPrécision du technicien : ..."), conserve proprement les deux parties.
    # If clarification was appended ("...\nPrécision du technicien : ..."), keep both parts cleanly.
    text = re.sub(r"pr[ée]cision du technicien\s*:\s*", " ", text, flags=re.IGNORECASE)
    # Supprime les occurrences de l'identifiant d'équipement et la locution initiale d'ouverture de ticket.
    # Remove equipment ID occurrences and leading ticket-creation phrases.
    text = re.sub(re.escape(identifier), " ", text, flags=re.IGNORECASE)
    text = re.sub(
        r"^(?:(?:peux[- ]tu|pouvez[- ]vous|je veux|je souhaite|merci de|svp|please|can you|could you)\s+)*"
        r"(?:cr[ée]+(?:r|z)?|ouvrir|open|create)\s+(?:un|a|new)?\s*ticket\b"
        r"(?:\s+(?:de\s+maintenance|d'intervention|incident))?"
        r"(?:\s+(?:pour|sur|for|on|concernant|about|de|du|de la|de l'))*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"^[\s:;,\-–—.|]+", "", text)
    text = re.sub(r"^(?:car|parce que|because|motif|probl[èe]me|issue)\s*[:\-]?\s*", "", text, flags=re.IGNORECASE)
    text = " ".join(text.split()).strip(" .")
    return text


def _build_natural_draft(identifier: str, issue: str) -> dict[str, str]:
    """Construit un brouillon de ticket structuré (``equipment_id``, ``title``, ``description``).

    Objectif :
        Assainir la chaîne issue du langage naturel (suppression des caractères de contrôle ASCII
        ``< 32``), synthétiser un titre court (<= 80 caractères tirés de la première proposition,
        tronqué proprement sur un mot entier avec ``...`` si plus long) et borner les champs aux
        limites attendues par ``validate_draft()`` (120 car. pour le titre, 1500 pour la description).
    """
    # Assainissement : remplace les caractères de contrôle non imprimables par des espaces
    clean = "".join(ch if ord(ch) >= 32 else " " for ch in issue).strip()
    clean = " ".join(clean.split())
    if not clean:
        return {}
    sentence = clean[0].upper() + clean[1:]
    # Extrait un titre concis à partir de la première proposition, et garde tout le détail en description.
    # Pick a crisp short title from the first clause, keep full detail in description.
    first_clause = re.split(r"[.;!?—\n]+", sentence, maxsplit=1)[0].strip()
    title = first_clause if len(first_clause) <= 80 else first_clause[:77].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."
    description = sentence if sentence.endswith((".", "!", "?")) else f"{sentence}."
    return {
        "equipment_id": identifier,
        "title": title[:120],
        "description": description[:1500],
    }


def prepare_ticket(state: dict) -> dict:
    """Nœud 1 du flux d'écriture MCP : parse, valide et autorise le brouillon de ticket avant HITL.

    Objectif :
        Construire un brouillon ``ticket_draft`` propre (soit depuis le format explicite
        ``EQ | titre | description``, soit par parsing du langage naturel), valider son schéma
        (``validate_draft``) et vérifier le droit RBAC ``create_ticket`` *avant* même de solliciter
        une validation humaine.

    Paramètres :
        state (dict) : état contenant ``question`` et optionnellement ``session_context``.

    Retour :
        dict : ``{"ticket_draft": draft}`` (qui enchaîne vers ``approve_ticket``) ou ``result``
        terminal (``needs_clarification``, ``invalid_input`` ou ``denied``).
    """
    emit_progress("Préparation du brouillon de ticket MCP")
    question = state["question"]
    actor = authenticate(credential.get())
    if "|" in question:
        # Mode structuré explicite : "SIMATIC-S7-02 | Titre court | Description détaillée"
        parts = [part.strip() for part in question.split("|", 2)]
        identifier = equipment_id(parts[0])
        if not identifier or len(parts) != 3:
            examples = ", ".join(allowed_equipments(actor)) or "SIMATIC-S7-02"
            return result(
                "needs_clarification",
                f"Précisez l'équipement ({examples}) et le problème constaté pour préparer le brouillon du ticket.",
            )
        draft = {"equipment_id": identifier, "title": parts[1], "description": parts[2]}
    else:
        # Mode langage naturel libre : résolution d'équipement + extraction du problème
        identifier = equipment_id(question) or equipment_id_from_context(state.get("session_context"))
        if not identifier:
            examples = ", ".join(allowed_equipments(actor)) or "SIMATIC-S7-02"
            return result(
                "needs_clarification",
                f"Pour quel équipement souhaitez-vous créer ce ticket ({examples}) ?",
            )
        issue = _extract_natural_issue(question, identifier)
        draft = _build_natural_draft(identifier, issue)
        if not draft:
            return result(
                "needs_clarification",
                f"Quel problème ou symptôme constatez-vous sur {identifier} afin que je rédige le brouillon du ticket ?",
            )
    # Validation de forme et contrôle RBAC précoce : un rôle sans droit d'écriture (ex. lecteur)
    # est bloqué ici sans jamais atteindre le point d'interruption Human-in-the-Loop.
    try:
        validate_draft(**draft)
        tool_actor("create_ticket", draft["equipment_id"], credential.get())
    except ValueError as error:
        return result("invalid_input", str(error))
    except PermissionError:
        return result("denied", "Vous n’avez pas la permission de créer ce ticket.")
    return {"ticket_draft": draft}


async def submit_approved_ticket(draft: dict, token: str) -> dict:
    """Soumet un ticket approuvé au serveur MCP avec une unique réessai idempotent sur erreur réseau/IPC.

    Justification de sûreté (idempotence) :
        Si le transport ``stdio`` échoue en cours d'appel (``OSError``, ``RuntimeError``,
        ``ExceptionGroup``), on réessaie au plus une fois **avec exactement le même jeton
        d'approbation** ``token`` (jamais une nouvelle opération). Grâce à la clé d'idempotence
        liée à ``token`` côté ``maintidoc.mcp_server``, le ticket sera créé au plus une fois
        (retournant ``status="already_created"`` si la première tentative avait déjà réussi).
    """
    try:
        return await submit_ticket(draft, token)
    except (OSError, RuntimeError, ExceptionGroup):
        left = remaining_budget(MCP_SECONDS)
        if left is not None and left < 1:
            raise
        return await submit_ticket(draft, token)


def approve_ticket(state: dict, config: RunnableConfig) -> dict:
    """Nœud 2 du flux d'écriture MCP : barrière Human-in-the-Loop (``interrupt``) et création MCP.

    Objectif :
        Garantir qu'aucune action d'écriture dans la GMAO ne peut être exécutée de manière autonome
        par un agent : l'exécution est impérativement suspendue via ``interrupt({"draft": draft})``
        jusqu'à la réception d'un ``Command(resume=True)`` issu d'une validation humaine explicite.

    Étapes :
        1. ``decision = interrupt({"draft": draft})`` met le graphe en pause dans ``InMemorySaver``.
        2. À la reprise, re-authentifie l'acteur ; si ``decision is not True``, journalise le refus
           et retourne ``ticket_rejected`` sans jamais contacter le serveur MCP.
        3. Si approuvé, émet un jeton cryptographique signé ``issue_approval(draft, cred, thread_id)``
           qui lie l'approbation au contenu exact du brouillon et à ce thread.
        4. Appelle ``submit_approved_ticket(draft, token)`` et valide par regex stricte le format
           de l'identifiant retourné (``TKT-[0-9a-f]{32}``).

    Paramètres :
        state (dict) : état contenant ``ticket_draft``.
        config (RunnableConfig) : configuration LangGraph contenant ``configurable.thread_id``.

    Retour :
        dict : résultat ``created``, ``already_created``, ``ticket_rejected``, ``ticket_blocked``,
        ``denied`` ou ``mcp_error``.
    """
    draft = state["ticket_draft"]
    # Point de suspension Human-in-the-Loop LangGraph : l'état est figé dans InMemorySaver et
    # retourné à l'appelant sous `output["__interrupt__"]` en attendant la confirmation humaine.
    decision = interrupt({"draft": draft})
    t0 = perf_counter()
    actor = authenticate(credential.get())
    # Toute valeur autre que le booléen strict `True` entraîne le refus (principe fail-closed)
    if decision is not True:
        audit("ticket_approval", actor, "refused")
        return result("ticket_rejected", "Brouillon refusé. Aucun ticket créé.",
                      timings={"components": [{"component": "MCP · Refus du brouillon", "duration_s": round(perf_counter() - t0, 3)}]})
    try:
        # Jeton d'approbation cryptographique liant draft + identité + thread_id (anti-rejeu)
        token = issue_approval(draft, credential.get(), config["configurable"]["thread_id"])
        reply = asyncio.run(submit_approved_ticket(draft, token))
        elapsed = round(perf_counter() - t0, 3)
        status = reply["status"]
        if status in {"created", "already_created"}:
            identifier = reply["ticket_id"]
            # Validation stricte du format de ticket_id retourné par le serveur MCP
            if not re.fullmatch(r"TKT-[0-9a-f]{32}", identifier):
                raise ValueError("Réponse MCP invalide")
            return result(status, f"Ticket ouvert · {identifier}", ticket_id=identifier,
                          timings={"components": [{"component": "MCP · Création ticket (create_ticket)", "duration_s": elapsed}]})
        if status == "blocked":
            return result("ticket_blocked", "Le serveur a refusé cette approbation.",
                          timings={"components": [{"component": "MCP · Création ticket (create_ticket)", "duration_s": elapsed}]})
        raise ValueError("Réponse MCP invalide")
    except PermissionError:
        return result("denied", "Vous n’avez pas la permission de créer ce ticket.")
    except Exception:
        audit("mcp_create", actor, "error")
        return result("mcp_error", "Création non confirmée. Consultez les tickets ouverts avant de soumettre à nouveau.",
                      timings={"components": [{"component": "MCP · Création ticket (create_ticket)", "duration_s": round(perf_counter() - t0, 3)}]})


def after_draft(state: dict) -> str:
    """Arête conditionnelle après ``prepare_ticket`` : passe à ``approve_ticket`` uniquement si un brouillon valide existe."""
    return "approve_ticket" if state.get("ticket_draft") else END


def build_mcp_agent(state_schema):
    """Construit et compile le sous-graphe **MCP Agent** (lectures GMAO + création HITL).

    Topologie du sous-graphe :
        - Point d'entrée conditionnel (``select_route``) vers ``read_history``,
          ``read_open_tickets`` ou ``prepare_ticket``.
        - ``read_history`` et ``read_open_tickets`` terminent directement sur ``END``.
        - ``prepare_ticket`` passe vers ``approve_ticket`` (barrière ``interrupt``) si un
          brouillon est prêt, sinon vers ``END`` (clarification / refus).
    """
    sub = StateGraph(state_schema)
    sub.add_node("read_history", read_history)
    sub.add_node("read_open_tickets", read_open_tickets)
    sub.add_node("prepare_ticket", prepare_ticket)
    sub.add_node("approve_ticket", approve_ticket)
    sub.set_conditional_entry_point(select_route, ["read_history", "read_open_tickets", "prepare_ticket"])
    for node in ("read_history", "read_open_tickets", "approve_ticket"):
        sub.add_edge(node, END)
    sub.add_conditional_edges("prepare_ticket", after_draft, ["approve_ticket", END])
    return sub.compile()


def start_request(app, question: str, photo: bytes | None = None, *, token: str,
                  provider: str = "ollama", clip_provider: str = "local",
                  bge_provider: str = "local", reranker_provider: str = "local",
                  chat_history: list[dict[str, str]] | None = None,
                  session_context: list[dict[str, str]] | None = None) -> tuple[dict, dict]:
    """Point d'entrée gouverné unique pour soumettre une requête utilisateur au graphe MaintiDoc.

    Objectif :
        Appliquer toutes les barrières de sécurité, quotas, budgets temporels, validations
        d'entrée/photo, isolation d'historique et traçabilité avant d'invoquer ``app.invoke()``.

    Étapes clés :
        1. Calcul du budget temps global (``deadline`` monotone = timeout configuré - 2 s).
        2. Authentification (``authenticate``), validation de longueur (``1..QUESTION_LIMIT``) et
           validation stricte des fournisseurs (LLM, CLIP, BGE-M3, Reranker).
        3. Consommation du quota de requêtes de l'acteur (``consume_request``) et audit.
        4. Création d'un ``thread_id`` unique et d'une ``approval_deadline`` de **300 secondes**
           pour une éventuelle approbation de ticket.
        5. Validation/normalisation de la photo uniquement si la route effectue une recherche
           documentaire (évite un travail inutile ou une exposition sur une route MCP/Triage).
        6. Isolation des historiques : ``session_context`` borné aux 6 derniers tours, et
           ``chat_history`` (borné à 4 tours) transmis *uniquement* si la route passe par le Triage.
        7. Propagation sécurisée du jeton et de la deadline par ``ContextVar`` (jamais stockés
           dans l'état sérialisé du checkpointer !), avec remise à zéro garantie en ``finally``.
        8. Hygiène du checkpointer : supprime immédiatement le thread si aucune interruption HITL
           n'est en attente (ou en cas d'exception), pour éviter toute fuite mémoire/données.

    Paramètres :
        app : graphe LangGraph compilé (``agent_graph.app``).
        question (str) : requête utilisateur.
        photo (bytes | None) : octets bruts d'une photo terrain optionnelle.
        token (str) : jeton secret d'authentification utilisateur.
        provider, clip_provider, bge_provider, reranker_provider (str) : sélections de modèles.
        chat_history : historique conversationnel isolé pour le Triage Agent.
        session_context : mémoire courte de session (résolution d'équipement/famille).

    Retour :
        tuple[dict, dict] : ``(output, config)`` où ``output`` contient soit ``result`` soit
        ``__interrupt__`` (si un brouillon de ticket attend l'approbation humaine), et ``config``
        permet de reprendre le thread via ``resume_ticket()``.

    Exceptions possibles :
        - ``PermissionError`` : jeton invalide.
        - ``ValueError`` : question vide/trop longue, fournisseur inconnu, photo invalide ou quota atteint.
    """
    t_start = perf_counter()
    timeout_s = configured_timeout()
    deadline = monotonic() + max(1.0, timeout_s - 2) if timeout_s is not None else None
    actor = authenticate(token)
    if not isinstance(question, str) or not question.strip() or len(question) > QUESTION_LIMIT:
        raise ValueError("Saisissez une question de 1 à 3 000 caractères.")
    if provider not in LOCAL_DOCUMENT_MODELS and provider not in {"groq", "groq_qwen", "azure"}:
        raise ValueError("Modèle de synthèse inconnu.")
    if clip_provider not in CLIP_PROVIDERS:
        raise ValueError("Fournisseur CLIP inconnu.")
    if bge_provider not in BGE_PROVIDERS:
        raise ValueError("Fournisseur BGE-M3 inconnu.")
    if reranker_provider not in RERANKER_PROVIDERS:
        raise ValueError("Fournisseur Reranker inconnu.")
    # Contrôle de débit/quota anti-abus par utilisateur puis trace d'audit d'entrée
    consume_request(actor)
    audit("request", actor)
    # thread_id aléatoire par requête + expiration stricte de 300 s (5 min) pour tout brouillon HITL
    config = {"configurable": {"thread_id": uuid4().hex, "approval_deadline": monotonic() + 300}}
    request = {"question": question.strip(), "owner": actor.name, "provider": provider,
               "clip_provider": clip_provider, "bge_provider": bge_provider,
               "reranker_provider": reranker_provider}
    if session_context:
        request["session_context"] = session_context[-6:]
    route = select_route({**request, "user_photo": photo is not None})
    route_labels = {
        "welcome": "Analyse conversationnelle (Triage Agent)",
        "check_scope": "Orchestrateur → Recherche documentaire (RAG Agent)",
        "read_history": "Orchestrateur → Consultation historique (MCP Agent)",
        "read_open_tickets": "Orchestrateur → Lecture tickets ouverts (MCP Agent)",
        "prepare_ticket": "Orchestrateur → Préparation ticket (MCP Agent)",
    }
    emit_progress(route_labels.get(route, "Routage multi-agents (Orchestrator)"))
    pre_timings: list[dict] = []
    # Validation sécurisée de la photo (format, taille, pixels, suppression EXIF) si utile au RAG
    if photo is not None and uses_document_search(question, route):
        emit_progress("Validation et préparation de la photo")
        t_photo = perf_counter()
        request["user_photo"] = validated_photo(photo)
        pre_timings.append({"component": "Photo · Validation & normalisation", "duration_s": round(perf_counter() - t_photo, 3)})
    # Isolation de l'historique conversationnel : uniquement fourni si la requête passe par le Triage
    if chat_history and uses_triage(request, route):
        request["chat_history"] = chat_history[-4:]
    # ContextVars : les secrets (`token`) et le budget temps circulent hors de l'état LangGraph
    # afin de ne jamais être persistés dans le checkpointer ni exposés dans les traces.
    handle = credential.set(token)
    budget = request_deadline.set(deadline)
    trace_meta = {
        "actor": actor.name,
        "role": actor.role,
        "provider": provider,
        "bge_provider": bge_provider,
        "clip_provider": clip_provider,
        "reranker_provider": reranker_provider,
        "route": route,
        "has_photo": photo is not None,
    }
    try:
        with agent_tracing_context(tags=["simandoc", provider, route], metadata=trace_meta):
            output = app.invoke(request, config={**config, "run_name": "simandoc_request"})
        status = "pending_approval" if output.get("__interrupt__") else output["result"]["status"]
        audit("request_completed", actor, status)
    except Exception:
        # Nettoie le thread checkpointer en cas d'erreur pour ne laisser aucun état orphelin
        app.checkpointer.delete_thread(config["configurable"]["thread_id"])
        raise
    finally:
        # Restaure toujours les ContextVars pour éviter toute fuite entre requêtes dans un même thread
        request_deadline.reset(budget)
        credential.reset(handle)
    # Si le graphe n'est pas suspendu sur une approbation humaine, on purge aussitôt le checkpointer
    if not output.get("__interrupt__"):
        app.checkpointer.delete_thread(config["configurable"]["thread_id"])
        res = output.get("result")
        if isinstance(res, dict):
            existing = res.get("timings") if isinstance(res.get("timings"), dict) else {}
            components = [*pre_timings, *list(existing.get("components") or [])]
            res["timings"] = {"total_s": round(perf_counter() - t_start, 3), "components": components}
    return output, config


def resume_ticket(app, config: dict, draft: dict, approved: bool, *, token: str) -> dict:
    """Reprend un graphe suspendu sur ``interrupt()`` après décision humaine (approuver / refuser).

    Objectif :
        Ouvrir un nouveau budget temps pour la phase post-décision (le temps de réflexion humaine
        ne pénalise pas le budget technique), acquérir ``RESUME_LOCK`` pour éviter toute condition
        de concurrence (double-clic), et déléguer les vérifications de sécurité à ``_resume_ticket()``.

    Paramètres :
        app : graphe LangGraph compilé.
        config (dict) : configuration retournée par ``start_request()`` (porte ``thread_id`` et
            ``approval_deadline``).
        draft (dict) : brouillon tel qu'affiché et confirmé par l'utilisateur.
        approved (bool) : ``True`` pour créer le ticket, ``False`` pour annuler.
        token (str) : jeton de l'utilisateur effectuant la confirmation.

    Retour :
        dict : résultat final de création ou de refus enrichi des ``timings``.
    """
    # Le temps d'attente humain n'est pas décompté du budget d'exécution automatique.
    # Human waiting time is not part of the automatic processing budget.
    t_start = perf_counter()
    timeout_s = configured_timeout()
    deadline = monotonic() + max(1.0, timeout_s - 2) if timeout_s is not None else None
    budget = request_deadline.set(deadline)
    try:
        lock_timeout = remaining_budget(PROCESS_SECONDS)
        acquired = RESUME_LOCK.acquire() if lock_timeout is None else RESUME_LOCK.acquire(timeout=lock_timeout)
        if not acquired:
            raise ValueError("Validation occupée. Réessayez sur le même brouillon.")
        try:
            reply = _resume_ticket(app, config, draft, approved, token)
            if isinstance(reply, dict):
                existing = reply.get("timings") if isinstance(reply.get("timings"), dict) else {}
                reply["timings"] = {
                    "total_s": round(perf_counter() - t_start, 3),
                    "components": list(existing.get("components") or []),
                }
            return reply
        finally:
            RESUME_LOCK.release()
    finally:
        request_deadline.reset(budget)


def _resume_ticket(app, config, draft, approved, token):
    """Vérifie les invariants de sécurité HITL avant de reprendre le graphe via ``Command(resume=...)``.

    Contrôles de sécurité effectués avant reprise :
        1. **Propriété du thread** : seul l'utilisateur ``owner`` ayant initié le brouillon peut
           l'approuver ou le refuser (empêche le détournement de session / IDOR sur ``thread_id``).
        2. **Intégrité du brouillon (anti-tampering)** : le ``draft`` reçu doit être strictement
           identique au ``ticket_draft`` enregistré dans le snapshot du checkpointer (y compris au
           niveau du sous-graphe MCP via ``subgraphs=True``).
        3. **Idempotence** : si le graphe a déjà terminé (``not snapshot.next``), revérifie le droit
           ``create_ticket`` et renvoie le résultat existant sans recréer de ticket.
        4. **Expiration** : rejette tout brouillon ayant dépassé ``approval_deadline`` (300 s) et
           purge son thread.
    """
    actor = authenticate(token)
    snapshot = app.get_state(config, subgraphs=True)
    # 1. Contrôle d'identité du propriétaire du thread suspendu
    if snapshot.values.get("owner") != actor.name:
        audit("ticket_resume", actor, "denied")
        raise PermissionError("Accès au brouillon refusé.")
    # 2. Lecture du brouillon stocké (racine ou sous-graphe MCP) et comparaison stricte anti-altération
    stored_draft = snapshot.values.get("ticket_draft")
    if not stored_draft:
        stored_draft = next(
            (task.state.values.get("ticket_draft")
             for task in snapshot.tasks if task.state and task.state.values.get("ticket_draft")),
            None,
        )
    if stored_draft != draft:
        raise ValueError("Brouillon modifié. Soumettez-le pour une nouvelle approbation.")
    # 3. Reprise idempotente si le thread a déjà été résolu précédemment
    if not snapshot.next:
        tool_actor("create_ticket", draft["equipment_id"], token)
        return snapshot.values["result"]
    # 4. Vérification de l'expiration temporelle de la demande d'approbation (5 min max)
    if config["configurable"]["approval_deadline"] <= monotonic():
        app.checkpointer.delete_thread(config["configurable"]["thread_id"])
        audit("ticket_approval", actor, "expired")
        raise ValueError("Brouillon expiré. Commencez une nouvelle demande.")
    handle = credential.set(token)
    try:
        with agent_tracing_context(
            tags=["simandoc", "ticket_resume", "approved" if approved else "refused"],
            metadata={"actor": actor.name, "role": actor.role, "equipment_id": draft.get("equipment_id")},
        ):
            # Reprise native LangGraph exactement au retour de `interrupt()` dans `approve_ticket`
            return app.invoke(
                Command(resume=approved is True),
                config={**config, "run_name": "simandoc_ticket_resume"},
            )["result"]
    finally:
        credential.reset(handle)


def ask_from_terminal(app, question: str, *, token: str, chat_history=None) -> dict:
    """Adaptateur CLI de ``start_request`` + ``resume_ticket`` pour l'approbation interactive au terminal.

    Affiche le brouillon JSON lorsque le graphe s'interrompt sur ``__interrupt__``, demande une
    confirmation explicite ``[oui/non]`` sur ``stdin``, puis purge le thread checkpointer en
    ``finally`` quelle que soit l'issue.
    """
    output, config = start_request(app, question, token=token, chat_history=chat_history)
    pending = output.get("__interrupt__", ())
    if pending:
        draft = pending[0].value["draft"]
        print(json.dumps(draft, ensure_ascii=False, indent=2))
        approved = input("Créer ce ticket ? [oui/non] ").strip().casefold() == "oui"
        try:
            return resume_ticket(app, config, draft, approved, token=token)
        finally:
            app.checkpointer.delete_thread(config["configurable"]["thread_id"])
    return output["result"]
