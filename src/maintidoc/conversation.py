"""Routage d'intentions, triage conversationnel structuré et gestion de la fenêtre de contexte.

Rôle dans MaintiDoc/SIMANDOC :
    Cerveau du Triage Agent et de l'aiguillage d'intentions (statut : actif cœur). Décide si une
    requête doit être traitée en conversation pure, via le catalogue des manuels, par l'horloge
    locale, par le pipeline RAG multimodal ou par les outils MCP (historique, tickets ouverts,
    création de ticket avec approbation humaine).

Position dans l'architecture et la feuille de route :
    - Étape 4 : implémente la logique du Triage Agent, la fusion des précisions de clarification
      (`merge_clarification`), l'isolation stricte du contexte conversationnel (`recent_dialogue`)
      et le suivi de contexte court multi-tours (`recent_session_context`).
    - Étape 5 & 7 : supporte de façon transparente les fournisseurs locaux (Ollama) et cloud
      optionnels (Groq, Groq Qwen, Azure OpenAI) tout en respectant le budget temps partagé.

Fichiers appelants :
    - `scripts/agent_graph.py` (routage et appels de triage du graphe LangGraph)
    - `scripts/mcp_workflow.py` (`select_route`, `uses_document_search`, `uses_triage`)
    - `scripts/app_streamlit.py`, `scripts/web_api.py`, `scripts/telegram_bot.py`,
      `scripts/whatsapp_bot.py` (`merge_clarification`, `recent_dialogue`, `recent_session_context`,
      `social_intent`)
    - `scripts/api.py` (`select_route`), `tests/test_policy.py`, `tests/test_workflows.py`

Dépendances :
    - Internes : `maintidoc` (`LOCAL_DOCUMENT_MODELS`, `OLLAMA_MODEL`, `ollama_url`,
      `azure_backend`, `groq_backend`), `maintidoc.prompts` (`TRIAGE_SYSTEM`),
      `maintidoc.security` (`remaining_budget`, `time_left`), `maintidoc.tracing` (`safe_trace_inputs`).
    - Externes : `pydantic` (validation JSON stricte de `TriageDecision`), `langsmith` (`@traceable`),
      `ollama.AsyncClient` et `httpx` (imports paresseux dans `local_chat`/`ask_triage`).
    - Bibliothèque standard : `asyncio`, `re`, `datetime`, `typing.Literal`.

Principales fonctionnalités :
    - Routage déterministe par règles (`select_route`, `social_intent`, `led_clarification`)
      qui évite de laisser le LLM choisir les outils MCP (sécurité anti-injection).
    - Appel unique de triage contraint par schéma JSON Pydantic (`ask_triage`, max 20 s).
    - Gestion sécurisée de la fenêtre de contexte :
      * `recent_dialogue` : au plus 2 échanges purement conversationnels (jamais de RAG ni MCP).
      * `recent_session_context` : au plus 3 échanges compacts (résumés courts <= 360 chars) pour
        résoudre les questions de suivi (anaphores) sans réinjecter de contenus bruts non fiables.
    - Réponses d'erreur bilingues FR/EN sans jamais exposer les détails internes du serveur.

Moment d'intervention dans le cycle de vie :
    Tout au début du cycle d'une requête (pré-routage avant le graphe, puis nœud Triage Agent),
    avant toute recherche vectorielle Qdrant ou appel au serveur MCP.
"""
# Exécution asynchrone bornée par `asyncio.timeout` pour le client Ollama `AsyncClient`.
import asyncio
# Expressions régulières de détection d'intentions (salutations, horloge, catalogue, tickets, termes techniques).
import re
# Lecture de l'heure et de la date locales du poste hébergeant MaintiDoc sans appeler de LLM.
from datetime import datetime
from typing import Literal

# Décorateur de traçabilité LangSmith (actif uniquement si LANGSMITH_TRACING est activé).
from langsmith import traceable
# Validation stricte du JSON renvoyé par le modèle de triage (extra="forbid", strict=True).
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from maintidoc import LOCAL_DOCUMENT_MODELS, OLLAMA_MODEL, azure_backend, groq_backend, ollama_url
from maintidoc.prompts import TRIAGE_SYSTEM
from maintidoc.security import remaining_budget, time_left
from maintidoc.tracing import safe_trace_inputs

# Salutations reconnues en français et en anglais (utilisées seules ou en préfixe d'une demande).
GREETINGS = ("hello", "hi", "hey", "bonjour", "bonjours", "salut", "bonsoir")
# Séparateur injecté lorsqu'un technicien répond à une demande de clarification (`merge_clarification`).
CLARIFICATION_PREFIX = "\nPrécision du technicien : "
# Préfixes conversationnels d'acquiescement retirés avant d'analyser une intention courte (ex. "Okay, what time...").
FOLLOW_UP_PREFIX = re.compile(r"^(?:ok(?:ay)?|alright|sure|d'accord)[,!.:\s]+")
# Détection déterministe des demandes d'heure locale (traitées directement via `datetime`, zéro appel LLM).
CLOCK_TIME_QUERY = re.compile(
    r"(?:what(?:'s| is)? (?:the )?(?:current |local )?time(?: is it)?|"
    r"(?:tell me )?(?:the )?(?:current |local )?time|quelle heure(?: est[- ]il| il est)?|"
    r"il est quelle heure|(?:quelle est )?l'heure(?: locale)?)"
    r"(?: (?:now|today|please|actuellement))?"
)
# Détection déterministe des demandes de date du jour (évite les hallucinations de date des LLM).
CLOCK_DATE_QUERY = re.compile(
    r"(?:what(?:'s| is)? (?:the |today's )?date(?: is it)?|what day is it|today's date|"
    r"(?:la |quelle est la )?date(?: d'aujourd'hui)?|quel jour sommes[- ]nous|on est quel jour)"
    r"(?: (?:today|now|please))?"
)
# Lexique technique industriel : toute question contenant l'un de ces termes court-circuite le triage
# conversationnel et part directement sur la route documentaire RAG (gain de latence et de fiabilité).
TECHNICAL_TERMS = re.compile(
    r"\b(?:simatic|sinamics|siemens|s7|g120|apc|ups|plc|cpu|profinet|leds?|voyants?|"
    r"automates?|onduleurs?|variateurs?|[ée]quipements?|pannes?|alarmes?|alarms?|faults?|erreurs?|errors?|"
    r"diagnostic|diagnostics|sch[ée]mas?|diagrams?|proc[ée]dures?|c[âa]blage|wiring)\b",
    re.IGNORECASE,
)


class TriageDecision(BaseModel):
    """Schéma Pydantic strict imposé à la sortie structurée du Triage Agent.

    Contraintes sécurité :
        - `extra="forbid"` et `strict=True` : rejette tout champ inattendu (ex. tentative d'appel
          d'outil inventé par prompt injection) et exige les types exacts.
        - `kind` : restreint aux trois routes sûres (`conversation`, `catalog`, `search`).
        - `answer` : plafonné à 480 caractères (réponses courtes uniquement ; les réponses techniques
          doivent venir du pipeline RAG sourcé).
        - `_model` : attribut privé mémorisant le modèle effectivement utilisé pour l'affichage/traçage.
    """
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["conversation", "catalog", "search"]
    answer: str = Field(max_length=480)
    _model: str = PrivateAttr(default=OLLAMA_MODEL)


class ChatUnavailable(RuntimeError):
    """Exception contrôlée transportant un code de raison sûr plutôt que la sortie brute du serveur LLM.

    Objectif sécurité :
        Éviter d'afficher à l'utilisateur des traces internes, des adresses IP locales ou des
        erreurs réseau brutes : seule la clé `reason` (`timeout`, `offline`, `model_missing`,
        `invalid_response`, `not_configured`, `server_error`) est traduite par `conversation_unavailable`.
    """

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


# Motif sur requête complète (`fullmatch`) pour les demandes de catalogue des manuels :
# garantit qu'une question technique mentionnant "dans le manuel" reste bien dirigée vers le RAG.
CATALOG_REQUEST = re.compile(
    r"(?:(?:donne[rz]?(?: moi)?|montre[rz]?(?: moi)?|affiche[rz]?|liste[rz]?|voir|quels?(?: sont)?) )?"
    r"(?:(?:la )?liste (?:des|de vos) |(?:les|vos|tes) )?"
    r"(?:manuels?|manuelles?|documents?)"
    r"(?: (?:disponibles?|(?:sont )?index[ée]e?s?|que (?:vous|tu) (?:index(?:er|ez|es?)|(?:avez|as) index[ée]e?s?)"
    r"|avez vous|as tu|puis je consulter))?"
)


def led_clarification(question: str) -> str | None:
    """Demande les précisions manquantes lorsqu'un technicien signale un symptôme de LED trop vague.

    Objectif :
        Les familles Siemens S7-1500 comportent plusieurs modèles de CPU et plusieurs voyants
        (`ERROR`, `RUN/STOP`, `MAINT`) aux significations distinctes. Demander immédiatement le
        modèle exact et le libellé évite une recherche RAG ambiguë ou une réponse erronée.

    Paramètres :
        question (str) : message utilisateur en clair.

    Retour :
        str | None : question de clarification ciblée, ou `None` si la demande est déjà assez précise
        (ou ne concerne pas un symptôme LED court).

    Appelants :
        `scripts/agent_graph.py`, `tests/test_policy.py`.
    """
    text = question.casefold()
    if re.fullmatch(r"\s*(?:simatic\s+)?s7[\s-]*1500(?:\s+(?:with|avec)\s+profinet)?[.!?\s]*", text):
        return "Quelle est ta question sur le S7-1500 avec PROFINET ? Si elle concerne un voyant, précise son libellé."
    if not re.search(r"^\s*(?:led|voyant)\b", text):
        return None
    if not re.search(r"\b(?:red|rouge|clignote|flashing|blinking|allumé)\b", text):
        return None
    # "S7-1500" désigne la gamme complète, pas un modèle précis de CPU (ex. 1516-3 PN/DP) :
    # on le retire temporairement pour vérifier la présence d'une référence CPU 15xx spécifique.
    model_text = re.sub(r"\bs7[\s-]*1500\b", "", text)
    has_model = re.search(r"\b15\d{2}(?:[a-z]|-\d+[a-z]?)?\b", model_text)
    has_label = re.search(r"\b(?:error|run(?:/stop)?|stop|maint)\b", text)
    if not has_model and re.search(r"\bs7[\s-]*1500\b", text):
        return ("Merci, j’ai noté S7-1500. Quel est le modèle exact inscrit sur la CPU "
                "(par exemple 1516-3 PN/DP) et quel libellé vois-tu près du voyant "
                "(ERROR, RUN/STOP ou MAINT) ?"
                if not has_label else
                "Merci, j’ai noté S7-1500 et le libellé du voyant. Quel est le modèle exact inscrit sur la CPU ?")
    missing = []
    if not has_model:
        missing.append("le modèle exact de la CPU")
    if not has_label:
        missing.append("le libellé du voyant (ERROR, RUN/STOP ou MAINT)")
    if missing:
        return f"Pour identifier le voyant, peux-tu préciser {' et '.join(missing)} ?"
    return None


def social_intent(question: str) -> str | None:
    """Identifie de manière déterministe les intentions conversationnelles, d'horloge ou de catalogue.

    Paramètres :
        question (str) : message utilisateur brut.

    Retour :
        str | None : l'une des valeurs `welcome`, `time`, `date`, `check_in`, `thanks`, `help`,
        `catalog`, ou `None` si la requête sort de ces cas rapides.

    Appelants :
        `select_route()`, `merge_clarification()`, `scripts/agent_graph.py`, interfaces Web/bots.
    """
    # Uniformise casse, apostrophes typographiques, ponctuation de bord et espaces multiples.
    normalized = " ".join(question.casefold().replace("’", "'").strip(" \t\n!?.").split())
    if normalized in GREETINGS:
        return "welcome"
    # Retire une éventuelle salutation + marqueur d'acquiescement en tête ("Bonjour, ok, quelle heure...").
    stripped = re.sub(rf"^(?:{'|'.join(GREETINGS)})[,!\s]+", "", normalized)
    stripped = FOLLOW_UP_PREFIX.sub("", stripped)
    if CLOCK_TIME_QUERY.fullmatch(stripped):
        return "time"
    if CLOCK_DATE_QUERY.fullmatch(stripped):
        return "date"
    if re.fullmatch(
        r"how (?:are you(?: doing)?|is it going)(?: today)?|how['’]s it going|"
        r"comment (?:vas[- ]tu|allez[- ]vous|va tu|ça va)|ça va(?: bien)?",
        stripped,
    ):
        return "check_in"
    if stripped in {"merci", "merci beaucoup", "thanks", "thank you"}:
        return "thanks"
    if stripped in {
        "aide", "help", "que peux-tu faire", "comment ça marche",
        "who are you", "qui es-tu", "qui es tu", "what can you do",
    }:
        return "help"
    catalog_text = stripped.replace("-", " ")
    if CATALOG_REQUEST.fullmatch(catalog_text) or catalog_text in {
        "manuals", "list manuals", "list indexed manuals", "what manuals are indexed", "what manuals do you have",
    }:
        return "catalog"
    return None


def select_route(state: dict) -> str:
    """Routeur déterministe principal orientant la requête vers le bon nœud du graphe LangGraph.

    Routes possibles :
        - `welcome` : salutation, aide, horloge ou catalogue (sans photo jointe).
        - `prepare_ticket` : création de ticket (déclenchera le workflow HITL avec `interrupt()`).
        - `read_open_tickets` : consultation MCP des tickets ouverts.
        - `read_history` : consultation MCP de l'historique d'interventions.
        - `check_scope` : parcours documentaire RAG (et éventuellement triage LLM si ambigu).

    Justification sécurité :
        Le choix d'accéder aux outils MCP dépend exclusivement du texte de l'utilisateur analysé
        par code déterministe — jamais d'une décision du LLM ou d'un texte extrait d'un PDF.

    Paramètres :
        state (dict) : état courant du graphe contenant au moins `question` et optionnellement `user_photo`.

    Retour :
        str : nom du nœud cible dans `scripts/agent_graph.py`.
    """
    question = state["question"].casefold()
    if intent := social_intent(question):
        # Si l'utilisateur joint une photo avec un simple "Bonjour", on bascule vers la recherche visuelle RAG.
        if state.get("user_photo") and intent != "catalog":
            return "check_scope"
        return "welcome"
    question = re.sub(rf"^\s*(?:{'|'.join(GREETINGS)})[,!\s]+", "", question)
    if re.search(r"\b(?:cr[ée]+(?:r|z)?|ouvrir|open|create)\s+(?:un|a|new)?\s*ticket\b", question):
        return "prepare_ticket"
    if (
        re.search(r"\btickets?\s+ouverts?\b", question)
        or (re.search(r"\btickets?\b", question) and re.search(r"\b(?:open|voir|liste|show|afficher|quels?|and|mes)\b", question))
        or re.fullmatch(r"\s*tickets?\s*[?!.]*\s*", question)
    ):
        return "read_open_tickets"
    if re.search(r"\b(?:historique|history|derni[eè]res interventions)\b", question):
        return "read_history"
    return "check_scope"


def uses_document_search(question: str, route: str) -> bool:
    """Indique si la requête nécessite une recherche documentaire RAG (seule ou combinée à MCP).

    Exemple :
        « Historique de SIMATIC-S7-02 et que signifie le voyant ERROR ? » prend la route
        `read_history` tout en activant également le pipeline RAG documentaire.
    """
    if route == "check_scope":
        return True
    return route in {"read_history", "read_open_tickets"} and bool(re.search(
        r"\b(?:signifie|voyant|led|panne|erreur|d[ée]faut|manuel|proc[ée]dure|sch[ée]ma|que faire)\b",
        question, re.I,
    ))


def uses_triage(state: dict, route: str) -> bool:
    """Décide si le Triage Agent LLM doit être consulté avant de lancer la recherche documentaire.

    Règles d'optimisation et de sécurité :
        - Toujours appelé sur `welcome` (hors horloge/catalogue résolus sans LLM).
        - Sur `check_scope`, appelé uniquement pour les messages courts (<= 800 chars), sans photo,
          hors réponse de clarification et ne contenant aucun terme technique industriel
          (permet d'intercepter les questions hors sujet sans payer le coût d'un pipeline RAG).
    """
    if route == "welcome":
        return True
    question = state["question"]
    return (
        route == "check_scope" and not state.get("user_photo")
        and CLARIFICATION_PREFIX not in question
        and len(question) <= 800 and not TECHNICAL_TERMS.search(question)
    )


def recent_dialogue(messages: list[tuple], provider: str = "ollama") -> list[dict[str, str]]:
    """Extrait au plus deux échanges purement conversationnels récents pour le Triage Agent.

    Isolation sécurité de la fenêtre de contexte :
        - Ne retient que les paires `(user, assistant)` dont `status == "conversation"` : ne
          transmet JAMAIS d'extraits RAG, de photos ni de retours MCP au modèle de triage.
        - Pour les fournisseurs cloud (`groq`, `groq_qwen`, `azure`), ne réutilise que les tours
          déjà générés par ce même fournisseur (évite de fuiter des échanges locaux vers le cloud).
        - Tronque chaque message à 320 caractères et limite la fenêtre à 4 messages (2 tours).
    """
    dialogue = []
    recent = messages[-16:]
    for user, assistant in zip(recent, recent[1:]):
        if user[0] == "user" and assistant[0] == "assistant" and assistant[1].get("status") == "conversation":
            if provider in {"groq", "groq_qwen", "azure"} and assistant[1].get("generation", {}).get("provider") != provider:
                continue
            dialogue.append({"role": "user", "content": user[1][:320]})
            dialogue.append({"role": "assistant", "content": assistant[1]["answer"][:320]})
    return dialogue[-4:]


# Statuts de réponses autorisés à entrer dans le résumé de contexte de session multi-tours.
CONTEXT_STATUSES = {
    "answered", "needs_clarification", "insufficient_evidence",
    "conversation", "empty", "created", "already_created", "document_excerpt",
}


def recent_session_context(
    messages: list[tuple],
    *,
    clarification: dict | None = None,
    max_turns: int = 3,
) -> list[dict[str, str]]:
    """Construit un contexte compact (<= `max_turns` échanges) pour résoudre les questions de suivi RAG/MCP.

    Objectif :
        Permettre au technicien d'enchaîner des questions naturelles (« Et pour ses tickets ouverts ? »,
        « Quelle est la procédure associée ? ») tout en maîtrisant la fenêtre de contexte du LLM
        (troncature 320/360 caractères) et en excluant les extraits multi-pages bruts ou notes MCP
        non fiables.

    Paramètres :
        messages (list[tuple]) : historique `(role, content_or_reply_dict)` de la session.
        clarification (dict | None) : éventuelle question de clarification en attente.
        max_turns (int) : nombre maximal d'échanges (paires user/assistant) à conserver (défaut 3).

    Retour :
        list[dict[str, str]] : liste de messages `{role, content, kind}` où `kind` vaut `rag`, `mcp` ou `chat`.
    """
    context: list[dict[str, str]] = []
    recent = messages[-(max_turns * 4):]
    for user, assistant in zip(recent, recent[1:]):
        if user[0] != "user" or assistant[0] != "assistant":
            continue
        reply = assistant[1]
        status = reply.get("status")
        if status not in CONTEXT_STATUSES:
            continue
        answer_text = (reply.get("answer") or "").strip()
        if not answer_text:
            continue
        # Ne conserve que la première ligne pour un repli `document_excerpt` (jamais un extrait multi-pages brut).
        if status == "document_excerpt":
            answer_text = answer_text.splitlines()[0]
        # Étiquette la provenance du tour (`rag`, `mcp` ou `chat`) afin que l'orchestrateur contextualise le suivi.
        kind = "rag" if (
            reply.get("citations")
            or status in {"needs_clarification", "insufficient_evidence", "document_excerpt"}
            or any(s.get("agent") == "RAG Agent" for s in (reply.get("agent_trace") or ()))
        ) else ("mcp" if any(s.get("agent") == "MCP Agent" for s in (reply.get("agent_trace") or ())) else "chat")
        context.append({"role": "user", "content": str(user[1])[:320], "kind": kind})
        context.append({"role": "assistant", "content": answer_text[:360], "kind": kind})
    context = context[-(max_turns * 2):]
    # Réinjecte la dernière question de clarification en attente si elle ne figure pas déjà en queue.
    if clarification and clarification.get("prompt"):
        prompt_text = str(clarification["prompt"]).strip()[:360]
        if prompt_text and (not context or context[-1].get("content") != prompt_text):
            context.append({"role": "assistant", "content": prompt_text, "kind": "rag"})
    return context[-(max_turns * 2):]


async def local_chat(messages: list[dict[str, str]], budget: float | None, *, model: str = OLLAMA_MODEL) -> str:
    """Exécute un appel court et borné vers Ollama pour obtenir une `TriageDecision` JSON.

    Paramètres techniques remarquables :
        - `trust_env=False, follow_redirects=False` : désactive les proxys d'environnement et
          redirections HTTP (défense anti-SSRF / anti-exfiltration).
        - `format=TriageDecision.model_json_schema()` : décodage contraint côté Ollama (JSON garanti).
        - `think=False`, `num_ctx=2048`, `num_predict=160`, `num_gpu=0` : désactive le mode
          raisonnement long de Qwen 3.5 et borne la RAM/latence sur CPU.
        - `keep_alive="45s"` : libère rapidement la mémoire entre les requêtes.
    """
    from ollama import AsyncClient

    async def _run() -> str:
        async with AsyncClient(host=ollama_url(), timeout=budget,
                               trust_env=False, follow_redirects=False) as client:
            reply = await client.chat(
                model=model, messages=messages, format=TriageDecision.model_json_schema(),
                think=False, keep_alive="45s",
                options={"temperature": 0.6, "num_ctx": 2048, "num_predict": 160, "num_gpu": 0},
            )
        return reply.message.content

    if budget is None:
        return await _run()
    # `asyncio.timeout` garantit l'interruption même si le socket reste bloqué en lecture.
    async with asyncio.timeout(budget):
        return await _run()


@traceable(run_type="llm", name="ask_triage", process_inputs=safe_trace_inputs)
def ask_triage(question: str, history: list[dict[str, str]] | None = None, *,
               provider: str = "ollama") -> TriageDecision:
    """Effectue un unique appel au modèle sélectionné (sans outil ni source) pour classifier le message.

    Étapes clés :
        1. Plafonne le budget de l'appel de triage à 20 s maximum via `remaining_budget(20)`.
        2. Assemble `[TRIAGE_SYSTEM, <= 4 messages d'historique conversationnel, question[:800]]`.
        3. Appelle le fournisseur actif (`groq`, `groq_qwen`, `azure` ou Ollama local).
        4. Valide strictement la réponse JSON avec `TriageDecision.model_validate_json()`.
        5. Si le modèle choisit `conversation` mais laisse `answer` vide, injecte un message de
           repli cohérent dans la langue détectée.
        6. Convertit toute erreur réseau/parse/HTTP en `ChatUnavailable(<reason>)` sûre.

    Paramètres :
        question (str) : dernière question utilisateur.
        history (list[dict] | None) : historique conversationnel filtré issu de `recent_dialogue`.
        provider (str) : fournisseur actif (`ollama`, `ollama_finetuned`, `groq`, `groq_qwen`, `azure`).

    Retour :
        TriageDecision : décision validée (`conversation`, `catalog` ou `search`).

    Exceptions :
        ChatUnavailable : en cas de timeout, serveur hors ligne, modèle absent, configuration
        manquante ou JSON invalide.

    Appelants :
        `scripts/agent_graph.py` (nœud Triage Agent), `tests/test_workflows.py`.
    """
    from httpx import ConnectError, RequestError, TimeoutException
    from ollama import ResponseError

    # Le triage consomme au plus 20 s sur le budget global de 60 s pour préserver la marge du RAG.
    budget = remaining_budget(20)
    if budget is not None and budget <= 0:
        raise ChatUnavailable("timeout")
    cloud_timeout = 60.0 if budget is None else budget
    messages = [{"role": "system", "content": TRIAGE_SYSTEM}]
    for message in (history or [])[-4:]:
        if message.get("role") in {"user", "assistant"} and isinstance(message.get("content"), str):
            messages.append({"role": message["role"], "content": message["content"][:320]})
    messages.append({"role": "user", "content": question[:800]})
    try:
        schema = TriageDecision.model_json_schema()
        if provider in {"groq", "groq_qwen"}:
            config = groq_backend.settings()
            if not config["GROQ_API_KEY"]:
                raise ChatUnavailable("not_configured")
            model = groq_backend.VISION_MODEL if provider == "groq_qwen" else groq_backend.MODEL
            kwargs = {"api_key": config["GROQ_API_KEY"]}
            if provider == "groq_qwen":
                kwargs["model"] = model
            output = groq_backend.complete(messages, schema, timeout=cloud_timeout, **kwargs)
        elif provider == "azure":
            config = azure_backend.settings()
            if not config["AZURE_OPENAI_API_KEY"] or not azure_backend.responses_target(config["AZURE_OPENAI_ENDPOINT"]):
                raise ChatUnavailable("not_configured")
            model = config["AZURE_OPENAI_MODEL"] or azure_backend.DEFAULT_MODEL
            output = azure_backend.complete(messages, schema, timeout=cloud_timeout, config=config)
        else:
            model = LOCAL_DOCUMENT_MODELS[provider]
            output = asyncio.run(local_chat(messages, budget, model=model))
        if output is None and provider in {"azure", "groq", "groq_qwen"}:
            raise ChatUnavailable("server_error")
        # Validation Pydantic stricte : garantit le respect du schéma avant d'utiliser la décision.
        decision = TriageDecision.model_validate_json(output)
        if decision.kind == "conversation" and not decision.answer.strip():
            decision.answer = (
                "I am SIMANDOC (MaintiDoc), an assistant dedicated strictly to industrial maintenance "
                "(manuals, diagnostics, and maintenance tickets). Please ask me a maintenance question!"
                if is_english_question(question) else
                "Je suis SIMANDOC (MaintiDoc), un assistant dédié uniquement à la maintenance industrielle "
                "(manuels techniques, diagnostics et tickets). Posez-moi une question de maintenance !"
            )
        decision._model = model
        return decision
    except (TimeoutError, TimeoutException):
        raise ChatUnavailable("timeout") from None
    except (ConnectionError, ConnectError):
        raise ChatUnavailable("offline") from None
    except ResponseError as error:
        reason = "model_missing" if error.status_code == 404 else "server_error"
        raise ChatUnavailable(reason) from None
    except (TypeError, ValueError):
        raise ChatUnavailable("invalid_response") from None
    except (OSError, RequestError):
        raise ChatUnavailable("server_error") from None


def is_english_question(question: str) -> bool:
    """Heuristique légère détectant si une salutation ou demande courte est formulée en anglais."""
    normalized = FOLLOW_UP_PREFIX.sub("", question.casefold().replace("’", "'").strip())
    return bool(re.match(r"(?:hi|hey|hello|who|what|how|can|could|thanks|thank|good|why|tell|time|today|help)\b", normalized))


def local_clock_answer(question: str, intent: str) -> str:
    """Formate l'heure ou la date locale du poste hébergeant MaintiDoc (avec fuseau horaire, sans LLM)."""
    now = datetime.now().astimezone()
    zone = now.tzname() or now.strftime("%z")
    if is_english_question(question):
        if intent == "date":
            return f"Today is {now:%Y-%m-%d} on the computer running MaintiDoc ({zone})."
        return f"It’s {now:%H:%M} on the computer running MaintiDoc ({zone})."
    if intent == "date":
        return f"Nous sommes le {now:%d/%m/%Y} sur l’ordinateur qui héberge MaintiDoc ({zone})."
    return f"Il est {now:%H:%M} sur l’ordinateur qui héberge MaintiDoc ({zone})."


def conversation_unavailable(question: str, reason: str, provider: str = "ollama") -> str:
    """Traduit un code d'erreur interne (`ChatUnavailable.reason`) en message utilisateur clair FR/EN.

    Objectif :
        Aider au diagnostic opérationnel (délai dépassé, Ollama éteint, modèle manquant, clé cloud
        absente) sans jamais divulguer d'exceptions techniques ou de secrets.
    """
    if provider in {"azure", "groq", "groq_qwen"}:
        name = {"azure": "Azure OpenAI", "groq": "Groq", "groq_qwen": "Groq (Qwen3.8-27B)"}[provider]
        if reason == "not_configured":
            return (f"Check the configuration for {name}." if is_english_question(question)
                    else f"Vérifiez la configuration de {name}.")
        return (f"{name} did not return a usable conversation reply." if is_english_question(question)
                else f"{name} n’a pas renvoyé de réponse de conversation utilisable.")
    if reason == "model_missing" and provider == "ollama_finetuned":
        model = LOCAL_DOCUMENT_MODELS[provider]
        return (f"Ollama could not find {model}. Check ollama list." if is_english_question(question)
                else f"Ollama ne trouve pas {model}. Vérifiez ollama list.")
    messages = {
        "timeout": (
            "Ollama took too long to reply. Wait a moment, then try again.",
            "Ollama a dépassé le délai de réponse. Attendez un instant, puis réessayez.",
        ),
        "offline": (
            "MaintiDoc cannot connect to Ollama. Start Ollama, then try again.",
            "MaintiDoc ne peut pas se connecter à Ollama. Démarrez Ollama, puis réessayez.",
        ),
        "model_missing": (
            f"Ollama could not find {OLLAMA_MODEL}. Check ollama list or run ollama pull {OLLAMA_MODEL}.",
            f"Ollama ne trouve pas {OLLAMA_MODEL}. Vérifiez ollama list ou lancez ollama pull {OLLAMA_MODEL}.",
        ),
        "invalid_response": (
            "Qwen replied, but MaintiDoc couldn’t read the reply. Try asking another way.",
            "Qwen a répondu, mais MaintiDoc n’a pas pu lire la réponse. Reformulez la question.",
        ),
        "server_error": (
            "Ollama couldn’t process this message. Check its terminal for details before trying again.",
            "Ollama n’a pas traité ce message. Consultez son terminal avant de réessayer.",
        ),
    }
    english, french = messages.get(reason, messages["server_error"])
    return english if is_english_question(question) else french


def merge_clarification(previous, question, photo):
    """Fusionne la réponse de clarification du technicien avec sa question initiale et sa photo.

    Fonctionnement :
        Si une demande précédente attendait une précision (`previous`) et que le nouveau message
        n'est pas une simple intention sociale (ex. "bonjour", "aide"), concatène la précision via
        `CLARIFICATION_PREFIX` et conserve la photo originale si aucune nouvelle photo n'est fournie.

    Appelants :
        `scripts/app_streamlit.py`, `scripts/web_api.py`, `scripts/telegram_bot.py`,
        `scripts/whatsapp_bot.py`, `tests/test_policy.py`, `tests/test_workflows.py`.
    """
    if previous and not social_intent(question):
        question = previous["question"] + CLARIFICATION_PREFIX + question
        photo = photo or previous["photo"]
    return question, photo
