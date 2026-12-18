"""Graphe multi-agents LangGraph principal (Orchestrator + Triage, RAG et MCP Agents).

Statut du fichier : Actif cœur (exécuté en ligne pour chaque requête utilisateur provenant de
Streamlit ``app.py``, de l'API ``scripts/api.py`` ou du mode terminal).

Position dans l'architecture globale MaintiDoc :
    Étape 4 — Architecture multi-agents hiérarchique et orchestration LangGraph.
    Ce module assemble le graphe principal ``app`` (compilé avec un checkpointer en mémoire
    ``InMemorySaver``) autour d'un **Orchestrateur** déterministe qui route la requête vers trois
    sous-agents spécialisés (chacun implémenté comme un sous-graphe ``StateGraph``) :
      1. **Triage Agent** (``triage_agent``) : conversation générale (avec ``chat_history``
         isolé), catalogue RBAC des manuels accessibles, horloge locale et réorientation vers le
         RAG si la question exige finalement des sources documentaires.
      2. **RAG Agent** (``rag_agent``) : contrôle d'accès RBAC & désambiguïsation de la famille
         d'équipement (``check_scope``), raccourci déterministe sur tableaux LED
         (``lookup_led_color``), puis délégation au moteur RAG isolé ``scripts/rag_worker.py``
         via le gestionnaire persistant à chaud ``_WarmRagWorker``.
      3. **MCP Agent** (``mcp_agent``, construit dans ``scripts/mcp_workflow.py``) : consultation
         en lecture seule de l'historique / tickets ouverts GMAO, ou préparation + validation
         Human-in-the-Loop (``interrupt()``) d'un brouillon de ticket.

    Pour les questions hybrides demandant à la fois de la documentation technique ET l'état du
    registre GMAO (route ``rag_and_mcp``), le nœud ``orchestrator_merge_mcp`` exécute les deux
    agents successivement et conserve leurs résultats clairement séparés.

Appelants :
    - ``app.py`` (interface Streamlit principale) via ``mcp_workflow.start_request`` /
      ``resume_ticket``.
    - ``scripts/api.py`` (API REST en lecture seule).
    - ``scripts/ask_maintidoc.py`` ou exécution directe CLI (``if __name__ == "__main__"``).

Dépendances principales :
    - ``langgraph`` (``StateGraph``, ``END``, ``InMemorySaver``) : orchestration d'état typé,
      arêtes conditionnelles et persistance d'état pour les interruptions Human-in-the-Loop.
    - ``subprocess``, ``threading``, ``queue`` : gestion du sous-processus persistant
      ``_WarmRagWorker`` communiquant en JSON-Lines sur ``stdin``/``stdout`` avec flux de
      progression temps réel sur ``stderr``.
    - ``mcp_workflow`` : sous-agent MCP et helpers ``result`` / ``ask_from_terminal``.
    - ``maintidoc.{citations, conversation, security, tracing}``.
"""
# Bibliothèque standard : enregistre l'arrêt propre du sous-processus RAG à la sortie de Python
import atexit
# Bibliothèque standard : encodage Base64 de la photo utilisateur pour l'IPC JSON vers rag_worker
import base64
# Bibliothèque standard : file circulaire de taille 1 conservant la dernière étape `MAINTIDOC_STAGE`
from collections import deque
# Bibliothèque standard : sérialisation JSON-Lines vers/depuis le sous-processus rag_worker.py
import json
# Bibliothèque standard : file thread-safe pour recevoir les lignes stdout du worker sans blocage
import queue
# Bibliothèque standard : détection par regex des familles d'équipements (APC, SIMATIC, SINAMICS)
import re
# Bibliothèque standard : lancement et gestion (Popen, PIPE, kill) du sous-processus isolé RAG
import subprocess
# Bibliothèque standard : chemin de l'interpréteur Python courant (`sys.executable`)
import sys
# Bibliothèque standard : localisation fiable de `scripts/rag_worker.py`
from pathlib import Path
# Bibliothèque standard : verrou d'accès exclusif au worker (`Lock`) et threads de lecture/écriture
from threading import Lock, Thread
# Bibliothèque standard : horloge monotone pour les deadlines et perf_counter pour les métriques
from time import monotonic, perf_counter
# Bibliothèque standard : typage statique de l'état LangGraph (`TypedDict`, `NotRequired`)
from typing import NotRequired, TypedDict

# LangGraph :
# - InMemorySaver : checkpointer en mémoire (alias moderne de MemorySaver) indispensable pour
#   sauvegarder l'état du graphe lors d'un `interrupt()` Human-in-the-Loop et le reprendre ensuite.
# - StateGraph / END : graphe orienté d'états et sentinelle terminale d'exécution.
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph

# Raccourci déterministe haute-précision pour les questions directes sur la couleur des LEDs
from maintidoc.citations import lookup_led_color
# Logique conversationnelle : routage déterministe, triage LLM, horloge locale, clarifications
from maintidoc.conversation import (
    CLARIFICATION_PREFIX, ChatUnavailable, ask_triage, conversation_unavailable, led_clarification,
    local_clock_answer, merge_clarification, recent_dialogue, select_route, social_intent,
    uses_document_search, uses_triage,
)
# Gouvernance & sécurité : liste blanche DOCUMENTS, RBAC, audit, budgets temps, barre de progrès
from maintidoc.security import (
    DOCUMENTS, PROCESS_SECONDS, allowed_documents, audit, authenticate, credential, document_allowed,
    emit_progress, progress_sink, remaining_budget,
)
# Extraction des en-têtes W3C/LangSmith pour relier la trace du worker enfant à la trace parente
from maintidoc.tracing import current_trace_headers
# Construction du sous-agent MCP et point d'entrée terminal (HITL en ligne de commande)
from mcp_workflow import ask_from_terminal, build_mcp_agent, result

# Répertoire courant (`scripts/`) utilisé pour lancer `scripts/rag_worker.py`
SCRIPT_DIR = Path(__file__).resolve().parent
# Motifs lexicaux identifiant chacune des 3 familles d'équipements du corpus MaintiDoc :
# permettent de cibler précisément les manuels pertinents ou de demander une clarification.
FAMILY_TERMS = {
    "power_ups": r"apc|onduleur|ups",
    "plc_automation": r"simatic|s7|automate|plc",
    "motor_drives": r"sinamics|g120|variateur",
}


class AgentState(TypedDict):
    """État typé partagé qui circule entre les nœuds et sous-graphes de LangGraph.

    Justification technique :
        Un ``TypedDict`` avec champs ``NotRequired`` documente explicitement le contrat de données
        du graphe : seuls ``question`` et ``owner`` sont obligatoires à l'entrée, tandis que
        chaque nœud enrichit progressivement l'état (``route``, ``documents``, ``ticket_draft``,
        ``agent_trace``, ``timings``, ``result``).

    Séparation sécurité des historiques :
        - ``chat_history`` : réservé uniquement au **Triage Agent** (petite conversation sociale).
        - ``session_context`` : contexte de continuité limité aux 6 derniers tours, utilisé pour
          résoudre une famille d'équipement ou un équipement mentionné juste avant sans injecter
          de faits inventés dans le RAG.
    """

    question: str
    owner: str
    provider: NotRequired[str]
    clip_provider: NotRequired[str]
    bge_provider: NotRequired[str]
    reranker_provider: NotRequired[str]
    user_photo: NotRequired[bytes]
    chat_history: NotRequired[list[dict[str, str]]]
    session_context: NotRequired[list[dict[str, str]]]
    documents: NotRequired[list[str]]
    ticket_draft: NotRequired[dict]
    route: NotRequired[str]
    agent_trace: NotRequired[list[dict]]
    timings: NotRequired[list[dict]]
    result: NotRequired[dict]


def check_scope(state: AgentState) -> dict:
    """Nœud 1 du RAG Agent : contrôle RBAC, détection d'ambiguïté et sélection des manuels.

    Objectif :
        Déterminer, *avant* de lancer les modèles coûteux du RAG (BGE-M3/CLIP/Reranker/LLM), si
        la question est suffisamment précise et quels manuels l'utilisateur authentifié a le droit
        de consulter.

    Étapes :
        1. Authentification via ``credential.get()`` (ContextVar lié à la requête courante).
        2. Si une photo est envoyée avec un simple message social ("bonjour"), demande ce qu'il
           faut identifier sur la photo (``needs_clarification``).
        3. Vérifie via ``led_clarification()`` si une question sur une LED nécessite de préciser
           l'équipement ou le voyant.
        4. Identifie la famille d'équipement visée dans la précision courante, puis dans la question
           initiale, puis dans ``session_context`` (héritage conversationnel si non ambigu).
        5. Si plusieurs familles se mélangent ou si la question est trop générique ("panne",
           "Siemens" sans préciser S7 vs SINAMICS), demande une clarification.
        6. Filtre ``DOCUMENTS`` selon la famille détectée et les droits RBAC (``document_allowed``),
           journalise l'événement d'audit ``document_retrieval``, et renvoie ``denied`` si aucun
           manuel n'est accessible.

    Paramètres :
        state (AgentState) : état courant du graphe.

    Retour :
        dict : soit ``{"documents": [...], "timings": [...]}`` (autorise la suite vers
        ``document_answer``), soit un ``result`` terminal (``needs_clarification`` ou ``denied``).
    """
    t0 = perf_counter()
    prior = list(state.get("timings") or [])

    def _entry():
        return [*prior, {"component": "RAG · Contrôle d'accès & périmètre", "duration_s": round(perf_counter() - t0, 3)}]

    actor = authenticate(credential.get())
    emit_progress("Vérification des droits d'accès RBAC et du périmètre")
    # Cas particulier : photo jointe sans question technique exploitable (ex. "voici une photo")
    if state.get("user_photo") and social_intent(state["question"]):
        timings = _entry()
        return {**result("needs_clarification", "Que souhaitez-vous identifier sur la photo : le modèle, un voyant ou un code défaut ?",
                         timings={"components": timings}), "timings": timings}
    # Désambiguïsation ciblée sur les questions de voyants LED
    clarification = led_clarification(state["question"])
    if clarification:
        timings = _entry()
        return {**result("needs_clarification", clarification, timings={"components": timings}), "timings": timings}
    # Extraction de la famille d'équipement : priorité à la précision du technicien si présente,
    # puis à la question initiale, puis au dernier tour univoque de `session_context`.
    original, separator, detail = state["question"].rpartition(CLARIFICATION_PREFIX)
    terms = detail if separator else state["question"]
    families = {family for family, pattern in FAMILY_TERMS.items()
                if re.search(rf"\b(?:{pattern})\b", terms, re.I)}
    if not families and separator:
        families = {family for family, pattern in FAMILY_TERMS.items()
                    if re.search(rf"\b(?:{pattern})\b", original, re.I)}
    if not families and state.get("session_context"):
        for entry in reversed(state["session_context"]):
            text = str(entry.get("content", ""))
            matched = {family for family, pattern in FAMILY_TERMS.items()
                       if re.search(rf"\b(?:{pattern})\b", text, re.I)}
            if len(matched) == 1:
                families = matched
                break
    # Si plusieurs familles sont mentionnées simultanément ou si un terme générique (ex. "Siemens",
    # "panne") ne permet pas de trancher, on demande une clarification avant de fouiller l'index.
    if len(families) > 1 or (not families and re.search(
        r"\b(?:siemens|panel|panneau|panne|diagnostiquer|diagnostic|probl[eè]me)\b",
        state["question"], re.I
    )):
        timings = _entry()
        return {**result("needs_clarification",
                         "Quel équipement est concerné (APC Smart-UPS, SIMATIC S7 ou SINAMICS G120) ?",
                         timings={"components": timings}), "timings": timings}
    # Intersection entre les manuels de la famille visée et les droits RBAC effectifs de l'acteur
    documents = [doc for doc, family in DOCUMENTS.items()
                 if (not families or family in families) and document_allowed(actor, doc)]
    # Trace d'audit obligatoire (allowed / denied) pour la gouvernance sécurité
    audit("document_retrieval", actor, "allowed" if documents else "denied")
    timings = _entry()
    if not documents:
        return {**result("denied", "Vous n’avez pas accès aux manuels demandés.",
                         timings={"components": timings}), "timings": timings}
    return {"documents": documents, "timings": timings}


def route_after_scope(state):
    """Arête conditionnelle du RAG Agent : passe à ``document_answer`` uniquement si des manuels sont autorisés."""
    return "document_answer" if state.get("documents") else END


class _WarmRagWorker:
    """Gestionnaire d'un sous-processus persistant ``rag_worker.py --serve`` avec timeout strict.

    Objectif :
        Concilier deux exigences opposées :
          1. **Performance** : conserver BGE-M3, CLIP et le Cross-Encoder chargés en RAM entre les
             requêtes (évite 5 à 15 s de chargement à froid sur CPU à chaque question).
          2. **Fiabilité & isolation** : garantir que toute requête bloquée ou trop lente peut être
             tuée proprement (``proc.kill()``) à l'expiration de sa ``deadline``, sans bloquer le
             serveur Streamlit/FastAPI et en restituant les extraits provisoires si disponibles.

    Architecture IPC et concurrence :
        - ``self._lock`` : sérialise les requêtes sur le worker unique (un seul flux stdin/stdout).
        - Thread démon ``_read_replies`` : lit ``stdout`` ligne par ligne et alimente ``queue.Queue``
          afin de supporter ``queue.get(timeout=remaining)`` (impossible sur un pipe bloquant sous Windows).
        - Thread démon ``_read_stage`` : lit ``stderr``, capte les balises ``MAINTIDOC_STAGE=...``
          et notifie en direct l'interface utilisateur via ``self._on_stage``.
        - Thread ponctuel ``_send`` : écrit la requête JSON sur ``stdin`` sans bloquer le thread
          appelant pendant que le worker froid importe encore PyTorch/Transformers.
    """

    def __init__(self):
        self._lock = Lock()
        self._proc = None
        self._replies = queue.Queue()
        self._stage = deque(maxlen=1)
        self._on_stage = None

    @staticmethod
    def _read_replies(proc, replies):
        """Thread lecteur dédié à ``stdout`` : pousse chaque ligne JSON dans la file puis ``None`` en EOF."""
        try:
            with proc.stdout:
                for line in proc.stdout:
                    replies.put(line)
        finally:
            replies.put(None)

    def _read_stage(self, proc, stage):
        """Thread lecteur dédié à ``stderr`` : traduit les codes ``MAINTIDOC_STAGE=`` en libellés UI."""
        labels = {
            "retrieval": "Recherche vectorielle dans les manuels (BGE-M3 + Qdrant)",
            "visual": "Analyse visuelle des schémas et photos (CLIP)",
            "rerank": "Reclassement des extraits les plus pertinents (Reranker)",
            "groq_qwen": "Synthèse de la réponse sourcée (Groq Qwen3.8-27B)",
            "groq": "Synthèse de la réponse sourcée (Groq GPT-OSS 20B)",
            "azure": "Synthèse de la réponse sourcée (Azure GPT-4.1-mini)",
            "ollama": "Synthèse locale de la réponse (Ollama)",
            "ollama_finetuned": "Synthèse locale (Modèle MaintiDoc fine-tuné)",
        }
        with proc.stderr:
            for line in proc.stderr:
                if line.startswith("MAINTIDOC_STAGE="):
                    code = line.strip().split("=", 1)[1]
                    stage.append(code)
                    cb = self._on_stage
                    if callable(cb):
                        try:
                            cb(labels.get(code, f"Étape documentaire ({code})"))
                        except Exception:
                            pass

    @staticmethod
    def _send(proc, replies, request):
        """Envoie une requête JSON-Lines sur ``stdin`` du worker dans un thread dédié non bloquant."""
        try:
            proc.stdin.write(json.dumps(request) + "\n")
            proc.stdin.flush()
        except (OSError, ValueError):
            replies.put(None)

    def _start(self):
        """Démarre ``scripts/rag_worker.py --serve`` s'il n'est pas déjà actif et sain."""
        if self._proc is not None and self._proc.poll() is None:
            return
        self._replies = queue.Queue()
        self._stage = deque(maxlen=1)
        self._proc = subprocess.Popen(
            [sys.executable, str(SCRIPT_DIR / "rag_worker.py"), "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        Thread(target=self._read_replies, args=(self._proc, self._replies), daemon=True).start()
        Thread(target=self._read_stage, args=(self._proc, self._stage), daemon=True).start()

    def stop(self):
        """Tue immédiatement le sous-processus worker (en cas de timeout, erreur ou arrêt global)."""
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=1)
            except (OSError, subprocess.SubprocessError):
                pass
            self._proc = None

    def query(self, worker_input: dict) -> dict:
        """Exécute une requête documentaire dans le worker en respectant strictement la ``deadline``.

        Objectif :
            Acquérir le verrou d'accès au worker, transmettre ``worker_input`` enrichi de la
            ``deadline`` monotone, capturer l'éventuelle réponse provisoire (``provisional=True``)
            comme filet de secours, et retourner la réponse finale enrichie des métriques IPC.

        Paramètres :
            worker_input (dict) : payload sérialisable (question, documents, credential, providers,
                photo Base64 optionnelle, contexte de session, en-têtes LangSmith).

        Retour :
            dict : réponse RAG finale, ou ``fallback`` provisoire (``document_excerpt``), ou
            réponse structurée ``timeout`` / ``error`` indiquant l'étape qui a échoué.
        """
        # Réserve 2 secondes de marge sur PROCESS_SECONDS pour la finalisation côté orchestrateur
        budget = remaining_budget(PROCESS_SECONDS - 2)
        deadline = None if budget is None else monotonic() + budget
        if budget is not None and budget <= 0:
            return result("timeout", "Délai dépassé dans la file de recherche documentaire.")["result"]
        acquired = self._lock.acquire() if budget is None else self._lock.acquire(timeout=budget)
        if not acquired:
            return result("timeout", "Délai dépassé dans la file de recherche documentaire.")["result"]
        fallback = None
        t_ipc = perf_counter()
        was_cold = self._proc is None or self._proc.poll() is not None
        self._on_stage = progress_sink.get()
        if was_cold:
            emit_progress("Démarrage du moteur documentaire RAG")
        try:
            self._start()
            # Un worker fraîchement démarré peut ne pas encore lire stdin pendant ses imports ;
            # l'écriture dans un thread évite un blocage du calcul de timeout.
            # A cold worker may not read stdin while it loads weights. Don't block on writes.
            request = {**worker_input, "deadline": deadline}
            Thread(target=self._send, args=(self._proc, self._replies, request), daemon=True).start()
            while True:
                if deadline is None:
                    line = self._replies.get()
                else:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise TimeoutError
                    line = self._replies.get(timeout=remaining)
                if line is None:
                    raise RuntimeError("Fin du processus documentaire")
                response = json.loads(line)
                if not isinstance(response, dict) or "status" not in response:
                    raise ValueError("Format de réponse documentaire inattendu")
                # Si la réponse n'est pas provisoire, c'est la réponse finale : on calcule le
                # surcoût IPC/démarrage (temps total observé - temps interne mesuré par le worker).
                if not response.pop("provisional", False):
                    ipc_s = round(perf_counter() - t_ipc, 3)
                    worker_timings = response.get("timings") if isinstance(response.get("timings"), dict) else {}
                    components = list(worker_timings.get("components") or [])
                    worker_total = float(worker_timings.get("worker_total_s", 0.0))
                    overhead_s = max(0.0, round(ipc_s - worker_total, 3))
                    if was_cold or overhead_s >= 0.05:
                        label = "RAG · Démarrage worker Python" if was_cold else "RAG · IPC worker"
                        components.insert(0, {"component": label, "duration_s": overhead_s})
                    response["timings"] = {"components": components}
                    return response
                # Mémorise les extraits provisoires (`document_excerpt`) pour les restituer en cas
                # de timeout ou d'erreur pendant la synthèse LLM qui suit.
                fallback = response
        except (TimeoutError, queue.Empty):
            stage = document_stage(self._stage[-1] if self._stage else "")
            self.stop()
            elapsed = round(perf_counter() - t_ipc, 3)
            out = fallback or result("timeout", f"Le délai a été dépassé pendant {stage}.")["result"]
            out["timings"] = {"components": [{"component": f"RAG · {stage}", "duration_s": elapsed}]}
            return out
        except (OSError, ValueError, RuntimeError):
            stage = document_stage(self._stage[-1] if self._stage else "")
            self.stop()
            elapsed = round(perf_counter() - t_ipc, 3)
            out = fallback or result("error", f"Le traitement a échoué pendant {stage}.")["result"]
            out["timings"] = {"components": [{"component": f"RAG · {stage}", "duration_s": elapsed}]}
            return out
        finally:
            self._on_stage = None
            self._lock.release()


# Singleton global du worker RAG chaud + nettoyage automatique garanti à la fermeture du processus
_WARM_WORKER = _WarmRagWorker()
atexit.register(_WARM_WORKER.stop)


def document_answer(state):
    """Nœud 2 du RAG Agent : lookup déterministe de tableau LED ou appel au worker RAG isolé.

    Objectif :
        Produire une réponse documentaire sourcée en privilégiant d'abord la voie déterministe
        ultra-rapide et 0-hallucination (``lookup_led_color``) pour les questions directes sur
        les tableaux de LEDs (en l'absence de photo), puis en déléguant tout le reste au
        sous-processus ``_WARM_WORKER`` (BGE-M3 + CLIP + RRF + Cross-Encoder + LLM).

    Paramètres :
        state (AgentState) : état contenant ``question``, ``documents`` autorisés et options.

    Retour :
        dict : ``{"result": ..., "timings": [...]}`` fusionnant les mesures amont et worker.
    """
    prior = list(state.get("timings") or [])
    # Voie rapide déterministe : si aucune photo n'est jointe, vérifie si la question correspond
    # directement à une entrée de tableau LED vérifié dans les manuels autorisés (< 10 ms, 0 LLM).
    if not state.get("user_photo"):
        t0 = perf_counter()
        actor = authenticate(credential.get())
        direct = lookup_led_color(state["question"], actor, state["documents"])
        if direct is not None:
            direct["generation"] = {"requested": state.get("provider", "ollama"), "provider": "table_lookup"}
            timings = [*prior, {"component": "RAG · Lecture directe tableau LED", "duration_s": round(perf_counter() - t0, 3)}]
            direct["timings"] = {"components": timings}
            return {"result": direct, "timings": timings}

    # Préparation du payload IPC envoyé à `scripts/rag_worker.py`
    worker_input = {"question": state["question"], "documents": state["documents"],
                    "credential": credential.get(), "provider": state.get("provider", "ollama"),
                    "clip_provider": state.get("clip_provider", "local"),
                    "bge_provider": state.get("bge_provider", "local"),
                    "reranker_provider": state.get("reranker_provider", "local")}
    if state.get("session_context"):
        worker_input["session_context"] = state["session_context"]
    if state.get("user_photo"):
        worker_input["photo"] = base64.b64encode(state["user_photo"]).decode("ascii")
    # Propagation du contexte distribué LangSmith pour corréler les traces parent/enfant
    if trace_headers := current_trace_headers():
        worker_input["langsmith_headers"] = trace_headers
    res = _WARM_WORKER.query(worker_input)
    worker_components = list((res.get("timings") or {}).get("components") or [])
    timings = [*prior, *worker_components]
    res["timings"] = {"components": timings}
    return {"result": res, "timings": timings}


def document_stage(stage):
    """Traduit un identifiant interne d'étape worker en formulation française pour les messages d'erreur."""
    labels = {
        "retrieval": "le chargement de BGE-M3 ou la recherche Qdrant",
        "visual": "la recherche visuelle CLIP",
        "rerank": "le classement des extraits",
        "ollama": "la génération de la réponse dans Ollama",
        "groq": "la génération de la réponse dans Groq",
        "groq_qwen": "la génération de la réponse dans Groq (Qwen3.8-27B)",
        "azure": "la génération de la réponse dans Azure OpenAI",
    }
    return labels.get(stage, "le démarrage du traitement documentaire")


def catalog_answer():
    """Retourne la liste des manuels du catalogue strictement accessibles au compte authentifié (RBAC)."""
    manuals = allowed_documents(authenticate(credential.get()))
    if not manuals:
        return result("catalog", "Aucun manuel n’est accessible à votre compte.")
    return result("catalog", "Manuels du catalogue accessibles à votre compte :\n" + "\n".join(manuals))


def handle_triage(state: AgentState) -> dict:
    """Nœud unique du Triage Agent : gère catalogue, horloge locale, conversation ou renvoi vers RAG.

    Objectif :
        Traiter rapidement les requêtes non documentaires (salutations, heure/date, liste des
        manuels autorisés) sans mobiliser Qdrant/BGE-M3, et arbitrer via ``ask_triage()`` les
        messages ambigus entre simple conversation et bascule vers ``rag_agent``.

    Paramètres :
        state (AgentState) : état contenant ``question``, ``provider``, ``chat_history`` (isolé)
            et ``agent_trace``.

    Retour :
        dict : résultat terminal (``catalog``, ``clock``, ``conversation``,
        ``conversation_unavailable``) ou redirection ``{"route": "rag_agent", ...}``.
    """
    t0 = perf_counter()
    prior = list(state.get("timings") or [])
    question = state["question"]
    intent = social_intent(question)
    # 1. Raccourcis déterministes (0 appel LLM) pour le catalogue RBAC et l'horloge locale
    if intent == "catalog":
        timings = [*prior, {"component": "Triage · Catalogue manuels", "duration_s": round(perf_counter() - t0, 3)}]
        out = catalog_answer()
        out["result"]["timings"] = {"components": timings}
        return {**out, "timings": timings}
    if intent in {"time", "date"}:
        timings = [*prior, {"component": "Triage · Horloge locale", "duration_s": round(perf_counter() - t0, 3)}]
        return {**result("clock", local_clock_answer(question, intent), timings={"components": timings}), "timings": timings}

    # 2. Arbitrage par le LLM sélectionné en mode conversationnel (avec chat_history borné/isolé)
    provider = state.get("provider", "ollama")
    try:
        decision = ask_triage(question, state.get("chat_history"), provider=provider)
    except ChatUnavailable as error:
        timings = [*prior, {"component": f"Triage LLM · {provider}", "duration_s": round(perf_counter() - t0, 3)}]
        return {**result("conversation_unavailable", conversation_unavailable(question, error.reason, provider),
                         reason=error.reason, timings={"components": timings}), "timings": timings}
    elapsed = round(perf_counter() - t0, 3)
    timings = [*prior, {"component": f"Triage LLM · {provider} ({decision._model})", "duration_s": elapsed}]
    if decision.kind == "conversation" and decision.answer.strip():
        return {**result("conversation", decision.answer.strip(), generation={
            "requested": provider, "provider": "ollama" if provider == "ollama_finetuned" else provider,
            "model": decision._model,
        }, timings={"components": timings}), "timings": timings}
    # Si aucune intention sociale n'avait été détectée, le triage peut reclassifier vers le
    # catalogue ou rediriger dynamiquement vers le RAG Agent (`after_triage` suivra `route`).
    if intent is None:
        if decision.kind == "catalog":
            out = catalog_answer()
            out["result"]["timings"] = {"components": timings}
            return {**out, "timings": timings}
        if decision.kind == "search":
            trace = {"agent": "Triage Agent", "role": "Conversation & orientation",
                     "decision": "Sources requises", "duration_s": elapsed}
            return {"route": "rag_agent", "agent_trace": [*state["agent_trace"], trace], "timings": timings}
    return {**result("conversation_unavailable", conversation_unavailable(question, "invalid_response", provider),
                     reason="invalid_response", timings={"components": timings}), "timings": timings}


def build_triage_agent():
    """Construit et compile le sous-graphe **Triage Agent** (conversation & orientation)."""
    sub = StateGraph(AgentState)
    sub.add_node("handle_triage", handle_triage)
    sub.set_entry_point("handle_triage")
    sub.add_edge("handle_triage", END)
    return sub.compile()


def build_rag_agent():
    """Construit et compile le sous-graphe **RAG Agent** (``check_scope`` -> ``document_answer``).

    L'arête conditionnelle ``route_after_scope`` court-circuite ``document_answer`` dès que
    ``check_scope`` conclut à un refus RBAC ou à une demande de clarification.
    """
    sub = StateGraph(AgentState)
    sub.add_node("check_scope", check_scope)
    sub.add_node("document_answer", document_answer)
    sub.set_entry_point("check_scope")
    sub.add_conditional_edges("check_scope", route_after_scope, ["document_answer", END])
    sub.add_edge("document_answer", END)
    return sub.compile()


# Instanciation des trois sous-agents compilés (utilisés comme nœuds dans le graphe superviseur)
triage_agent = build_triage_agent()
rag_agent = build_rag_agent()
mcp_agent = build_mcp_agent(AgentState)


def orchestrator(state: AgentState) -> dict:
    """Nœud d'entrée (Superviseur) : classifie et route la requête de manière déterministe.

    Justification sécurité (défense contre l'injection de prompt) :
        Le routage vers les outils GMAO MCP (lecture ou écriture) est décidé par des règles
        déterministes *avant* que le texte utilisateur ou un document potentiellement piégé ne
        soit soumis à un LLM. Un extrait de PDF malveillant ne peut donc jamais déclencher
        l'invocation du MCP Agent.

    Routes possibles :
        - ``triage_agent`` : salutation, catalogue, horloge ou message ambigu sans contexte RAG.
        - ``rag_agent`` : question documentaire ou suite directe d'un échange RAG (``rag_followup``).
        - ``rag_and_mcp`` : question combinant recherche dans les manuels ET consultation GMAO.
        - ``mcp_agent`` : consultation d'historique, lecture de tickets ouverts ou création de ticket.
    """
    t0 = perf_counter()
    intent = select_route(state)
    context = state.get("session_context") or []
    # Si le tour immédiatement précédent était une réponse RAG et que la question actuelle n'est
    # pas une intention sociale, on maintient le fil documentaire sans repasser par le triage.
    rag_followup = (
        intent == "check_scope"
        and social_intent(state["question"]) is None
        and bool(context)
        and context[-1].get("kind") == "rag"
    )
    if uses_triage(state, intent) and not rag_followup:
        target = "triage_agent"
        detail = "Délégation vers Triage Agent (conversation / orientation)"
    elif intent == "check_scope":
        target = "rag_agent"
        detail = "Délégation vers RAG Agent (recherche documentaire)"
    elif uses_document_search(state["question"], intent):
        target = "rag_and_mcp"
        detail = "Délégation conjointe vers RAG Agent + MCP Agent"
    else:
        target = "mcp_agent"
        detail = f"Délégation vers MCP Agent ({intent})"
    elapsed = round(perf_counter() - t0, 3)
    return {
        "route": target,
        "agent_trace": [{"agent": "Orchestrator", "role": "Superviseur", "decision": detail, "duration_s": elapsed}],
        "timings": [{"component": "Orchestrator · Routage", "duration_s": elapsed}],
    }


def orchestrator_route(state: AgentState) -> str:
    """Fonction de routage conditionnel sortant de ``orchestrator`` (lit ``state["route"]``)."""
    return state["route"]


def after_triage(state: AgentState) -> str:
    """Arête conditionnelle après ``triage_agent`` : bascule vers ``rag_agent`` si réorienté, sinon ``attach_trace``."""
    return "rag_agent" if state["route"] == "rag_agent" else "attach_trace"


def after_rag(state: AgentState) -> str:
    """Arête conditionnelle après ``rag_agent`` : poursuit sur ``orchestrator_merge_mcp`` si route conjointe."""
    return "orchestrator_merge_mcp" if state["route"] == "rag_and_mcp" else "attach_trace"


def orchestrator_merge_mcp(state: AgentState) -> dict:
    """Complète une réponse RAG par une consultation GMAO MCP tout en gardant leurs résultats distincts.

    Objectif :
        Répondre aux requêtes mixtes (ex. : « Quelle est la cause du défaut F0001 sur SIMATIC-S7-02
        et quel est son historique ? ») sans jamais mélanger les faits issus des manuels PDF et
        les données dynamiques du registre GMAO (qui sont placées dans ``reply["register"]``,
        ``reply["history"]`` ou ``reply["tickets"]``).

    Gestion du budget :
        Vérifie ``remaining_budget(PROCESS_SECONDS)`` avant d'invoquer ``mcp_agent`` afin de ne
        jamais dépasser le SLA global si le RAG a déjà consommé tout le budget disponible.
    """
    reply = dict(state["result"])
    trace = list(state["agent_trace"])
    rag_components = list((reply.get("timings") or {}).get("components") or state.get("timings") or [])
    rag_duration = round(sum(
        item["duration_s"] for item in rag_components
        if item["component"].startswith(("RAG ·", "Synthèse LLM ·"))
    ), 3)
    trace.append({"agent": "RAG Agent", "role": "Documentation multimodale",
                  "decision": reply["status"], "duration_s": rag_duration})
    t_mcp = perf_counter()
    left = remaining_budget(PROCESS_SECONDS)
    if left is not None and left <= 0:
        register = result("timeout", "Le délai restant ne permet pas de consulter le registre MCP.")["result"]
    else:
        mcp_payload = {"question": state["question"], "owner": state["owner"]}
        if state.get("session_context"):
            mcp_payload["session_context"] = state["session_context"]
        register = mcp_agent.invoke(mcp_payload)["result"]
    mcp_elapsed = round(perf_counter() - t_mcp, 3)
    mcp_components = list((register.get("timings") or {}).get("components") or [])
    if not mcp_components:
        mcp_components = [{"component": "MCP · Registre GMAO", "duration_s": mcp_elapsed}]
    trace.append({"agent": "MCP Agent", "role": "Registre GMAO/MCP",
                  "decision": register["status"], "duration_s": mcp_elapsed})
    # Séparation stricte : la synthèse documentaire reste dans `reply["answer"]`, tandis que le
    # résultat du registre GMAO est isolé sous `reply["register"]` (+ `history`/`tickets`).
    reply["register"] = {"status": register["status"], "answer": register["answer"]}
    for field in ("history", "tickets"):
        if field in register:
            reply[field] = register[field]
    if register["status"] == "needs_clarification":
        reply["status"] = "needs_clarification"
    reply["agent_trace"] = trace
    reply["timings"] = {"components": [*rag_components, *mcp_components]}
    return {"result": reply, "agent_trace": trace, "timings": reply["timings"]["components"]}


def attach_trace(state: AgentState) -> dict:
    """Nœud final de consolidation : attache la trace multi-agents et les latences au résultat.

    Objectif :
        Produire une trace uniforme ``agent_trace`` (liste d'étapes ``{agent, role, decision,
        duration_s}``) et une liste dédupliquée ``timings["components"]`` consommées par
        l'interface Streamlit pour afficher le cheminement multi-agents et le profil de latence.
    """
    res = dict(state.get("result") or {})
    if "agent_trace" in res:
        return {}
    trace = list(state.get("agent_trace") or [])
    route = state.get("route")
    state_timings = list(state.get("timings") or [])
    res_components = list((res.get("timings") or {}).get("components") or [])
    # Évite la duplication si `res_components` inclut déjà le préfixe `state_timings`
    if res_components and state_timings and res_components[:len(state_timings)] == state_timings:
        merged_timings = res_components
    else:
        merged_timings = [*state_timings, *res_components]
    res["timings"] = {"components": merged_timings}
    labels = {
        "triage_agent": ("Triage Agent", "Conversation & orientation", ("Triage",)),
        "rag_agent": ("RAG Agent", "Documentation multimodale", ("RAG ·", "Synthèse LLM ·")),
        "mcp_agent": ("MCP Agent", "Registre GMAO/MCP", ("MCP ·",)),
    }
    if route in labels:
        name, role, prefixes = labels[route]
        agent_duration = round(sum(
            item["duration_s"] for item in merged_timings if item["component"].startswith(prefixes)
        ), 3)
        trace.append({"agent": name, "role": role, "decision": res.get("status", "done"), "duration_s": agent_duration})
    res["agent_trace"] = trace
    return {"result": res, "agent_trace": trace, "timings": merged_timings}


# --- Assemblage et compilation du graphe superviseur LangGraph ---
# Topologie :
#   orchestrator --[triage_agent]--> triage_agent --[rag_agent]--> rag_agent
#                --[rag_agent]-----> rag_agent    --[rag_and_mcp]-> orchestrator_merge_mcp -> END
#                --[mcp_agent]-----> mcp_agent    ----------------> attach_trace -> END
#                --[rag_and_mcp]---> rag_agent    --[sinon]-------> attach_trace -> END
graph = StateGraph(AgentState)
graph.add_node("orchestrator", orchestrator)
graph.add_node("triage_agent", triage_agent)
graph.add_node("rag_agent", rag_agent)
graph.add_node("mcp_agent", mcp_agent)
graph.add_node("orchestrator_merge_mcp", orchestrator_merge_mcp)
graph.add_node("attach_trace", attach_trace)

graph.set_entry_point("orchestrator")
graph.add_conditional_edges(
    "orchestrator",
    orchestrator_route,
    {
        "triage_agent": "triage_agent",
        "rag_agent": "rag_agent",
        "mcp_agent": "mcp_agent",
        "rag_and_mcp": "rag_agent",
    },
)
graph.add_conditional_edges("triage_agent", after_triage, ["rag_agent", "attach_trace"])
graph.add_edge("mcp_agent", "attach_trace")
graph.add_conditional_edges("rag_agent", after_rag, ["orchestrator_merge_mcp", "attach_trace"])
graph.add_edge("orchestrator_merge_mcp", END)
graph.add_edge("attach_trace", END)
# Checkpointer InMemorySaver : conserve l'état suspendu d'un thread lors d'un `interrupt()`
# (approbation humaine de ticket dans `mcp_workflow.py`) ; les threads terminés sont purgés.
app = graph.compile(checkpointer=InMemorySaver())


if __name__ == "__main__":
    # Mode CLI interactif pour tests/démonstration sans Streamlit (avec authentification masquée)
    import logging
    from getpass import getpass

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    token = getpass("Code MaintiDoc : ")
    authenticate(token)
    previous = None
    messages = []
    while message := input("\nMaintiDoc (Entrée pour quitter, /nouveau pour recommencer) > ").strip():
        if message == "/nouveau":
            previous = None
            messages.clear()
            continue
        # Fusionne une réponse de clarification avec la question précédente en attente
        question, _ = merge_clarification(previous, message, None)
        try:
            response = ask_from_terminal(app, question, token=token, chat_history=recent_dialogue(messages))
        except (ValueError, PermissionError) as error:
            print(error)
            continue
        # Historique CLI borné aux 14 derniers éléments + le tour courant
        messages = [*messages[-14:], ("user", message), ("assistant", response)]
        if response["status"] == "needs_clarification" and not response.get("restart"):
            previous = {"question": question, "photo": None}
        elif not social_intent(message):
            previous = None
        print(json.dumps(response, ensure_ascii=False, indent=2))
