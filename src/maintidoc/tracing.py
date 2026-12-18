"""Observabilité LangSmith (endpoint UE, adressage d'agent, propagation inter-processus et masquage des secrets).

Rôle dans MaintiDoc/SIMANDOC :
    Couche d'observabilité distribuée opt-in (statut : optionnel observabilité, désactivé par
    défaut pour la confidentialité). Permet de tracer de bout en bout une requête multi-agents
    dans LangSmith (hébergé sur le endpoint européen `LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com`),
    y compris à travers la frontière de sous-processus vers `scripts/rag_worker.py`, tout en
    expurgeant systématiquement les secrets, jetons et blobs binaires d'images avant envoi.

Position dans l'architecture et la feuille de route :
    - Étape 4 & 5 : relie dans un même arbre de spans (RunTree) l'orchestrateur LangGraph,
      le Triage Agent (`ask_triage`), le sous-processus `rag_worker.py` et les sessions `live_call.py`.
    - Étape 6 : facilite l'audit de latence, le diagnostic d'erreurs RAG et l'évaluation qualité.

Fichiers appelants :
    - `src/maintidoc/conversation.py` (`safe_trace_inputs`)
    - `scripts/mcp_workflow.py` (`agent_tracing_context`)
    - `scripts/agent_graph.py` (`current_trace_headers` pour propager la trace vers `rag_worker.py`)
    - `scripts/rag_worker.py` (`agent_tracing_context`, `safe_trace_inputs`)
    - `scripts/live_call.py` (`agent_tracing_context`, `safe_trace_inputs`)

Dépendances :
    - Externe : `langsmith` (`tracing_context`, `get_current_run_tree`, `agent_address`).
    - Bibliothèque standard : `contextlib.nullcontext`, `os`, `typing.Any`.

Principales fonctionnalités :
    - Activation explicite double-condition (`LANGSMITH_TRACING=true` ET `LANGSMITH_API_KEY` non vide).
    - Rattachement des traces à une adresse d'agent LangSmith (`LANGSMITH_AGENT_ID` +
      `LANGSMITH_AGENT_ENVIRONMENT`) afin de séparer dev / démo / prod.
    - Propagation de contexte distribué W3C/LangSmith (`current_trace_headers`) entre processus
      parent (`agent_graph.py`) et worker enfant (`rag_worker.py`).
    - Filtre de confidentialité `safe_trace_inputs` (supprime tout champ contenant `token`, `key`,
      `secret`, `password`, `credential` et remplace les images binaires par leur taille).

Moment d'intervention dans le cycle de vie :
    Enveloppe toute la durée d'une requête dans `start_request()`, propage les en-têtes lors du
    lancement du sous-processus RAG, et nettoie les entrées de chaque span `@traceable`.
"""
# Gestionnaire de contexte neutre (`nullcontext`) utilisable comme bouchon sans surcoût.
from contextlib import nullcontext
# Lecture de la configuration LangSmith (activation, clé API, identifiant et environnement d'agent).
import os
from typing import Any

# SDK officiel LangSmith : gestion des contextes de trace et propagation des arbres d'exécution (`RunTree`).
import langsmith
from langsmith import get_current_run_tree, tracing_context


def tracing_enabled() -> bool:
    """Indique si le traçage LangSmith est explicitement activé ET muni d'une clé API.

    Note sécurité :
        Politique *opt-in* stricte : tant que `LANGSMITH_TRACING` n'est pas truthy (`1`/`true`/`yes`/`on`)
        et que `LANGSMITH_API_KEY` n'est pas présent, aucune télémétrie ne quitte la machine.
    """
    flag = os.environ.get("LANGSMITH_TRACING", "").strip().casefold()
    if flag not in {"1", "true", "yes", "on"}:
        return False
    return bool(os.environ.get("LANGSMITH_API_KEY", "").strip())


def agent_tracing_context(
    *,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    parent: Any = None,
):
    """Construit un gestionnaire de contexte LangSmith rattaché à l'agent SIMANDOC configuré.

    Paramètres :
        tags (list[str] | None) : étiquettes de filtrage (ex. canal Web/Telegram, fournisseur LLM).
        metadata (dict[str, Any] | None) : métadonnées non sensibles (rôle, modèle, version prompt).
        parent (Any) : en-têtes de trace parent (propagés depuis `agent_graph.py` vers `rag_worker.py`)
            pour rattacher les spans du sous-processus sous la même trace racine.

    Retour :
        ContextManager : `tracing_context(enabled=True, ...)` si actif, sinon `tracing_context(enabled=False)`
        (qui garantit la désactivation complète même si le SDK détectait une variable implicite).
    """
    if not tracing_enabled():
        return tracing_context(enabled=False)
    kwargs: dict[str, Any] = {"enabled": True}
    agent_id = os.environ.get("LANGSMITH_AGENT_ID", "").strip()
    agent_env = os.environ.get("LANGSMITH_AGENT_ENVIRONMENT", "").strip()
    # Associe la trace à l'agent dédié sur le tableau de bord LangSmith (ex. endpoint UE).
    if agent_id and agent_env and hasattr(langsmith, "agent_address"):
        kwargs["address"] = langsmith.agent_address(agent_id, agent_env)
    if tags:
        kwargs["tags"] = list(tags)
    if metadata:
        kwargs["metadata"] = dict(metadata)
    if parent:
        kwargs["parent"] = parent
    return tracing_context(**kwargs)


def current_trace_headers() -> dict[str, str]:
    """Capture les en-têtes W3C/LangSmith du span courant pour la propagation inter-processus.

    Objectif :
        `scripts/rag_worker.py` tourne dans un sous-processus isolé ; lui transmettre ces en-têtes
        permet de reconstruire un unique arbre de trace continu de l'interface jusqu'à Qdrant et Ollama.

    Retour :
        dict[str, str] : dictionnaire d'en-têtes `langsmith-trace` / `baggage`, ou `{}` si inactif.
    """
    if not tracing_enabled():
        return {}
    try:
        run_tree = get_current_run_tree()
        if run_tree is not None:
            return dict(run_tree.to_headers())
    except Exception:
        pass
    return {}


def safe_trace_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """Expurge les secrets, jetons et images binaires des entrées de span avant envoi à LangSmith.

    Règles de masquage (confidentialité & conformité) :
        1. Supprime intégralement toute clé dont le nom contient `token`, `key`, `secret`,
           `password` ou `credential` (aucun code MaintiDoc ni clé API ne peut fuiter).
        2. Remplace les champs multimodaux (`photo`, `images`, `user_photo`) par un marqueur de
           taille (`<N bytes>`, `<N images>`, `<present>` ou `None`) afin de ne jamais envoyer
           d'octets de photos terrain dans les journaux d'observabilité.

    Paramètres :
        inputs (dict[str, Any]) : dictionnaire brut des arguments capturés par `@traceable`.

    Retour :
        dict[str, Any] : copie assainie prête pour la sérialisation LangSmith.
    """
    cleaned: dict[str, Any] = {}
    for key, value in inputs.items():
        low = key.lower()
        # Filtrage par sous-chaîne sur le nom de paramètre pour ne manquer aucun secret composé (ex. api_key, approval_token).
        if any(s in low for s in ("token", "key", "secret", "password", "credential")):
            continue
        if low in {"photo", "images", "user_photo"}:
            if isinstance(value, (bytes, bytearray)):
                cleaned[key] = f"<{len(value)} bytes>"
            elif isinstance(value, list):
                cleaned[key] = f"<{len(value)} images>"
            elif value is not None:
                cleaned[key] = "<present>"
            else:
                cleaned[key] = None
            continue
        cleaned[key] = value
    return cleaned


def noop_context():
    """Retourne un gestionnaire de contexte neutre (`nullcontext`) lorsqu'aucune instrumentation n'est requise."""
    return nullcontext()
