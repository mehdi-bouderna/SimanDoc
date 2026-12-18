"""API REST FastAPI authentifiée en lecture seule pour interroger MaintiDoc.

Statut du fichier : Rétrocompatibilité / Minimal (exposition HTTP REST secondaire en lecture
seule ; l'interface principale avec validation humaine Human-in-the-Loop des tickets reste
l'application Streamlit ``app.py``).

Position dans l'architecture globale MaintiDoc :
    Couche d'exposition HTTP optionnelle au-dessus des Étapes 3, 4 et 5 (graphe multi-agents
    ``agent_graph.app`` piloté via ``mcp_workflow.start_request``).

Appelants :
    Serveur ASGI (ex. : ``uvicorn scripts.api:app``), scripts d'intégration ou clients HTTP
    authentifiés par en-tête ``Authorization: Bearer <token>``.

Dépendances principales :
    - ``fastapi`` (``FastAPI``, ``Depends``, ``HTTPException``, ``HTTPBearer``) : framework API
      REST asynchrone/synchrone avec injection de dépendances et documentation OpenAPI.
    - ``pydantic`` (``BaseModel``, ``ConfigDict``, ``Field``) : validation stricte du corps JSON.
    - ``agent_graph.app`` : graphe LangGraph compilé.
    - ``mcp_workflow.start_request`` : point d'entrée sécurisé (quotas, audit, budget temps).
    - ``maintidoc.conversation.select_route`` & ``maintidoc.security`` : routage et authentification.

Choix de sécurité important :
    Cette API REST refuse explicitement toute création de ticket (HTTP ``403 Forbidden`` sur la
    route ``prepare_ticket``) afin de préserver la garantie Human-in-the-Loop : aucune écriture
    dans la GMAO ne peut être déclenchée sans l'écran d'approbation explicite dans Streamlit.
"""
# Bibliothèque standard : annotations enrichies utilisées par FastAPI pour l'injection `Depends`
from typing import Annotated

# FastAPI :
# - FastAPI       : instance de l'application ASGI exposant les routes REST
# - Depends       : mécanisme d'injection de dépendances (ici la vérification du jeton Bearer)
# - HTTPException : traduction propre des refus de sécurité/validation en codes HTTP normalisés
from fastapi import Depends, FastAPI, HTTPException
# Schéma de sécurité HTTP Bearer (RFC 6750) ; auto_error=False permet de renvoyer un message
# 401 personnalisé et homogène via notre propre dépendance `authenticated_token`.
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
# Pydantic v2 : validation stricte du payload d'entrée JSON (extra="forbid" + borne de longueur)
from pydantic import BaseModel, ConfigDict, Field

# Graphe multi-agents LangGraph compilé (Orchestrator -> Triage / RAG / MCP)
from agent_graph import app as graph
# Routeur déterministe utilisé ici pour bloquer en amont la route d'écriture `prepare_ticket`
from maintidoc.conversation import select_route
# Limite de longueur de question (3 000 car.) et authentification par jeton MaintiDoc
from maintidoc.security import QUESTION_LIMIT, authenticate
# Point d'entrée gouverné (quotas, audit, budget temps, isolation de session)
from mcp_workflow import start_request

# Déclaration de l'application FastAPI et du schéma d'authentification Bearer
app = FastAPI(title="MaintiDoc", version="1.0.0")
bearer = HTTPBearer(auto_error=False)


class Query(BaseModel):
    """Corps JSON attendu sur ``POST /v1/query``.

    ``extra="forbid"`` rejette tout champ non déclaré (protection contre le *mass assignment* et
    les tentatives d'injection de paramètres internes comme ``provider`` ou ``owner``).
    """

    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=QUESTION_LIMIT)


def authenticated_token(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]):
    """Dépendance FastAPI extrayant et vérifiant le jeton HTTP Bearer.

    Objectif :
        Garantir qu'aucune requête non authentifiée n'atteint le graphe multi-agents.

    Paramètres :
        credentials : objet ``HTTPAuthorizationCredentials`` injecté par ``HTTPBearer``.

    Retour :
        str : jeton brut validé, transmis ensuite à ``start_request()``.

    Exceptions possibles :
        - ``HTTPException(401)`` avec en-tête standard ``WWW-Authenticate: Bearer`` si le jeton
          est absent ou invalide.
    """
    token = credentials.credentials if credentials else ""
    try:
        authenticate(token)
    except PermissionError:
        raise HTTPException(401, "Authentification requise.", headers={"WWW-Authenticate": "Bearer"}) from None
    return token


@app.get("/health")
def health():
    """Sonde de disponibilité (healthcheck) non authentifiée pour supervision ou déploiement."""
    return {"status": "ok"}


@app.post("/v1/query")
def query(body: Query, token: Annotated[str, Depends(authenticated_token)]):
    """Soumet une requête en lecture seule (Triage, RAG documentaire ou lecture GMAO MCP).

    Objectif :
        Exécuter ``start_request(graph, ...)`` pour les requêtes en lecture seule et traduire les
        exceptions métier/sécurité en codes de statut HTTP standards.

    Paramètres :
        body (Query) : JSON validé contenant ``question``.
        token (str) : jeton Bearer validé par la dépendance ``authenticated_token``.

    Retour :
        dict : dictionnaire ``result`` produit par le graphe multi-agents.

    Codes HTTP d'erreur possibles :
        - ``401 Unauthorized`` : jeton invalide ou révoqué.
        - ``403 Forbidden`` : tentative de création de ticket (réservée au HITL Streamlit) ou
          refus RBAC (``reply["status"] == "denied"``).
        - ``422 Unprocessable Entity`` : question invalide (ex. : vide après ``strip()``).
        - ``429 Too Many Requests`` : quota de requêtes de l'utilisateur dépassé.
    """
    question = body.question.strip()
    # Sécurité Human-in-the-Loop : interdit l'écriture de ticket via l'API stateless REST
    if select_route({"question": question}) == "prepare_ticket":
        raise HTTPException(403, "Utilisez Streamlit pour approuver un brouillon de ticket.")
    try:
        output, _ = start_request(graph, question, token=token)
    except ValueError as error:
        # Distingue les dépassements de quota (429) des autres erreurs de validation (422)
        status = 429 if str(error).startswith("Limite de") else 422
        raise HTTPException(status, str(error)) from None
    except PermissionError:
        raise HTTPException(401, "Authentification requise.", headers={"WWW-Authenticate": "Bearer"}) from None
    reply = output["result"]
    if reply["status"] == "denied":
        raise HTTPException(403, reply["answer"])
    return reply
