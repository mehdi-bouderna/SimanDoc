"""Client MCP asynchrone sur transport ``stdio`` pour interroger le serveur GMAO MaintiDoc.

Statut du fichier : Actif cœur (couche client MCP exécutée en ligne à chaque consultation
d'historique, lecture de tickets ouverts ou création de ticket approuvé).

Position dans l'architecture globale MaintiDoc :
    Étape 5 — Intégration sécurisée du **Model Context Protocol (MCP)**.
    Rôle dans l'architecture standard **Host / Client / Server** de MCP :
      - **Host**   : ``scripts/agent_graph.py`` et ``scripts/mcp_workflow.py`` (orchestration).
      - **Client** : ce module (``check_mcp_history.py``), qui instancie ``mcp.Client`` et
        sérialise les appels d'outils en JSON-RPC 2.0.
      - **Server** : ``python -m maintidoc.mcp_server``, lancé en sous-processus isolé via le
        transport **stdio** (communication sur ``stdin``/``stdout``, aucun port TCP ouvert).

Appelants :
    - ``scripts/mcp_workflow.py`` (``read_history``, ``read_open_tickets``,
      ``submit_approved_ticket``) via ``asyncio.run(...)``.
    - Exécution CLI directe de diagnostic (``if __name__ == "__main__"``).

Dépendances principales :
    - ``asyncio`` : programmation asynchrone et gestion stricte du délai via ``asyncio.timeout``.
    - ``mcp`` (``Client``, ``StdioServerParameters``) : SDK officiel Model Context Protocol qui
      encapsule la session JSON-RPC 2.0 et le cycle de vie du sous-processus ``stdio``.
    - ``maintidoc.security`` (``MCP_SECONDS``, ``credential``, ``remaining_budget``) : budget de
      timeout (10 s par défaut) et jeton d'authentification propagé par ``ContextVar``.

Mesures de sécurité clés :
    1. **Liste blanche stricte d'outils** côté client (seuls 3 outils GMAO autorisés).
    2. **Isolation de l'environnement** (principe du moindre privilège) : le sous-processus MCP ne
       reçoit jamais les clés API Cloud (Groq, Azure, Cloudflare, Roboflow) présentes dans le
       processus parent, uniquement ``MAINTIDOC_MCP_CREDENTIAL`` et les variables techniques
       nécessaires à la base GMAO.
    3. **Timeout strict (10 s)** avec marge réservée (7 s) pour le nettoyage protégé du sous-processus.
"""
# Bibliothèque standard : boucle événementielle asynchrone et gestionnaire `asyncio.timeout`
import asyncio
# Bibliothèque standard : décodage des réponses texte JSON retournées par les outils MCP
import json
# Bibliothèque standard : lecture sélective (liste blanche) des variables d'environnement
import os
# Bibliothèque standard : chemin de l'interpréteur Python courant (`sys.executable`)
import sys
# Bibliothèque standard : calcul du répertoire racine du projet pour `cwd` du serveur MCP
from pathlib import Path

# SDK officiel Model Context Protocol (MCP) :
# - Client : gère le handshake MCP (initialize), la session JSON-RPC 2.0 (ClientSession) et
#   l'appel asynchrone `call_tool()` au-dessus du transport stdio (`stdio_client`).
# - StdioServerParameters : décrit la commande, les arguments, le cwd et l'env du serveur MCP.
from mcp import Client, StdioServerParameters

# Constante de timeout MCP (10 s), ContextVar du jeton utilisateur et calcul du budget restant
from maintidoc.security import MCP_SECONDS, credential, remaining_budget


# Racine du projet utilisée comme répertoire de travail (`cwd`) du serveur MCP
ROOT = Path(__file__).resolve().parents[1]


async def call_tool(name: str, arguments: dict) -> dict:
    """Appelle un outil MCP autorisé sur le serveur GMAO via JSON-RPC sur ``stdio``.

    Objectif :
        Exécuter de manière isolée, authentifiée et bornée dans le temps un unique outil du
        serveur ``maintidoc.mcp_server`` et normaliser son résultat en dictionnaire Python.

    Paramètres :
        name (str) : nom exact de l'outil MCP (doit figurer dans la liste blanche :
            ``get_equipment_history``, ``get_open_tickets``, ``create_ticket``).
        arguments (dict) : paramètres JSON de l'outil (ex. : ``{"equipment_id": "SIMATIC-S7-02"}``
            ou brouillon + ``approval_token`` pour ``create_ticket``).

    Retour :
        dict : payload structuré retourné par le serveur MCP (clé ``"result"`` pour les listes).

    Appelants :
        ``fetch_history()``, ``fetch_open_tickets()`` et ``submit_ticket()``.

    Exceptions possibles :
        - ``ValueError`` : si ``name`` ne figure pas dans la liste blanche côté client.
        - ``TimeoutError`` : si le budget temps MCP (``MCP_SECONDS`` = 10 s) est dépassé.
        - ``RuntimeError`` : si le serveur signale ``result.is_error`` ou renvoie un format
          JSON inattendu.

    Justification technique :
        Le SDK MCP protège (``shield``) la phase de fermeture du sous-processus contre
        l'annulation asyncio. On réserve donc ``cleanup_margin = 7`` secondes au-dessus du budget
        ``MCP_SECONDS`` afin que l'arrêt propre du processus fils ne fasse pas déborder le budget
        global de la requête parente.
    """
    # 1. Liste blanche stricte côté client (défense en profondeur côté Host/Client avant tout I/O)
    if name not in {"get_equipment_history", "get_open_tickets", "create_ticket"}:
        raise ValueError("Outil MCP indisponible.")
    # 2. Construction d'un environnement minimaliste (principe du moindre privilège) :
    # on ne transmet que le jeton d'authentification utilisateur et les variables de stockage/Python.
    # Aucune clé API cloud (Groq/Azure/Cloudflare/Roboflow) ne fuite vers le serveur MCP.
    env = {"MAINTIDOC_MCP_CREDENTIAL": credential.get()}
    for key in ("MAINTIDOC_USERS_FILE", "MAINTIDOC_DB", "MAINTIDOC_FIXTURE",
                "MAINTIDOC_STORAGE_KEY_FILE", "MAINTIDOC_RETENTION_DAYS", "LOCALAPPDATA", "PYTHONPATH"):
        if key in os.environ:
            env[key] = os.environ[key]
    # 3. Paramètres du transport stdio : le serveur est lancé en sous-processus local sans port réseau
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "maintidoc.mcp_server"],
        cwd=str(ROOT),
        env=env,
    )
    # 4. Gestion du timeout asynchrone (10 s) avec marge de 7 s pour le cleanup protégé du SDK MCP
    # The SDK shields subprocess cleanup from cancellation; reserve time for it.
    cleanup_margin = 7
    left = remaining_budget(MCP_SECONDS + cleanup_margin)
    if left is not None:
        budget = left - cleanup_margin
        if budget <= 0:
            raise TimeoutError("Délai MCP dépassé.")
        async with asyncio.timeout(budget):
            async with Client(server) as client:
                result = await client.call_tool(name, arguments)
    else:
        async with Client(server) as client:
            result = await client.call_tool(name, arguments)
    # 5. Vérification du statut d'erreur JSON-RPC/MCP et normalisation du contenu retourné
    if result.is_error:
        raise RuntimeError(f"Échec de l'outil MCP {name}.")
    # FastMCP / MCP récent expose directement un dictionnaire validé dans `structured_content`
    if isinstance(result.structured_content, dict):
        return result.structured_content
    # Repli standard MCP : désérialisation d'un unique bloc de contenu de type "text" contenant du JSON
    if len(result.content) == 1 and result.content[0].type == "text":
        data = json.loads(result.content[0].text)
        if isinstance(data, dict):
            return data
        if isinstance(data, list):
            return {"result": data}
    raise RuntimeError(f"Format inattendu pour l'outil MCP {name}.")


async def fetch_history(equipment_id: str) -> list[dict]:
    """Récupère en lecture seule l'historique d'interventions GMAO d'un équipement via MCP.

    Paramètres :
        equipment_id (str) : identifiant normalisé de l'équipement (ex. : ``"SIMATIC-S7-02"``).

    Retour :
        list[dict] : liste chronologique des interventions enregistrées dans la base GMAO.
    """
    return (await call_tool("get_equipment_history", {"equipment_id": equipment_id}))["result"]


async def fetch_open_tickets(equipment_id: str) -> list[dict]:
    """Récupère en lecture seule la liste des tickets GMAO actuellement ouverts pour un équipement.

    Paramètres :
        equipment_id (str) : identifiant normalisé de l'équipement.

    Retour :
        list[dict] : liste des tickets au statut ouvert dans le registre MCP.
    """
    return (await call_tool("get_open_tickets", {"equipment_id": equipment_id}))["result"]


async def submit_ticket(draft: dict, token: str) -> dict:
    """Soumet un brouillon de ticket préalablement approuvé par un humain au serveur MCP.

    Paramètres :
        draft (dict) : brouillon validé (``equipment_id``, ``title``, ``description``).
        token (str) : jeton d'approbation cryptographique délivré par ``issue_approval()`` après
            validation explicite Human-in-the-Loop (garantit l'autorisation et l'idempotence).

    Retour :
        dict : résultat retourné par l'outil ``create_ticket`` (``status`` + ``ticket_id``).
    """
    data = await call_tool("create_ticket", {**draft, "approval_token": token})
    return data.get("result", data)


if __name__ == "__main__":
    # Mode de diagnostic rapide en ligne de commande pour tester la chaîne MCP stdio de bout en bout
    from getpass import getpass

    credential.set(getpass("Code MaintiDoc : "))
    print(asyncio.run(fetch_history("SIMATIC-S7-02")))
