"""Serveur MCP (Model Context Protocol) local pour le registre de maintenance de MaintiDoc.

Rôle dans MaintiDoc/SIMANDOC :
    Expose les trois outils métier du registre GMAO fictif (`get_equipment_history`,
    `get_open_tickets`, `create_ticket`) via le protocole standard MCP (transport stdio) et
    garantit toutes les garanties de sécurité côté serveur (statut : actif cœur).

Position dans l'architecture et la feuille de route :
    - Étape 5 : intégration MCP, workflow Human-in-the-Loop (HITL) avec approbation humaine
      scellée cryptographiquement (expiration 5 minutes), idempotence anti-doublon par transaction
      SQLite atomique (`BEGIN IMMEDIATE`), et chiffrement au repos des tickets.
    - Étape 6-7 : purges de rétention (`MAINTIDOC_RETENTION_DAYS`), tests d'attaque (falsification
      de brouillon, rejeu, élévation de privilèges) dans `tests/test_policy.py` et `tests/test_workflows.py`.

Fichiers appelants :
    - `scripts/check_mcp_history.py` (lance ce module en sous-processus `python -m maintidoc.mcp_server`)
    - `scripts/mcp_workflow.py` et `scripts/live_call.py` (appellent directement `issue_approval`)
    - `tests/test_policy.py`, `tests/test_workflows.py`, `scripts/benchmark_controls.py`

Dépendances :
    - Internes : `maintidoc.private_storage` (DPAPI/Fernet), `maintidoc.security` (RBAC, audit, SHA-256).
    - Bibliothèque standard : `sqlite3` (persistance ACID embarquée), `json`, `time`, `uuid`, `contextlib`.
    - Externe (import paresseux dans `main`) : `mcp.server.mcpserver.MCPServer` (SDK officiel MCP).

Principales fonctionnalités :
    - Lecture filtrée par RBAC de l'historique et des tickets ouverts (fusion fixture JSON + SQLite chiffré).
    - Émission d'un jeton d'approbation lié à `(operation_id, actor, empreinte SHA-256 du brouillon)`
      avec durée de vie stricte de 300 secondes (5 minutes).
    - Création de ticket idempotente et atomique : un rejeu renvoie `already_created` avec le
      même `ticket_id` sans créer de doublon ; toute modification du brouillon bloque l'écriture.
    - Effacement sécurisé (`PRAGMA secure_delete = ON`) et purge automatique des approbations expirées.

Moment d'intervention dans le cycle de vie :
    1) Lors d'une consultation de registre (historique / tickets ouverts) déclenchée par le MCP Agent.
    2) Après validation humaine explicite (`issue_approval`), puis exécution de `create_ticket` à la
       reprise du graphe LangGraph (`Command(resume=...)`).
"""

# Variables d'environnement de configuration (MAINTIDOC_DB, MAINTIDOC_FIXTURE, MAINTIDOC_MCP_CREDENTIAL, rétention).
import os
# Journalisation des événements d'audit et réduction du bruit des logs internes du SDK MCP.
import logging
# Lecture du registre de démonstration JSON et sérialisation canonique des brouillons.
import json
# Base relationnelle locale ACID avec verrous de transaction `BEGIN IMMEDIATE` pour l'idempotence.
import sqlite3
# Horodatage UNIX (secondes) pour l'expiration des approbations (300 s) et la politique de rétention.
import time
# Fermeture déterministe des connexions SQLite (`with closing(connect()) as db, db:`).
from contextlib import closing
from pathlib import Path
# Génération d'identifiants uniques imprévisibles pour les tickets créés (`TKT-<uuid4>`).
from uuid import uuid4

from maintidoc.private_storage import decrypt_text, encrypt_text
from maintidoc.security import audit, config_path, digest, tool_actor, validate_draft

# Répertoire racine `data/` contenant le registre de démonstration en lecture seule (`maintenance_db.json`).
DATA_DIR = Path(__file__).resolve().parents[2] / "data"



def register() -> dict:
    """Charge le registre de maintenance de référence (fixture JSON en lecture seule).

    Retour :
        dict : dictionnaire contenant les listes `history` et `tickets` pré-remplies.
    """
    return json.loads(Path(os.environ.get("MAINTIDOC_FIXTURE", str(DATA_DIR / "maintenance_db.json"))).read_text(encoding="utf-8"))


def connect() -> sqlite3.Connection:
    """Ouvre la base SQLite locale des approbations et tickets chiffrés, et initialise son schéma.

    Garanties techniques et sécurité :
        - `timeout=3` : absorbe les contentions brèves entre processus concurrents.
        - `PRAGMA secure_delete = ON` : écrase par des zéros les pages libérées après `DELETE`
          (purge RGPD / rétention effective sur disque).
        - Les colonnes `title` et `description` sont stockées en `BLOB` chiffré (DPAPI ou Fernet).
        - La table `approvals` ne stocke que `token_hash` (empreinte SHA-256 du jeton d'approbation)
          et `draft_json` (empreinte SHA-256 du brouillon canonique), jamais les secrets en clair.

    Retour :
        sqlite3.Connection : connexion configurée avec `row_factory = sqlite3.Row`.
    """
    path = Path(os.environ.get("MAINTIDOC_DB", str(config_path().parent / "maintenance_mcp.sqlite3")))
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=3)
    db.row_factory = sqlite3.Row
    # Active l'écrasement à zéro des octets supprimés lors des purges d'approbations ou de tickets.
    db.execute("PRAGMA secure_delete = ON")
    db.execute("""
        CREATE TABLE IF NOT EXISTS approvals (
            token_hash TEXT PRIMARY KEY, actor TEXT NOT NULL, draft_json TEXT NOT NULL,
            expires_at INTEGER NOT NULL, ticket_id TEXT
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS tickets (
            ticket_id TEXT PRIMARY KEY, equipment_id TEXT NOT NULL,
            title BLOB NOT NULL, description BLOB NOT NULL, status TEXT NOT NULL,
            approved_by TEXT NOT NULL, created_at INTEGER NOT NULL
        )
    """)
    return db


def purge_expired(db, now):
    """Supprime les approbations expirées non consommées et applique la rétention des anciens tickets.

    Paramètres :
        db (sqlite3.Connection) : connexion active (appelée à l'intérieur d'une transaction).
        now (int) : horodatage UNIX courant en secondes.

    Fonctionnement :
        - Efface toujours les approbations sans `ticket_id` dont `expires_at <= now` (TTL 5 min).
        - Si `MAINTIDOC_RETENTION_DAYS > 0` (ex. 30 jours en déploiement Docker), supprime les
          tickets plus vieux que la date limite ainsi que leurs lignes d'approbation associées.
    """
    db.execute("DELETE FROM approvals WHERE ticket_id IS NULL AND expires_at <= ?", (now,))
    days = int(os.environ.get("MAINTIDOC_RETENTION_DAYS", "0"))
    if days <= 0:
        return
    cutoff = now - days * 86400
    db.execute(
        """DELETE FROM approvals
           WHERE ticket_id IN (SELECT ticket_id FROM tickets WHERE created_at <= ?)""",
        (cutoff,),
    )
    db.execute("DELETE FROM tickets WHERE created_at <= ?", (cutoff,))


def encode_draft(equipment_id: str, title: str, description: str) -> str:
    """Produit une représentation JSON canonique et déterministe d'un brouillon de ticket.

    Justification technique :
        `sort_keys=True` et `ensure_ascii=False` garantissent qu'un même brouillon produit
        toujours exactement la même chaîne, et donc la même empreinte SHA-256 lors de l'émission
        (`issue_approval`) puis de la vérification (`create_ticket`).
    """
    return json.dumps(
        {"equipment_id": equipment_id, "title": title, "description": description},
        sort_keys=True, ensure_ascii=False,
    )


def issue_approval(draft: dict, token: str, operation_id: str) -> str:
    """Émet et enregistre une approbation humaine valable 5 minutes pour un brouillon exact.

    Étapes clés :
        1. Valide le format du brouillon (`validate_draft`) et les droits MCP `create_ticket` de l'acteur.
        2. Scelle le contenu exact du brouillon via son empreinte SHA-256 (`encoded`).
        3. Dérive un jeton d'approbation déterministe à partir de `(operation_id, actor.name, encoded)` :
           si le client clique deux fois sur la même opération, il obtient le même jeton (`INSERT OR IGNORE`),
           garantissant l'idempotence de bout en bout.
        4. Enregistre en SQLite uniquement le hash du jeton (`digest(approval_token)`) avec une
           échéance de +300 secondes (5 minutes).

    Paramètres :
        draft (dict) : dictionnaire `{equipment_id, title, description}` approuvé par le technicien.
        token (str) : jeton personnel MaintiDoc de l'approbateur.
        operation_id (str) : identifiant unique de la demande en cours (anti-doublon / idempotence).

    Retour :
        str : jeton d'approbation hexadécimal (64 caractères) à transmettre à `create_ticket`.

    Appelants :
        `scripts/mcp_workflow.py` (`resume_ticket`), `scripts/live_call.py`, `tests/`.
    """
    validate_draft(**draft)
    actor = tool_actor("create_ticket", draft["equipment_id"], token)
    encoded = digest(encode_draft(**draft))
    # Liaison cryptographique : l'approbation ne vaut que pour cette opération, cet acteur et ce brouillon précis.
    approval_token = digest(json.dumps([operation_id, actor.name, encoded]))
    with closing(connect()) as db, db:
        purge_expired(db, int(time.time()))
        # INSERT OR IGNORE préserve l'état existant (et un éventuel ticket_id déjà créé) en cas de double-clic.
        db.execute(
            "INSERT OR IGNORE INTO approvals (token_hash, actor, draft_json, expires_at) VALUES (?, ?, ?, ?)",
            (digest(approval_token), actor.name, encoded, int(time.time()) + 300),
        )
    audit("ticket_approval", actor)
    return approval_token


def caller(tool, equipment_id):
    """Authentifie et autorise l'appelant MCP à partir du jeton transmis dans l'environnement du sous-processus.

    Note sécurité :
        Le jeton est injecté par le client stdio (`scripts/check_mcp_history.py`) via la variable
        `MAINTIDOC_MCP_CREDENTIAL` plutôt que dans les arguments d'outil visibles par un LLM.
    """
    return tool_actor(tool, equipment_id, os.environ.get("MAINTIDOC_MCP_CREDENTIAL", ""))


def get_equipment_history(equipment_id: str) -> list[dict]:
    """Lire l'historique de l'équipement."""
    # Vérification RBAC + famille d'équipement côté serveur avant toute lecture.
    caller("get_equipment_history", equipment_id)
    # Projection explicite sur une liste blanche de champs pour éviter toute fuite de champs internes.
    fields = ("ticket_id", "equipment_id", "date", "note")
    return [
        {key: row[key] for key in fields}
        for row in register()["history"] if row["equipment_id"] == equipment_id
    ]


def get_open_tickets(equipment_id: str) -> list[dict]:
    """Lire les tickets ouverts de l'équipement."""
    # Vérification RBAC + famille d'équipement côté serveur.
    caller("get_open_tickets", equipment_id)
    fields = ("ticket_id", "equipment_id", "title", "description", "status")
    # 1) Tickets ouverts provenant du jeu de données de référence (fixture JSON).
    existing = [
        {key: row[key] for key in fields if key in row}
        for row in register()["tickets"]
        if row["equipment_id"] == equipment_id and row["status"] == "open"
    ]
    # 2) Tickets créés dynamiquement dans SQLite (purgés si expirés, puis déchiffrés à la volée).
    with closing(connect()) as db, db:
        purge_expired(db, int(time.time()))
        created = db.execute(
            "SELECT ticket_id, equipment_id, title, description, status FROM tickets WHERE equipment_id = ? AND status = 'open' ORDER BY rowid",
            (equipment_id,),
        ).fetchall()
    return existing + [
        {**dict(row), "title": decrypt_text(row["title"]), "description": decrypt_text(row["description"])}
        for row in created
    ]


def create_ticket(
    equipment_id: str, title: str, description: str, approval_token: str
) -> dict:
    """Créer le ticket dont le contenu exact a été approuvé."""
    # 1) Contrôle d'identité, de rôle (écriture autorisée) et de famille d'équipement côté serveur.
    actor = caller("create_ticket", equipment_id)
    validate_draft(equipment_id, title, description)
    # Un jeton SHA-256 hexadécimal valide fait toujours exactement 64 caractères.
    if len(approval_token) != 64:
        audit("ticket_creation", actor, "blocked")
        return {"status": "blocked", "reason": "Approbation invalide."}
    key = digest(approval_token)
    draft = digest(encode_draft(equipment_id, title, description))
    with closing(connect()) as db, db:
        # BEGIN IMMEDIATE acquiert un verrou d'écriture dès le début de la transaction :
        # empêche toute condition de course (race condition) si deux requêtes parallèles
        # tentent de consommer simultanément la même approbation (garantie stricte d'idempotence).
        db.execute("BEGIN IMMEDIATE")
        purge_expired(db, int(time.time()))
        approval = db.execute(
            "SELECT * FROM approvals WHERE token_hash = ?", (key,)
        ).fetchone()
        # Vérifie simultanément l'existence de l'approbation, l'identité de l'approbateur
        # et l'intégrité exacte du brouillon (toute altération d'un caractère bloque la création).
        if (
            approval is None
            or approval["actor"] != actor.name
            or approval["draft_json"] != draft
        ):
            audit("ticket_creation", actor, "blocked")
            return {"status": "blocked", "reason": "Approbation invalide pour ce brouillon."}
        # Gestion idempotente du rejeu : si un ticket a déjà été créé pour cette approbation
        # (ex. retry réseau), on renvoie le ticket existant sans recréer de doublon.
        if approval["ticket_id"]:
            audit("ticket_creation", actor, "replay")
            return {"status": "already_created", "ticket_id": approval["ticket_id"]}
        # Contrôle de la fenêtre de validité de 5 minutes (300 s).
        if approval["expires_at"] <= int(time.time()):
            audit("ticket_creation", actor, "blocked")
            return {"status": "blocked", "reason": "Approbation expirée."}

        # Création atomique du ticket chiffré au repos + liaison de son ID sur l'approbation.
        ticket_id = f"TKT-{uuid4().hex}"
        db.execute(
            "INSERT INTO tickets VALUES (?, ?, ?, ?, 'open', ?, ?)",
            (ticket_id, equipment_id, encrypt_text(title), encrypt_text(description), actor.name, int(time.time())),
        )
        db.execute("UPDATE approvals SET ticket_id = ? WHERE token_hash = ?", (ticket_id, key))

    audit("ticket_creation", actor, "created")
    return {"status": "created", "ticket_id": ticket_id}


def main():
    """Démarre le serveur MCP sur transport stdio en enregistrant uniquement les 3 outils autorisés.

    Note technique :
        L'import de `MCPServer` est placé ici (import paresseux) afin que les tests unitaires
        et `issue_approval()` puissent importer ce module sans nécessiter l'initialisation complète
        du serveur MCP. Le niveau de log du logger `mcp` est fixé à CRITICAL pour ne pas polluer
        le flux JSON-RPC sur stdio.
    """
    from mcp.server.mcpserver import MCPServer

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("mcp").setLevel(logging.CRITICAL)
    server = MCPServer("MaintiDoc-Maintenance-MCP")
    # Seules ces trois fonctions sont exposées comme outils MCP ; `issue_approval` reste strictement hors MCP.
    for action in (get_equipment_history, get_open_tickets, create_ticket):
        server.tool()(action)
    server.run()


if __name__ == "__main__":
    main()
