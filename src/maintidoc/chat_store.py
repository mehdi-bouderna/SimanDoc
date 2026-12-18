"""Stockage SQLite chiffré et isolé par utilisateur pour l'historique des conversations SIMANDOC.

Rôle dans MaintiDoc/SIMANDOC :
    Persistance sécurisée de l'historique de chat Web/React (statut : actif cœur UI Web).
    Permet aux techniciens de retrouver, reprendre ou supprimer leurs conversations passées
    tout en garantissant deux propriétés critiques de sécurité :
    1) **Confidentialité au repos** : les titres, messages et payloads structurés (citations,
       traces d'agents) sont chiffrés en `BLOB` via `private_storage` (DPAPI Windows ou Fernet).
    2) **Isolation stricte multi-utilisateurs (anti-IDOR)** : chaque lecture, ajout, mise à jour
       ou suppression vérifie systématiquement que la conversation appartient bien à `actor_name`.

Position dans l'architecture et la feuille de route :
    - Étape 5 : persistance des échanges de la console Web (`scripts/web_api.py`).
    - Étape 7 : support de la rétention automatique (`MAINTIDOC_RETENTION_DAYS`), effacement
      sécurisé (`PRAGMA secure_delete = ON`) et clé Fernet en déploiement Docker.

Fichiers appelants :
    - `scripts/web_api.py` (endpoints REST `/api/conversations`, historique, suppression, reprise)
    - `tests/test_policy.py` (vérification du chiffrement au repos et de l'isolation entre comptes)

Dépendances :
    - Internes : `maintidoc.private_storage` (`encrypt_text`, `decrypt_text`),
      `maintidoc.security` (`config_path`).
    - Bibliothèque standard uniquement : `sqlite3`, `secrets` (IDs aléatoires non prédictibles),
      `json`, `os`, `time`, `contextlib.closing`, `pathlib.Path`.

Principales fonctionnalités :
    - Schéma relationnel à deux tables (`conversations`, `messages`) avec suppression en cascade
      (`ON DELETE CASCADE`) et index composites pour une pagination rapide par acteur.
    - Génération d'identifiants opaques (`conv_<24 hex>`, `msg_<24 hex>`) résistant à l'énumération.
    - CRUD complet (`create_conversation`, `list_conversations`, `append_message`,
      `update_message_payload`, `get_conversation_messages`, `delete_conversation`) + purge TTL.

Moment d'intervention dans le cycle de vie :
    À l'ouverture de session Web (liste des conversations), à chaque tour utilisateur/assistant
    (enregistrement des messages et mise à jour du payload après approbation de ticket) et lors
    de la suppression explicite par l'utilisateur.
"""
# Fermeture déterministe de la connexion SQLite après validation/annulation de la transaction.
from contextlib import closing
# Sérialisation JSON des métadonnées de réponse (citations, statut, trace multi-agents) avant chiffrement.
import json
import os
from pathlib import Path
# Identifiants aléatoires de 96 bits (`token_hex(12)`) empêchant toute énumération séquentielle d'IDs.
import secrets
# Base embarquée ACID sans serveur externe, avec clés étrangères et `secure_delete`.
import sqlite3
import time

from maintidoc.private_storage import decrypt_text, encrypt_text
from maintidoc.security import config_path


def db_path() -> Path:
    """Retourne le chemin de la base `chat_history.sqlite3` (surchargeable via `MAINTIDOC_CHAT_DB`)."""
    configured = os.environ.get("MAINTIDOC_CHAT_DB")
    if configured:
        return Path(configured)
    return config_path().parent / "chat_history.sqlite3"


def connect() -> sqlite3.Connection:
    """Ouvre la base SQLite d'historique, active les garde-fous PRAGMA et crée schéma + index.

    Garanties SQLite :
        - `PRAGMA secure_delete = ON` : remet à zéro les blocs disque libérés lors des suppressions.
        - `PRAGMA foreign_keys = ON` : indispensable en SQLite (désactivé par défaut !) pour que
          `ON DELETE CASCADE` supprime automatiquement tous les `messages` d'une conversation effacée.
        - Index `(actor, updated_at DESC)` et `(conversation_id, created_at ASC)` pour des lectures O(log n).
    """
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=5)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA secure_delete = ON")
    # Active l'intégrité référentielle et la suppression en cascade des messages liés.
    db.execute("PRAGMA foreign_keys = ON")
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            actor TEXT NOT NULL,
            title BLOB NOT NULL,
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL
        )
        """
    )
    db.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_conversations_actor_updated
        ON conversations (actor, updated_at DESC)
        """
    )
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS messages (
            id TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            role TEXT NOT NULL,
            text BLOB NOT NULL,
            payload BLOB,
            created_at INTEGER NOT NULL
        )
        """
    )
    db.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_messages_conv_created
        ON messages (conversation_id, created_at ASC)
        """
    )
    return db


def purge_expired(db: sqlite3.Connection, now: int) -> None:
    """Purge les conversations inactives au-delà de `MAINTIDOC_RETENTION_DAYS` (cascade vers `messages`)."""
    days = int(os.environ.get("MAINTIDOC_RETENTION_DAYS", "0"))
    if days <= 0:
        return
    cutoff = now - days * 86400
    db.execute("DELETE FROM conversations WHERE updated_at <= ?", (cutoff,))


def _safe_title(text: str) -> str:
    """Dérive un titre court (<= 58 caractères + ellipse) à partir du premier message utilisateur."""
    clean = " ".join((text or "").strip().split())
    if not clean:
        return "Nouvelle conversation"
    return clean[:58].rstrip() + ("..." if len(clean) > 58 else "")


def create_conversation(actor_name: str, first_message: str) -> dict:
    """Crée une nouvelle conversation rattachée à `actor_name` avec titre chiffré au repos.

    Paramètres :
        actor_name (str) : nom de l'acteur authentifié propriétaire de la conversation.
        first_message (str) : premier message servant à générer le titre affiché dans la barre latérale.

    Retour :
        dict : métadonnées `{id, title, created_at, updated_at}` de la conversation créée.
    """
    now = int(time.time())
    conv_id = f"conv_{secrets.token_hex(12)}"
    title = _safe_title(first_message)
    with closing(connect()) as db, db:
        purge_expired(db, now)
        db.execute(
            "INSERT INTO conversations (id, actor, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (conv_id, actor_name, encrypt_text(title), now, now),
        )
    return {"id": conv_id, "title": title, "created_at": now, "updated_at": now}


def list_conversations(actor_name: str, limit: int = 40) -> list[dict]:
    """Retourne les `limit` conversations les plus récentes appartenant exclusivement à `actor_name`.

    Résilience :
        Si un titre ne peut pas être déchiffré (ex. rotation de clé), un libellé neutre
        `"Conversation"` est renvoyé sans faire échouer l'affichage de la liste complète.
    """
    now = int(time.time())
    with closing(connect()) as db, db:
        purge_expired(db, now)
        rows = db.execute(
            "SELECT id, title, created_at, updated_at FROM conversations "
            "WHERE actor = ? ORDER BY updated_at DESC LIMIT ?",
            (actor_name, limit),
        ).fetchall()
    out = []
    for row in rows:
        try:
            title = decrypt_text(row["title"])
        except Exception:
            title = "Conversation"
        out.append({
            "id": row["id"],
            "title": title,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        })
    return out


def append_message(
    actor_name: str,
    conv_id: str,
    role: str,
    text: str,
    payload: dict | None = None,
    msg_id: str | None = None,
) -> str:
    """Ajoute un message chiffré dans une conversation après contrôle strict de propriété (anti-IDOR).

    Paramètres :
        actor_name (str) : utilisateur courant (doit être le propriétaire de `conv_id`).
        conv_id (str) : identifiant de la conversation cible.
        role (str) : `"user"` ou `"assistant"`.
        text (str) : texte du message (chiffré avant insertion).
        payload (dict | None) : réponse structurée optionnelle (citations, trace, brouillon) chiffrée en JSON.
        msg_id (str | None) : identifiant imposé ou généré aléatoirement (`msg_<24 hex>`).

    Retour :
        str : identifiant du message enregistré.

    Exceptions :
        PermissionError : si la conversation n'existe pas ou appartient à un autre utilisateur.
    """
    now = int(time.time())
    mid = msg_id or f"msg_{secrets.token_hex(12)}"
    enc_payload = encrypt_text(json.dumps(payload, ensure_ascii=False)) if payload is not None else None
    with closing(connect()) as db, db:
        # Contrôle d'appartenance (anti-IDOR) dans la même transaction que l'insertion.
        owner = db.execute("SELECT actor FROM conversations WHERE id = ?", (conv_id,)).fetchone()
        if not owner or owner["actor"] != actor_name:
            raise PermissionError("Conversation introuvable ou accès refusé.")
        db.execute(
            "INSERT INTO messages (id, conversation_id, role, text, payload, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (mid, conv_id, role, encrypt_text(text or ""), enc_payload, now),
        )
        db.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conv_id))
    return mid


def update_message_payload(actor_name: str, conv_id: str, msg_id: str, payload: dict) -> None:
    """Met à jour le payload chiffré d'un message (ex. statut final après approbation/refus d'un ticket HITL)."""
    enc_payload = encrypt_text(json.dumps(payload, ensure_ascii=False))
    with closing(connect()) as db, db:
        owner = db.execute("SELECT actor FROM conversations WHERE id = ?", (conv_id,)).fetchone()
        if not owner or owner["actor"] != actor_name:
            return
        db.execute(
            "UPDATE messages SET payload = ? WHERE id = ? AND conversation_id = ?",
            (enc_payload, msg_id, conv_id),
        )


def get_conversation_messages(actor_name: str, conv_id: str) -> list[dict] | None:
    """Charge et déchiffre chronologiquement tous les messages d'une conversation autorisée.

    Retour :
        list[dict] | None : liste ordonnée des messages `{id, role, text, payload, created_at}`,
        ou `None` si la conversation est absente ou appartient à un autre compte (anti-IDOR).
    """
    with closing(connect()) as db:
        owner = db.execute("SELECT actor FROM conversations WHERE id = ?", (conv_id,)).fetchone()
        if not owner or owner["actor"] != actor_name:
            return None
        # Tri par `(created_at ASC, rowid ASC)` : préserve l'ordre exact même si deux messages tombent dans la même seconde.
        rows = db.execute(
            "SELECT id, role, text, payload, created_at FROM messages "
            "WHERE conversation_id = ? ORDER BY created_at ASC, rowid ASC",
            (conv_id,),
        ).fetchall()
    items = []
    for row in rows:
        try:
            text = decrypt_text(row["text"])
            payload = json.loads(decrypt_text(row["payload"])) if row["payload"] else None
        except Exception:
            continue
        items.append({
            "id": row["id"],
            "role": row["role"],
            "text": text,
            "payload": payload,
            "created_at": row["created_at"],
        })
    return items


def delete_conversation(actor_name: str, conv_id: str) -> bool:
    """Supprime une conversation (et ses messages par cascade) uniquement si elle appartient à `actor_name`."""
    with closing(connect()) as db, db:
        # Clause `AND actor = ?` : garantit atomiquement qu'un utilisateur ne peut jamais supprimer le chat d'autrui.
        cur = db.execute(
            "DELETE FROM conversations WHERE id = ? AND actor = ?",
            (conv_id, actor_name),
        )
        return cur.rowcount > 0
