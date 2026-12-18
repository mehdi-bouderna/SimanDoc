"""Politique d'authentification, contrôle d'accès RBAC/ACL, quotas, budgets temps et audit de MaintiDoc.

Rôle dans MaintiDoc/SIMANDOC :
    Noyau de sécurité applicative (statut : actif cœur). Définit le modèle d'identités locales
    (`Actor`), la matrice des rôles (`ROLES`) et groupes documentaires (`FAMILIES`, `DOCUMENTS`),
    la vérification cryptographique des jetons par empreinte SHA-256, le rate-limiting glissant,
    la propagation sécurisée du contexte d'exécution (`ContextVar`), ainsi que la journalisation
    d'audit sans fuite de données sensibles.

Position dans l'architecture et la feuille de route :
    Transverse sur l'ensemble des Étapes 1 à 7 :
    - Étape 1-2 : associe chaque manuel à sa famille et son groupe ACL lors de l'indexation.
    - Étape 3-4 : filtre les sources RAG, plafonne la taille des entrées et partage le budget
      de temps de 60 secondes entre triage, worker RAG et appels MCP.
    - Étape 5 : autorise finement chaque outil MCP (lecture/écriture) selon le rôle et la famille
      d'équipement, et valide les brouillons de tickets.
    - Étape 6-7 : vérifié par `tests/test_policy.py` et `scripts/benchmark_controls.py`.

Fichiers appelants :
    - Internes : `mcp_server.py`, `citations.py`, `photos.py`, `conversation.py`, `chat_store.py`.
    - Scripts : `mcp_workflow.py`, `agent_graph.py`, `rag_worker.py`, `check_mcp_history.py`,
      `app_streamlit.py`, `web_api.py`, `api.py`, `telegram_bot.py`, `whatsapp_bot.py`,
      `live_call.py`, `read_pdf.py`, `index_text.py`, `index_visual_qdrant.py`,
      `benchmark_controls.py`, `benchmark_maintidoc.py`.

Dépendances :
    - Bibliothèque standard uniquement (`hashlib`, `secrets`, `contextvars`, `threading`,
      `collections.deque`, `re`, `json`, `logging`, `argparse`, `pathlib`, `dataclasses`, `time`).
    - Aucune dépendance externe : garantit une surface d'attaque minimale pour le code de sécurité.

Principales fonctionnalités :
    - Authentification par jeton opaque (32 octets aléatoires -> 43 caractères Base64URL) vérifié
      en temps constant (`secrets.compare_digest`) contre son empreinte SHA-256 dans `users.json`.
    - Contrôle d'accès RBAC/ACL pour les manuels PDF et les équipements du registre MCP.
    - Quota glissant thread-safe de 12 requêtes/minute par utilisateur (`consume_request`).
    - Budget temps partagé par requête (`request_deadline`, `remaining_budget`, `time_left`).
    - CLI de provisionnement atomique de comptes (`python -m maintidoc.security <nom> <role>`).

Moment d'intervention dans le cycle de vie :
    À l'entrée de chaque session (authentification), à chaque requête (quota, deadline, périmètre
    documentaire), lors du filtrage des résultats RAG/citations, et côté serveur avant chaque
    exécution d'outil MCP (défense en profondeur : jamais de confiance aveugle dans le client).
"""
# Interface CLI permettant à l'administrateur de provisionner de nouveaux comptes locaux.
import argparse
# Calcul d'empreintes cryptographiques SHA-256 (jamais de stockage de jetons en clair sur disque).
import hashlib
# Lecture/écriture du registre d'utilisateurs `users.json`.
import json
# Journalisation structurée des événements de sécurité sur le logger dédié `maintidoc.audit`.
import logging
# Accès aux variables d'environnement (`MAINTIDOC_USERS_FILE`, `MAINTIDOC_TIMEOUT_SECONDS`, `LOCALAPPDATA`).
import os
# Expressions régulières précompilées pour la validation stricte des identifiants et jetons.
import re
# Générateur cryptographiquement sûr (CSPRNG) et comparaison en temps constant anti timing-attack.
import secrets
# Horloge monotone (`time.monotonic`) insensible aux sauts d'horloge système (NTP/changement d'heure).
import time
# File bornée `deque` en O(1) pour la fenêtre glissante du rate-limiter par acteur.
from collections import defaultdict, deque
# Variables locales au contexte asyncio/thread pour isoler jeton, échéance et flux de progression par requête.
from contextvars import ContextVar
# Structure immuable (`frozen=True`) pour empêcher toute altération d'identité après authentification.
from dataclasses import dataclass
# Manipulation sûre et multiplateforme des chemins de fichiers.
from pathlib import Path
# Verrou d'exclusion mutuelle protégeant le compteur de quotas en environnement multi-thread (Web/Telegram/WhatsApp).
from threading import Lock

# Logger d'audit dédié : enregistre uniquement l'événement, l'acteur et le verdict (jamais de contenu privé ni de jeton).
LOGGER = logging.getLogger("maintidoc.audit")

# Matrice RBAC : associe chaque rôle à un triplet (groupes_ACL_autorisés, lecture_MCP, écriture_MCP).
# - `viewer` : lecture seule sur la documentation SIMATIC, aucun accès au registre MCP.
# - `automation` : documentation SIMATIC + lecture/création de tickets sur équipements automates.
# - `electromechanical` : documentation APC/SINAMICS + lecture/création de tickets sur moteurs/onduleurs.
# - `supervisor` : visibilité transversale sur les trois familles et droits complets MCP.
ROLES = {
    "automation": ({"maintenance_all", "automation_team"}, True, True),
    "electromechanical": ({"maintenance_all", "electromechanical_team"}, True, True),
    "viewer": ({"maintenance_all", "automation_team"}, False, False),
    "supervisor": ({"maintenance_all", "automation_team", "electromechanical_team"}, True, True),
}

# Table de correspondance entre familles techniques d'équipements et groupes ACL.
FAMILIES = {
    "plc_automation": "automation_team",
    "motor_drives": "electromechanical_team",
    "power_ups": "electromechanical_team",
    "general_industrial": "maintenance_all",
}

# Catalogue fermé des manuels de confiance et de leur famille métier (source de vérité côté serveur).
DOCUMENTS = {
    "APC_Smart_UPS": "power_ups",
    "SIMATIC_S7_1200F": "plc_automation",
    "SIMATIC_S7_Diagnostic": "plc_automation",
    "SINAMICS_G120_CU240": "motor_drives",
}

# Format strict d'un identifiant d'équipement (ex. `SIMATIC-S7-02`, `APC-UPS-01`, `SINAMICS-G120-04`).
# Le flag `re.ASCII` interdit les chiffres Unicode trompeurs (homoglyphes) hors [0-9].
EQUIPMENT_ID = re.compile(r"\b(?:SIMATIC-S7|APC-UPS|SINAMICS-G120)-[0-9]{1,8}\b", re.I | re.ASCII)

# Limites opérationnelles issues du cahier des charges (protection anti-DoS et maîtrise des ressources) :
# - QUESTION_LIMIT : 3 000 caractères max par requête utilisateur.
# - PHOTO_BYTES : 5 Mio max par photo brute uploadée.
# - PHOTO_PIXELS : 16 mégapixels max (protection contre les bombes de décompression / saturation RAM).
# - PROCESS_SECONDS : budget de référence de 60 s pour un traitement automatique complet.
# - MCP_SECONDS : timeout maximal de 10 s par appel outil MCP.
QUESTION_LIMIT = 3000
PHOTO_BYTES = 5 * 1024 * 1024
PHOTO_PIXELS = 16_000_000
PROCESS_SECONDS = 60
MCP_SECONDS = 10

# Format exact d'un jeton produit par `secrets.token_urlsafe(32)` : exactement 43 caractères Base64URL.
TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")

# ContextVars permettant de propager de manière isolée par requête concurrente :
# 1) le jeton d'authentification courant (pour sous-processus MCP),
# 2) la date limite monotone de fin de traitement,
# 3) le callback optionnel d'affichage d'étapes en direct dans l'interface Web/SSE.
credential: ContextVar[str] = ContextVar("credential", default="")
request_deadline: ContextVar[float | None] = ContextVar("request_deadline", default=None)
progress_sink: ContextVar[object] = ContextVar("progress_sink", default=None)

# État en mémoire du limiteur de débit (fenêtre glissante de 60 s par nom d'acteur) protégé par verrou.
requests = defaultdict(deque)
quota_lock = Lock()


def emit_progress(label: str) -> None:
    """Émet une étape d'avancement en temps réel vers l'interface active, si un écouteur est attaché.

    Objectif :
        Permettre aux couches basses (graphe LangGraph, worker RAG, appels MCP) de remonter des
        indications d'état lisibles à l'utilisateur (ex. flux SSE dans `web_api.py`) sans couplage
        direct avec l'interface.

    Paramètres :
        label (str) : libellé court décrivant l'étape courante.

    Retour :
        None. Les erreurs éventuelles du callback UI sont ignorées pour ne jamais interrompre le métier.

    Appelants :
        `scripts/agent_graph.py`, `scripts/mcp_workflow.py`, `scripts/web_api.py`.
    """
    sink = progress_sink.get()
    if callable(sink) and label:
        try:
            sink(label)
        except Exception:
            pass


def configured_timeout() -> float | None:
    """Lit le délai global optionnel depuis `MAINTIDOC_TIMEOUT_SECONDS`, ou `None` s'il est désactivé.

    Objectif :
        Autoriser l'administrateur à activer un plafond strict de latence (ex. 60 s pour la démo
        ou les tests) tout en permettant un fonctionnement sans coupure en mode CPU lent si la
        variable n'est pas définie.

    Retour :
        float | None : durée en secondes (> 0), ou `None` si absente, non numérique ou <= 0.

    Appelants :
        `scripts/mcp_workflow.py`, `tests/test_workflows.py`.
    """
    raw = os.environ.get("MAINTIDOC_TIMEOUT_SECONDS", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def remaining_budget(limit: float | None = None) -> float | None:
    """Calcule le temps restant (en secondes) avant l'échéance de la requête courante.

    Paramètres :
        limit (float | None) : plafond spécifique à l'opération (ex. 20 s pour le triage, 10 s pour MCP).

    Retour :
        float | None : `None` si aucune deadline globale n'est active ; sinon `min(limit, temps_restant)`
        borné inférieurement à 0.0.

    Appelants :
        `src/maintidoc/conversation.py`, `scripts/agent_graph.py`, `scripts/check_mcp_history.py`.
    """
    deadline = request_deadline.get()
    if deadline is None:
        return None
    left = max(0.0, deadline - time.monotonic())
    return left if limit is None else min(limit, left)


def time_left(limit: float) -> float:
    """Borne le délai d'une opération par le budget restant de la requête (retourne toujours un float).

    Paramètres :
        limit (float) : délai maximal nominal de l'opération en secondes.

    Retour :
        float : `limit` s'il n'y a pas d'échéance globale, sinon le minimum entre `limit` et le
        temps monotone restant (au minimum 0.0).

    Appelants :
        `scripts/agent_graph.py`, `scripts/check_mcp_history.py`.
    """
    deadline = request_deadline.get()
    return limit if deadline is None else max(0.0, min(limit, deadline - time.monotonic()))


@dataclass(frozen=True)
class Actor:
    """Représentation immuable d'un utilisateur authentifié et de son rôle MaintiDoc.

    Attributs :
        name (str) : identifiant du compte (ex. `technicien`, `lecteur`, `electricien`).
        role (str) : clé présente dans `ROLES` (`automation`, `electromechanical`, `viewer`, `supervisor`).

    Justification technique :
        `frozen=True` empêche toute élévation de privilèges accidentelle en mémoire après
        authentification.
    """
    name: str
    role: str

    @property
    def groups(self):
        """Retourne l'ensemble des groupes ACL associés au rôle de l'acteur."""
        return ROLES[self.role][0]


def audit(event, actor=None, outcome="allowed"):
    """Enregistre un événement d'audit sécurisé (sans jamais journaliser de message ni de secret).

    Paramètres :
        event (str) : nom de l'action contrôlée (ex. `authenticate`, `create_ticket`, `document_open`).
        actor (Actor | None) : utilisateur concerné, ou `None` avant authentification.
        outcome (str) : verdict (`allowed`, `denied`, `blocked`, `created`, `replay`).

    Appelants :
        `security.py`, `mcp_server.py`, `citations.py`, `web_api.py`, `app_streamlit.py`,
        `live_call.py`, `telegram_bot.py`, `whatsapp_bot.py`.
    """
    LOGGER.info("event=%s actor=%s outcome=%s", event, actor.name if actor else "-", outcome)


def digest(value):
    """Calcule l'empreinte hexadécimale SHA-256 (64 caractères) d'une chaîne UTF-8.

    Objectif :
        Hacher les jetons d'authentification, les brouillons canoniques de tickets et les
        jetons d'approbation afin de ne jamais stocker de secret en clair et de sceller
        l'intégrité des données.

    Paramètres :
        value (str) : chaîne d'entrée encodée en UTF-8.

    Retour :
        str : empreinte hexadécimale SHA-256 sur 64 caractères.
    """
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def config_path():
    """Détermine le chemin du fichier d'administration des comptes (`users.json`).

    Ordre de priorité :
        1. Variable d'environnement `MAINTIDOC_USERS_FILE` (tests isolés, Docker Compose).
        2. `%LOCALAPPDATA%\\MaintiDoc\\users.json` sous Windows (ou `~/MaintiDoc/users.json` ailleurs).

    Retour :
        Path : chemin absolu ou relatif vers le fichier `users.json`.
    """
    configured = os.environ.get("MAINTIDOC_USERS_FILE")
    if configured:
        return Path(configured)
    return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "MaintiDoc" / "users.json"


def authenticate(token):
    """Authentifie un jeton personnel MaintiDoc et retourne l'objet `Actor` correspondant.

    Étapes clés :
        1. Validation syntaxique rapide du format (43 caractères Base64URL).
        2. Lecture du fichier d'administration `users.json` (source de vérité des rôles).
        3. Calcul de l'empreinte SHA-256 du jeton fourni et comparaison en temps constant
           (`secrets.compare_digest`) pour contrer les attaques temporelles (timing attacks).
        4. Vérification que le rôle appartient à `ROLES` et que le nom de compte est sain.
        5. En cas d'échec ou de fichier corrompu, journalisation d'audit `denied` et rejet uniforme.

    Paramètres :
        token (str) : code personnel fourni par l'utilisateur ou le transport MCP.

    Retour :
        Actor : identité validée.

    Exceptions :
        PermissionError : systématiquement levée avec un message générique si l'authentification
        échoue (ne révèle jamais si un compte existe ou si le fichier est absent).

    Appelants :
        Toutes les interfaces (`app_streamlit.py`, `web_api.py`, `api.py`, bots), `rag_worker.py`,
        `mcp_workflow.py` et `tool_actor()`.
    """
    if isinstance(token, str) and TOKEN.fullmatch(token):
        try:
            users = json.loads(config_path().read_text(encoding="utf-8"))
            fingerprint = digest(token)
            for name, account in users.items():
                # Comparaison cryptographique en temps constant : évite de divulguer le nombre
                # d'octets correspondants par mesure du temps de réponse.
                if secrets.compare_digest(fingerprint, account["token_hash"]):
                    if account["role"] in ROLES and re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", name):
                        return Actor(name, account["role"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
    audit("authenticate", outcome="denied")
    raise PermissionError("Authentification requise.")


def consume_request(actor):
    """Applique le quota local de 12 demandes par minute et par compte (fenêtre glissante).

    Objectif :
        Protéger le serveur LLM local, Qdrant et les API cloud contre les rafales accidentelles
        ou abusives (anti-DoS applicatif).

    Fonctionnement :
        Maintient une file `deque` d'horodatages monotones par acteur sous verrou `quota_lock`.
        Purge en O(k) les entrées âgées de 60 s ou plus, puis rejette si 12 entrées restent actives.

    Paramètres :
        actor (Actor) : utilisateur authentifié initiant la demande.

    Exceptions :
        ValueError : si la limite de 12 demandes/minute est atteinte (événement audité `denied`).

    Appelants :
        `scripts/mcp_workflow.py` (`start_request`), `tests/test_policy.py`, `scripts/benchmark_controls.py`.
    """
    now = time.monotonic()
    with quota_lock:
        recent = requests[actor.name]
        # Purge de la fenêtre glissante de 60 secondes (horloge monotone immunisée aux sauts NTP).
        while recent and now - recent[0] >= 60:
            recent.popleft()
        if len(recent) >= 12:
            audit("request_quota", actor, "denied")
            raise ValueError("Limite de 12 demandes par minute atteinte.")
        recent.append(now)


def document_allowed(actor, document_id, group=None):
    """Vérifie si un acteur a le droit de consulter un manuel donné (et son groupe ACL annoncé).

    Paramètres :
        actor (Actor) : utilisateur authentifié.
        document_id (str) : identifiant canonique du manuel (clé de `DOCUMENTS`).
        group (str | None) : groupe ACL lu dans les métadonnées d'un index/manifeste ; s'il est
            fourni, il doit coïncider exactement avec la politique serveur (`expected`) pour
            détecter toute métadonnée falsifiée.

    Retour :
        bool : `True` uniquement si le document est connu, son groupe autorisé pour l'acteur et
        cohérent avec `group`.

    Appelants :
        `citations.py`, `rag_worker.py`, `benchmark_maintidoc.py`, `allowed_documents()`.
    """
    family = DOCUMENTS.get(document_id)
    expected = FAMILIES.get(family)
    return expected in actor.groups and (group is None or group == expected)


def allowed_documents(actor):
    """Liste les manuels du catalogue visibles par le compte, sans interroger Qdrant.

    Objectif :
        Permettre au Triage Agent de répondre instantanément aux demandes de catalogue et à
        l'interface de pré-filtrer les requêtes Qdrant côté serveur.

    Paramètres :
        actor (Actor) : utilisateur authentifié.

    Retour :
        list[str] : liste des identifiants de manuels autorisés.

    Appelants :
        `scripts/agent_graph.py`, `scripts/mcp_workflow.py`, `scripts/app_streamlit.py`,
        `scripts/web_api.py`, `scripts/live_call.py`, `scripts/benchmark_maintidoc.py`.
    """
    return [doc for doc in DOCUMENTS if document_allowed(actor, doc)]


def tool_actor(tool, equipment_id, token):
    """Authentifie l'appelant et applique la politique RBAC + famille équipement pour un outil MCP.

    Étapes clés :
        1. Re-authentification systématique via `authenticate(token)` (zero-trust côté serveur MCP).
        2. Vérification stricte que `equipment_id` respecte le motif `EQUIPMENT_ID` en majuscules.
        3. Dérivation de la famille technique à partir du préfixe de l'équipement (`SIMATIC-S7`,
           `APC-UPS`, `SINAMICS-G120`), puis vérification croisée :
           - droit lecture/écriture du rôle pour cet outil (`read` ou `write`), ET
           - appartenance du groupe ACL de la famille aux groupes de l'acteur.
        4. Journalisation systématique du verdict (`allowed` / `denied`).

    Paramètres :
        tool (str) : nom de l'outil MCP (`get_equipment_history`, `get_open_tickets`, `create_ticket`).
        equipment_id (str) : identifiant de l'équipement ciblé.
        token (str) : jeton personnel transmis dans l'environnement du serveur MCP.

    Retour :
        Actor : utilisateur autorisé.

    Exceptions :
        PermissionError : si le jeton est invalide, le rôle insuffisant, la famille interdite ou
        l'identifiant d'équipement malformé.

    Appelants :
        `src/maintidoc/mcp_server.py` (`issue_approval`, `caller`), `scripts/live_call.py`.
    """
    actor = authenticate(token)
    allowed = False
    # Exige des majuscules strictes en plus du motif regex pour éviter les incohérences de clé SQLite/JSON.
    if EQUIPMENT_ID.fullmatch(equipment_id) and equipment_id == equipment_id.upper():
        prefix = equipment_id.rsplit("-", 1)[0]
        family = {"SIMATIC-S7": "plc_automation", "APC-UPS": "power_ups",
                  "SINAMICS-G120": "motor_drives"}[prefix]
        groups, read, write = ROLES[actor.role]
        # Tout outil inconnu se voit refuser l'accès par défaut (politique fail-closed).
        permission = {"get_equipment_history": read, "get_open_tickets": read,
                      "create_ticket": write}.get(tool, False)
        allowed = permission and FAMILIES[family] in groups
    audit(tool, actor, "allowed" if allowed else "denied")
    if not allowed:
        raise PermissionError("Accès MCP refusé.")
    return actor


def validate_draft(equipment_id, title, description):
    """Valide strictement le contenu d'un brouillon de ticket avant approbation ou écriture SQLite.

    Règles appliquées :
        - `equipment_id` : conforme à `EQUIPMENT_ID` et entièrement en majuscules.
        - `title` : non vide après trim, <= 120 caractères, aucun caractère de contrôle ASCII (< 32).
        - `description` : non vide après trim, <= 1 500 caractères, aucun caractère de contrôle (< 32).

    Objectif sécurité :
        Bloquer les injections de caractères de contrôle (CRLF, NUL, échappements terminaux),
        les débordements de champ et les identifiants d'équipement forgés.

    Exceptions :
        ValueError : si l'identifiant, le titre ou la description ne respecte pas les contraintes.

    Appelants :
        `src/maintidoc/mcp_server.py` (`issue_approval`, `create_ticket`), `scripts/mcp_workflow.py`,
        `scripts/live_call.py`.
    """
    if not EQUIPMENT_ID.fullmatch(equipment_id) or equipment_id != equipment_id.upper():
        raise ValueError("Identifiant d'équipement invalide.")
    for value, limit in ((title, 120), (description, 1500)):
        # Rejette les chaînes vides/espaces, les longueurs excessives et les caractères de contrôle (0x00..0x1F).
        if not value.strip() or len(value) > limit or any(ord(c) < 32 for c in value):
            raise ValueError("Titre ou description invalide.")


def provision():
    """Outil CLI d'administration pour créer ou renouveler un compte MaintiDoc de manière atomique.

    Utilisation :
        `uv run python -m maintidoc.security <nom_compte> <role>`

    Étapes clés :
        1. Valide le nom du compte (`[a-zA-Z0-9_-]{1,48}`) et le rôle dans `ROLES`.
        2. Génère un jeton aléatoire de 256 bits (`secrets.token_urlsafe(32)` -> 43 caractères).
        3. Stocke uniquement l'empreinte SHA-256 (`token_hash`) dans `users.json` via une écriture
           atomique (`fichier.pending` -> `replace`) pour éviter toute corruption en cas d'arrêt brutal.
        4. Affiche le jeton en clair une seule fois sur la sortie standard.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="Identifiant fictif du compte")
    parser.add_argument("role", choices=ROLES)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", args.name):
        parser.error("Identifiant invalide")
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    users = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    # 32 octets d'entropie cryptographique (256 bits) encodés en Base64URL sans padding (43 chars).
    token = secrets.token_urlsafe(32)
    users[args.name] = {"role": args.role, "token_hash": digest(token)}
    # Écriture atomique par fichier temporaire + renommage pour préserver l'intégrité de `users.json`.
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(users, indent=2), encoding="utf-8")
    pending.replace(path)
    print(token)


if __name__ == "__main__":
    provision()
