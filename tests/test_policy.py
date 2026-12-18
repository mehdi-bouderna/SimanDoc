"""
===============================================================================
MaintiDoc / SIMANDOC — Tests Unitaires de Sécurité, Politique RBAC & Chiffrement
===============================================================================
Statut du fichier : Tests automatisés (suite `unittest` de non-régression
                    sécurité, politique MCP, ACL citations et stockage chiffré).

Rôle dans l'architecture globale (Étape 7 — Vérification & Cybersécurité) :
    Cette suite vérifie de façon déterministe et rapide (sans appel réseau ni
    LLM externe) les invariants critiques de sécurité de MaintiDoc :
    1. **Expiration & rétention synchronisée** des tickets et enregistrements
       anti-rejeu (`test_ticket_and_replay_record_expire_together`).
    2. **Contrôle d'accès RBAC & ACL citations** : filtrage des manuels par rôle,
       rejet de pages/éléments inventés, accès lecture MCP bloqué aux rôles non
       autorisés (`viewer`, équipe croisée, anonyme).
    3. **Protection cryptographique HITL des tickets MCP** : rejet d'une création
       sans jeton d'approbation, rejet en cas de **falsification du brouillon**
       (`title` modifié), rejet en cas d'**usurpation d'acteur** (Carol utilisant
       le jeton d'Alice), et **idempotence anti-rejeu** (`already_created`).
    4. **Chiffrement au repos (Fernet / DPAPI)** : vérification octet par octet
       sur le fichier `.sqlite3` qu'aucun titre, description ou question/réponse
       de conversation (`chat_store`) n'est écrit en clair sur disque.
    5. **Isolation stricte inter-utilisateurs** (`chat_store`) : Bob ne peut ni
       lister, ni lire, ni supprimer les conversations d'Alice.
    6. **Hygiène des logs d'audit** : aucun secret, jeton ou texte libre de
       brouillon ne fuit dans `maintidoc.audit`.
    7. **Prévention SSRF Ollama** (`ollama_url`) : n'autorise que les hôtes
       locaux/Docker légitimes et rejette URLs externes, identifiants ou chemins.
    8. **Quotas par compte** (12 requêtes / fenêtre glissante de 60 s) et
       clarification contextuelle des symptômes LED / routage déterministe.

Appelants / Clients :
    Lancé via `uv run python -m unittest discover -s tests` (et importé par
    `tests/test_workflows.py` qui hérite de la fixture `DemoAccounts`).

Dépendances principales :
    - `unittest` & `unittest.mock.patch`, `tempfile.TemporaryDirectory`, `secrets`.
    - `cryptography.fernet.Fernet` (test du mode clé fichier pour conteneurs Linux/Docker).
    - `maintidoc.security`, `maintidoc.mcp_server`, `maintidoc.citations`,
      `maintidoc.conversation`, `maintidoc.chat_store`.
===============================================================================
"""
# Structures pour réinitialiser la table des quotas par compte entre chaque test.
from collections import defaultdict, deque
# Création du registre utilisateurs `users.json` et lecture des manifestes de test.
import json
# Surcharge isolée des variables d'environnement pendant les tests.
import os
# Manipulation portable des chemins dans le bac à sable temporaire.
from pathlib import Path
# Génération de jetons aléatoires réalistes (256 bits) pour Alice, Bob, Carol et Eve.
import secrets
# Répertoire temporaire nettoyé automatiquement après chaque test (`addCleanup`).
import tempfile
# Framework standard de tests unitaires Python.
import unittest
# Simulation de l'horloge (`time.time`, `time.monotonic`) et des variables d'environnement.
from unittest.mock import patch
# Génération d'identifiants uniques d'opération HITL.
from uuid import uuid4

# Test de la liste blanche anti-SSRF des URLs Ollama locales/Docker.
from maintidoc import DEFAULT_OLLAMA_URL, ollama_url
# Validation ACL des citations, accès PDF vérifié et sélection exacte de tableaux LED.
from maintidoc.citations import DATA, citation_allowed, citation_pdf, exact_evidence
# Logique déterministe de routage, clarification LED et fusion multi-tours.
from maintidoc.conversation import led_clarification, merge_clarification, select_route
# Outils serveur MCP et signature HMAC des approbations HITL.
from maintidoc.mcp_server import (
    create_ticket, get_equipment_history, get_open_tickets, issue_approval,
)
# Authentification RBAC, quotas anti-abus, hachage SHA-256 et ACL documentaire.
from maintidoc.security import authenticate, consume_request, digest, document_allowed

# Brouillon de ticket nominal réutilisé à travers `test_policy.py` et `test_workflows.py`.
DRAFT = {"equipment_id": "SIMATIC-S7-02", "title": "Vérifier le module", "description": "Voyant rouge"}
# Référence vérifiée du tableau des LED de la CPU SIMATIC (page 31).
LED = {"document_id": "SIMATIC_S7_Diagnostic", "page": 31,
       "element_id": "SIMATIC_S7_Diagnostic_p031_tab01"}


class DemoAccounts(unittest.TestCase):
    """Classe de base fournissant un bac à sable isolé avec 4 comptes RBAC éphémères.

    Comptes créés dans `setUp` :
    - `alice` (automation)        : accès SIMATIC + lecture/création tickets SIMATIC.
    - `carol` (automation)        : second compte automation (sert à tester l'usurpation d'approbateur).
    - `bob`   (electromechanical) : accès APC/SINAMICS uniquement (isolation inter-équipes).
    - `eve`   (viewer)            : lecture seule sur SIMATIC, aucun accès registre MCP.
    """

    def setUp(self):
        """Crée un dossier temporaire, `users.json` haché SHA-256, une base SQLite vierge et des quotas propres."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.tokens = {name: secrets.token_urlsafe(32) for name in ("alice", "eve", "bob", "carol")}
        roles = {"alice": "automation", "eve": "viewer", "bob": "electromechanical",
                 "carol": "automation"}
        users = self.directory / "users.json"
        users.write_text(json.dumps({
            name: {"role": roles[name], "token_hash": digest(token)}
            for name, token in self.tokens.items()
        }), encoding="utf-8")
        environment = patch.dict(os.environ, {
            "MAINTIDOC_USERS_FILE": str(users),
            "MAINTIDOC_DB": str(self.directory / "demo.sqlite3"),
            "MAINTIDOC_FIXTURE": str(DATA / "maintenance_db.json"),
            "MAINTIDOC_MCP_CREDENTIAL": self.tokens["alice"],
        })
        environment.start()
        self.addCleanup(environment.stop)
        quota = patch("maintidoc.security.requests", defaultdict(deque))
        quota.start()
        self.addCleanup(quota.stop)


class PolicyTests(DemoAccounts):
    """Tests unitaires couvrant RBAC, HITL cryptographique, chiffrement au repos, audit et quotas."""

    def test_ticket_and_replay_record_expire_together(self):
        """Vérifie qu'après la fenêtre de rétention (30 j), le ticket et son enregistrement anti-rejeu expirent ensemble."""
        with patch("maintidoc.mcp_server.time.time", return_value=100):
            approval = issue_approval(DRAFT, self.tokens["alice"], uuid4().hex)
            self.assertEqual(create_ticket(**DRAFT, approval_token=approval)["status"], "created")
        with patch.dict(os.environ, {"MAINTIDOC_RETENTION_DAYS": "30"}), patch(
            "maintidoc.mcp_server.time.time", return_value=100 + 30 * 86400
        ):
            self.assertEqual(len(get_open_tickets("SIMATIC-S7-02")), 1)
            self.assertEqual(create_ticket(**DRAFT, approval_token=approval)["status"], "blocked")

    def test_led_symptom_keeps_context_across_equipment_clarification(self):
        """Vérifie que la clarification d'un symptôme LED conserve le contexte sur plusieurs tours jusqu'à complétude."""
        symptom = "led red in cpu 2"
        self.assertIn("libellé du voyant", led_clarification(symptom))
        question, _ = merge_clarification(
            {"question": symptom, "photo": None}, "S7-1500 with PROFINET", None
        )
        self.assertIn("j’ai noté S7-1500", led_clarification(question))
        question, _ = merge_clarification(
            {"question": question, "photo": None}, "CPU 1516-3 PN/DP, LED ERROR", None
        )
        self.assertIsNone(led_clarification(question))
        self.assertIn("Quelle est ta question", led_clarification("S7-1500 with PROFINET"))

    def test_request_quota_is_per_account_and_expires(self):
        """Vérifie la limitation de débit (12 req/60 s) isolée par compte et son réarmement après 60 s."""
        alice = authenticate(self.tokens["alice"])
        bob = authenticate(self.tokens["bob"])
        with patch("maintidoc.security.time.monotonic", return_value=100) as clock:
            for _ in range(12):
                consume_request(alice)
            with self.assertRaises(ValueError):
                consume_request(alice)
            consume_request(bob)
            clock.return_value = 160
            consume_request(alice)

    def test_greetings_and_real_question(self):
        """Vérifie le routage déterministe entre salutations (`welcome`), RAG (`check_scope`) et MCP."""
        for text in ("Hello", "Hi", "Bonjour !", "Bonjours !", "Aide", "Help", "how are you doing", "comment va tu ?"):
            self.assertEqual(select_route({"question": text}), "welcome")
        for text in (
            "Bonjours, quelle est la couleur de la LED ERROR sur ma CPU SIMATIC ?",
            "why you're answering so fast",
        ):
            self.assertEqual(select_route({"question": text}), "check_scope")
        self.assertEqual(select_route({"question":
            "Salut, quel est l'historique de SIMATIC-S7-02 ?"}), "read_history")
        for text in ("tickets", "and tickets ?", "open tickets", "voir les tickets"):
            self.assertEqual(select_route({"question": text}), "read_open_tickets")

    def test_clarification_preserves_question_photo(self):
        """Vérifie que `merge_clarification` attache la photo d'origine à la précision (sauf nouvelle salutation)."""
        previous = {"question": "J’ai un problème avec mon panneau Siemens.", "photo": b"photo"}
        question, photo = merge_clarification(previous, "S7", None)
        self.assertEqual(question, previous["question"] + "\nPrécision du technicien : S7")
        self.assertIs(photo, previous["photo"])
        self.assertEqual(merge_clarification(previous, "Bonjour", None), ("Bonjour", None))

    def test_citation_acl_and_known_reference(self):
        """Vérifie le contrôle ACL sur les citations et le rejet des références hors manifeste (page ou element_id faux)."""
        alice = authenticate(self.tokens["alice"])
        bob = authenticate(self.tokens["bob"])
        self.assertTrue(document_allowed(alice, LED["document_id"], "automation_team"))
        self.assertFalse(document_allowed(alice, LED["document_id"], "maintenance_all"))
        self.assertFalse(citation_allowed(bob, LED))
        self.assertIsNone(citation_pdf(bob, LED))
        self.assertTrue(citation_pdf(alice, LED).exists())
        self.assertIsNone(citation_pdf(alice, {**LED, "page": LED["page"] + 1}))
        self.assertIsNone(citation_pdf(alice, {**LED, "element_id": "not-in-the-manual"}))
        rows = json.loads((DATA / "processed" / "tables.json").read_text(encoding="utf-8"))
        row = next(item for item in rows if item["element_id"] == LED["element_id"])
        self.assertEqual(row["page_number"], LED["page"])
        self.assertIn("LED ERROR (LED à une couleur : rouge)", row["text"])

    def test_exact_simatic_question_selects_led_table(self):
        """Vérifie que le court-circuit exact retrouve directement la table LED SIMATIC page 31."""
        actor = authenticate(self.tokens["alice"])
        records = [
            row for name in ("texts.json", "tables.json")
            for row in json.loads((DATA / "processed" / name).read_text(encoding="utf-8"))
            if document_allowed(actor, row["document_id"], row["access_group"])
        ]
        question = "De quelle couleur est la LED ERROR de la CPU 1516-3 PN/DP dans le manuel SIMATIC ?"
        row = exact_evidence(question, records)
        self.assertEqual(row["element_id"], LED["element_id"])
        self.assertIn("LED ERROR (LED à une couleur : rouge)", row["text"][:1050])

    def test_server_read_authorization_and_empty(self):
        """Vérifie la lecture MCP autorisée (Alice), le retour vide (`-99`) et le refus pour anonyme, Eve et Bob."""
        self.assertEqual(get_equipment_history("SIMATIC-S7-02")[0]["ticket_id"], "INC-117")
        self.assertEqual(get_open_tickets("SIMATIC-S7-02")[0]["ticket_id"], "TKT-201")
        self.assertEqual(get_equipment_history("SIMATIC-S7-99"), [])
        for token in ("", self.tokens["eve"], self.tokens["bob"]):
            with patch.dict(os.environ, {"MAINTIDOC_MCP_CREDENTIAL": token}):
                with self.assertRaises(PermissionError):
                    get_equipment_history("SIMATIC-S7-02")
                with self.assertRaises(PermissionError):
                    get_open_tickets("SIMATIC-S7-02")

    def test_server_exact_draft_actor_and_replay(self):
        """Vérifie le blocage sans jeton, la détection de falsification, l'usurpation d'acteur et l'idempotence anti-rejeu."""
        self.assertEqual(create_ticket(**DRAFT, approval_token="")["status"], "blocked")
        approval = issue_approval(DRAFT, self.tokens["alice"], uuid4().hex)
        changed = {**DRAFT, "title": "Titre modifié"}
        # Toute modification même mineure du brouillon invalide le HMAC -> `blocked`.
        self.assertEqual(create_ticket(**changed, approval_token=approval)["status"], "blocked")
        # Carol (même rôle `automation`) ne peut pas réutiliser l'approbation signée pour Alice -> `blocked`.
        with patch.dict(os.environ, {"MAINTIDOC_MCP_CREDENTIAL": self.tokens["carol"]}):
            self.assertEqual(create_ticket(**DRAFT, approval_token=approval)["status"], "blocked")
        first = create_ticket(**DRAFT, approval_token=approval)
        second = create_ticket(**DRAFT, approval_token=approval)
        self.assertEqual(first["status"], "created")
        # Le rejeu du même jeton retourne `already_created` avec le même ID sans dupliquer la ligne SQLite.
        self.assertEqual(second, {"status": "already_created", "ticket_id": first["ticket_id"]})
        self.assertEqual(len(get_open_tickets("SIMATIC-S7-02")), 2)

    def test_ticket_free_text_encrypted_on_disk(self):
        """Vérifie le chiffrement au repos par défaut (DPAPI Windows / Fernet) des champs libres de ticket dans SQLite."""
        approval = issue_approval(DRAFT, self.tokens["alice"], uuid4().hex)
        create_ticket(**DRAFT, approval_token=approval)
        disk_bytes = (self.directory / "demo.sqlite3").read_bytes()
        # Ni le titre ni la description ne doivent apparaître en clair dans le fichier SQLite brut.
        self.assertNotIn(DRAFT["title"].encode("utf-8"), disk_bytes)
        self.assertNotIn(DRAFT["description"].encode("utf-8"), disk_bytes)
        self.assertEqual(get_open_tickets("SIMATIC-S7-02")[-1]["description"], DRAFT["description"])

    def test_server_permission_and_draft_validation(self):
        """Vérifie qu'un viewer ne peut pas émettre d'approbation et que les limites de longueur de brouillon sont appliquées."""
        with self.assertRaises(PermissionError):
            issue_approval(DRAFT, self.tokens["eve"], uuid4().hex)
        with self.assertRaises(ValueError):
            issue_approval({**DRAFT, "title": "x" * 121}, self.tokens["alice"], uuid4().hex)

    def test_audit_does_not_log_draft_or_credentials(self):
        """Vérifie que les journaux `maintidoc.audit` tracent l'événement sans jamais divulguer jetons ni texte libre."""
        with self.assertLogs("maintidoc.audit", level="INFO") as events:
            approval = issue_approval(DRAFT, self.tokens["alice"], uuid4().hex)
            create_ticket(**DRAFT, approval_token=approval)
        logs = "\n".join(events.output)
        self.assertIn("event=ticket_creation", logs)
        for private in (*self.tokens.values(), approval, DRAFT["title"], DRAFT["description"]):
            self.assertNotIn(private, logs)

    def test_ollama_url_allows_local_and_docker_hosts_only(self):
        """Vérifie la défense anti-SSRF sur `MAINTIDOC_OLLAMA_URL` (seuls loopback/Docker HTTP nus sont acceptés)."""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MAINTIDOC_OLLAMA_URL", None)
            self.assertEqual(ollama_url(), DEFAULT_OLLAMA_URL)
        for allowed, expected in (
            ("http://127.0.0.1:11434", "http://127.0.0.1:11434"),
            ("http://ollama:11434/", "http://ollama:11434"),
            ("http://host.docker.internal:11434", "http://host.docker.internal:11434"),
        ):
            with patch.dict(os.environ, {"MAINTIDOC_OLLAMA_URL": allowed}):
                self.assertEqual(ollama_url(), expected)
        for forbidden in (
            "http://example.com:11434",
            "https://ollama:11434",
            "http://user:pass@ollama:11434",
            "http://ollama:11434/api",
            "http://ollama:11434?x=1",
        ):
            with patch.dict(os.environ, {"MAINTIDOC_OLLAMA_URL": forbidden}):
                with self.assertRaises(ValueError):
                    ollama_url()

    def test_storage_key_file_encrypts_tickets_for_container_deployment(self):
        """Vérifie le chiffrement au repos par clé Fernet externe (`MAINTIDOC_STORAGE_KEY_FILE`) pour déploiement Docker."""
        from cryptography.fernet import Fernet

        key_file = self.directory / "storage.key"
        key_file.write_bytes(Fernet.generate_key())
        with patch.dict(os.environ, {"MAINTIDOC_STORAGE_KEY_FILE": str(key_file)}):
            approval = issue_approval(DRAFT, self.tokens["alice"], uuid4().hex)
            self.assertEqual(create_ticket(**DRAFT, approval_token=approval)["status"], "created")
            disk_bytes = (self.directory / "demo.sqlite3").read_bytes()
            self.assertNotIn(DRAFT["title"].encode("utf-8"), disk_bytes)
            self.assertNotIn(DRAFT["description"].encode("utf-8"), disk_bytes)
            self.assertEqual(get_open_tickets("SIMATIC-S7-02")[-1]["title"], DRAFT["title"])

    def test_chat_store_encryption_and_user_isolation(self):
        """Vérifie le chiffrement Fernet au repos et l'isolation inter-utilisateurs stricte du store de conversations SQLite."""
        from cryptography.fernet import Fernet
        from maintidoc import chat_store

        key_file = self.directory / "chat_storage.key"
        key_file.write_bytes(Fernet.generate_key())
        chat_db = self.directory / "chat_history.sqlite3"
        with patch.dict(os.environ, {
            "MAINTIDOC_STORAGE_KEY_FILE": str(key_file),
            "MAINTIDOC_CHAT_DB": str(chat_db),
        }):
            secret_q = "Confidentiel tension S7-1200 borne L+"
            conv = chat_store.create_conversation("alice", secret_q)
            chat_store.append_message("alice", conv["id"], "user", secret_q)
            chat_store.append_message("alice", conv["id"], "assistant", "Réponse 24 V CC", {"result": {"status": "answered"}})
            disk_bytes = chat_db.read_bytes()
            # Preuve de confidentialité au repos : ni la question ni la réponse ne figurent en clair sur disque.
            self.assertNotIn(secret_q.encode("utf-8"), disk_bytes)
            self.assertNotIn(b"24 V CC", disk_bytes)
            # Preuve d'isolation inter-utilisateurs (anti-IDOR) : Bob ne voit, ne lit et ne supprime rien d'Alice.
            self.assertEqual(len(chat_store.list_conversations("alice")), 1)
            self.assertEqual(chat_store.list_conversations("bob"), [])
            self.assertIsNone(chat_store.get_conversation_messages("bob", conv["id"]))
            self.assertFalse(chat_store.delete_conversation("bob", conv["id"]))
            msgs = chat_store.get_conversation_messages("alice", conv["id"])
            self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])
            self.assertTrue(chat_store.delete_conversation("alice", conv["id"]))
            self.assertEqual(chat_store.list_conversations("alice"), [])
