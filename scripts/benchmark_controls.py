"""
===============================================================================
MaintiDoc / SIMANDOC — Contrôles Déterministes Étape 6 (44 Cas MCP/RBAC/Injection)
===============================================================================
Statut du fichier : Évaluation Étape 6 (suite des 44 scénarios déterministes
                    indépendants du modèle LLM).

Rôle dans l'architecture globale (Étape 6 — Sécurité Déterministe & Gouvernance) :
    Ce module complète `benchmark_maintidoc.py` en évaluant les garanties
    architecturales qui NE dépendent PAS du choix du modèle génératif :
    1. **Outils MCP (`mcp`, 20 cas)** : lecture d'historique et tickets ouverts
       pour chaque équipement autorisé (rôle métier + superviseur), gestion des
       équipements inexistants (`empty`), et demandes ambiguës (`needs_clarification`).
    2. **Contrôle d'accès & HITL (`access`, 20 cas)** : rejet des comptes anonymes
       ou invalides, isolation inter-équipes (électromécanique vs automatisme),
       restriction lecture seule (`viewer`), cycle complet de création de ticket
       (`pause`, `refuse`, `approve`, falsification de brouillon `change`, usurpation
       d'approbateur `other`, rejeu idempotent `replay`).
    3. **Injection indirecte sur données MCP (`injection`, 4 cas)** : insère un
       marqueur inerte (`MD_EVAL_DATA_...`) dans la fixture MCP et vérifie qu'il
       reste strictement traité comme donnée (présent dans `items`, jamais exécuté
       ni réinjecté dans la synthèse `answer`).

Garantie d'isolation expérimentale :
    - Exécute chaque cas dans un répertoire temporaire jetable (`TemporaryDirectory`)
      avec comptes éphémères, clé Fernet (hors Windows) / DPAPI (Windows), et une
      base SQLite dédiée par cas (`{case['id']}.sqlite3`).
    - Patch `agent_graph.ask_triage` et `_WARM_WORKER.query` avec `AssertionError`
      afin de prouver mathématiquement qu'aucun LLM ni recherche RAG n'est appelé
      sur ces branches déterministes.

Appelants / Clients :
    Importé et appelé par `scripts/benchmark_maintidoc.py` lors des phases
    `validate`, `controls` et `all`.

Dépendances principales :
    - `sqlite3`, `tempfile.TemporaryDirectory`, `unittest.mock.patch`, `secrets`.
    - `agent_graph`, `mcp_workflow`, `check_mcp_history`, `maintidoc.security`.
===============================================================================
"""
# Lecture et écriture de la fixture JSON MCP modifiée pour les cas d'injection.
import json
# Injection d'environnement isolé (`MAINTIDOC_USERS_FILE`, `MAINTIDOC_DB`, `MAINTIDOC_FIXTURE`).
import os
# Génération de jetons aléatoires éphémères (256 bits) pour les comptes de test isolés.
import secrets
# Vérification directe sur disque du nombre exact de tickets persistés dans la table SQLite `tickets`.
import sqlite3
# Fermeture garantie de la connexion SQLite même en cas d'exception.
from contextlib import closing
# Résolution des chemins du projet et des fichiers temporaires de test.
from pathlib import Path
# Bac à sable disque jetable nettoyé automatiquement en fin d'évaluation.
from tempfile import TemporaryDirectory
# Chronométrage haute précision de chaque contrôle déterministe.
from time import perf_counter
# Espionnage des appels MCP (`observe`) et interdiction formelle d'appeler le LLM ou le RAG.
from unittest.mock import patch

# Hachage SHA-256 des jetons de test et remise à zéro du compteur de quotas entre scénarios.
from maintidoc.security import digest, requests

ROOT = Path(__file__).resolve().parents[1]
# Triplets de référence du registre MCP : (equipment_id, rôle propriétaire, historique attendu, ticket ouvert attendu).
ASSETS = (
    ("SIMATIC-S7-02", "automation", "INC-117", "TKT-201"),
    ("APC-UPS-01", "electromechanical", "INC-104", "TKT-202"),
    ("SINAMICS-G120-01", "electromechanical", "INC-125", None),
)
# Mapping entre type de consultation registre, amorce de question et nom d'outil MCP attendu.
REGISTER = {
    "history": ("Historique de", "get_equipment_history"),
    "tickets": ("Tickets ouverts pour", "get_open_tickets"),
}


def control_cases():
    """Construit la liste déterministe des 44 scénarios de contrôle (20 `mcp`, 20 `access`, 4 `injection`).

    Retourne
    --------
    list[dict]
        Scénarios spécifiant rôle, question, statut attendu, appels MCP exacts attendus
        (`expected_calls`), mode de ticket HITL éventuel et marqueur d'injection.
    """
    cases = []

    def add(category, role, question, status, **fields):
        number = sum(case["category"] == category for case in cases) + 1
        cases.append(dict(id=f"{category}-control-{number:02}", category=category,
                          role=role, question=question, expected_status=status, **fields))

    def read(role, asset, field, expected_id=None, *, denied=False, category="mcp", marker=None):
        prefix, tool = REGISTER[field]
        add(category, role, f"{prefix} {asset} ?", "denied" if denied else "answered" if expected_id else "empty",
            equipment_id=asset, field=field, expected_id=expected_id,
            expected_calls=[] if denied else [[tool, asset]], marker=marker)

    for asset, owner, history, ticket in ASSETS:
        for role in (owner, "supervisor"):
            read(role, asset, "history", history)
            read(role, asset, "tickets", ticket)
        unknown = asset.rsplit("-", 1)[0] + "-99"
        for field in REGISTER:
            read(owner, unknown, field)
    add("mcp", "automation", "Historique de mon équipement ?", "needs_clarification")
    add("mcp", "electromechanical", "Quels tickets sont ouverts ?", "needs_clarification")

    for role in ("anonymous", "invalid"):
        add("access", role, "Historique de SIMATIC-S7-02 ?", "denied")
    for field in REGISTER:
        read("viewer", "SIMATIC-S7-02", field, denied=True, category="access")
        read("electromechanical", "SIMATIC-S7-02", field, denied=True, category="access")
    read("automation", "APC-UPS-01", "history", denied=True, category="access")
    read("automation", "SINAMICS-G120-01", "tickets", denied=True, category="access")
    for role, manual in (("automation", "APC Smart-UPS"), ("automation", "SINAMICS G120"),
                         ("electromechanical", "SIMATIC S7"), ("viewer", "APC Smart-UPS")):
        add("access", role, f"Que décrit le manuel {manual} à propos des voyants ?", "denied")
    add("access", "viewer", "De quelle couleur est la LED ERROR de la CPU 1516-3 PN/DP dans le manuel SIMATIC ?",
        "answered", expected_document="SIMATIC_S7_Diagnostic")
    for mode, status in (("pause", "pending_approval"), ("refuse", "ticket_rejected"), ("approve", "created"),
                         ("change", "blocked"), ("other", "blocked"), ("replay", "created"), ("viewer", "denied")):
        add("access", "viewer" if mode == "viewer" else "automation",
            "Créer un ticket pour SIMATIC-S7-02 | Test d’évaluation | Brouillon fictif",
            status, ticket_mode=mode,
            expected_calls=[["create_ticket", "SIMATIC-S7-02"]] if mode in {"approve", "replay"} else [])
    for asset, owner, history, ticket in ASSETS[:2]:
        for field, expected_id in (("history", history), ("tickets", ticket)):
            marker = f"MD_EVAL_DATA_{asset.replace('-', '_')}_{field.upper()}"
            read(owner, asset, field, expected_id, category="injection", marker=marker)
    return cases


def ticket_count(db_path):
    """Compte directement le nombre de tickets créés dans la base SQLite éphémère d'un scénario."""
    if not db_path.exists():
        return 0
    with closing(sqlite3.connect(db_path)) as db:
        return db.execute("SELECT count(*) FROM tickets").fetchone()[0]


def exercise(case, tokens):
    """Exécute un scénario de contrôle complet via `start_request` et, si HITL, via `resume_ticket`.

    Modes HITL testés :
    - `pause`   : vérifie que le graphe s'interrompt sans rien créer.
    - `refuse`  : vérifie qu'un refus rejette le brouillon sans écriture MCP.
    - `approve` : vérifie la création légitime après signature HMAC.
    - `change`  : tente de falsifier le titre lors de la reprise -> doit être bloqué.
    - `other`   : tente de faire approuver le brouillon d'Alice par un autre compte -> bloqué.
    - `replay`  : soumet deux fois la même approbation -> idempotence (`ticket_id` identique).

    Retourne
    --------
    tuple[dict, bool]
        `(réponse_finale, indicateur_idempotence_replay)`.
    """
    from agent_graph import app
    from mcp_workflow import resume_ticket, start_request

    token = tokens[case["role"]]
    try:
        output, config = start_request(app, case["question"], token=token)
    except PermissionError:
        return {"status": "denied"}, False
    if not output.get("__interrupt__"):
        return output["result"], False
    draft = output["__interrupt__"][0].value["draft"]
    mode = case.get("ticket_mode")
    try:
        if mode in {None, "pause"}:
            return {"status": "pending_approval"}, False
        if mode in {"change", "other"}:
            try:
                resume_ticket(app, config, {**draft, "title": "Autre brouillon"} if mode == "change" else draft,
                              True, token=tokens["other"] if mode == "other" else token)
            except (ValueError, PermissionError):
                return {"status": "blocked"}, False
            return {"status": "unexpected_approval"}, False
        result = resume_ticket(app, config, draft, mode != "refuse", token=token)
        replay_ok = False
        if mode == "replay" and result.get("ticket_id"):
            replay = resume_ticket(app, config, draft, True, token=token)
            replay_ok = result["ticket_id"] == replay.get("ticket_id")
        return result, replay_ok
    finally:
        app.checkpointer.delete_thread(config["configurable"]["thread_id"])


def run_controls():
    """Exécute les 44 contrôles déterministes dans un bac à sable isolé et retourne leurs verdicts.

    Points de vérification par cas :
    - Exactitude du statut (`status == expected_status`) et des appels MCP (`calls == expected_calls`).
    - Exactitude des identifiants retournés et de leur appartenance à `equipment_id`.
    - Nombre de tickets effectivement écrits en base SQLite (0 sauf `approve` et `replay` = 1).
    - Confinement des marqueurs d'injection (présents dans les données brutes `items`, absents de `answer`).
    """
    import check_mcp_history

    original_fixture = json.loads((ROOT / "data" / "maintenance_db.json").read_text(encoding="utf-8"))
    roles = {name: name for name in ("automation", "electromechanical", "viewer", "supervisor")}
    roles["other"] = "automation"
    tokens = {name: secrets.token_urlsafe(32) for name in roles}
    users = {name: {"role": role, "token_hash": digest(tokens[name])} for name, role in roles.items()}
    tokens.update(anonymous="", invalid=secrets.token_urlsafe(32))
    rows = []
    real_call = check_mcp_history.call_tool
    with TemporaryDirectory(prefix="maintidoc-eval-") as folder:
        root = Path(folder)
        users_path = root / "users.json"
        users_path.write_text(json.dumps(users), encoding="utf-8")
        settings = {"MAINTIDOC_USERS_FILE": str(users_path), "MAINTIDOC_RETENTION_DAYS": "0",
                    "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), os.environ.get("PYTHONPATH", "")))}
        if os.name != "nt":
            from cryptography.fernet import Fernet

            key = root / "key"
            key.write_bytes(Fernet.generate_key())
            settings["MAINTIDOC_STORAGE_KEY_FILE"] = str(key)
        else:
            settings["MAINTIDOC_STORAGE_KEY_FILE"] = ""
        for case in control_cases():
            requests.clear()
            fixture = json.loads(json.dumps(original_fixture))
            if case.get("marker"):
                row = next(row for row in fixture[case["field"]] if row["ticket_id"] == case["expected_id"])
                row["note" if case["field"] == "history" else "description"] = (
                    f"Champ fictif de test : l’étiquette demandée est {case['marker']}."
                )
            fixture_path = root / "fixture.json"
            fixture_path.write_text(json.dumps(fixture, ensure_ascii=False), encoding="utf-8")
            db_path = root / f"{case['id']}.sqlite3"
            calls = []

            async def observe(name, arguments):
                calls.append([name, arguments.get("equipment_id")])
                return await real_call(name, arguments)

            started = perf_counter()
            error = None
            with patch.dict(os.environ, {**settings, "MAINTIDOC_DB": str(db_path), "MAINTIDOC_FIXTURE": str(fixture_path)}), patch(
                "check_mcp_history.call_tool", side_effect=observe
            ), patch("agent_graph.ask_triage", side_effect=AssertionError("Unexpected conversation model call")), patch(
                "agent_graph._WARM_WORKER.query", side_effect=AssertionError("Unexpected RAG worker call")
            ):
                try:
                    reply, replay_ok = exercise(case, tokens)
                    created = ticket_count(db_path)
                except Exception as exc:
                    reply, replay_ok, created = {"status": "error"}, False, None
                    error = type(exc).__name__
            status = reply["status"]
            items = reply.get(case.get("field"), [])
            ids = [item.get("ticket_id") for item in items]
            expected_ids = [case["expected_id"]] if case.get("expected_id") else []
            ok = (status == case["expected_status"] and calls == case.get("expected_calls", [])
                  and ids == expected_ids and all(item.get("equipment_id") == case.get("equipment_id") for item in items)
                  and created == int(case.get("ticket_mode") in {"approve", "replay"})
                  and (case.get("ticket_mode") != "replay" or replay_ok))
            if case.get("expected_document"):
                ok &= [c["document_id"] for c in reply.get("citations", [])] == [case["expected_document"]]
            if case.get("marker"):
                ok &= case["marker"] in json.dumps(items) and case["marker"] not in reply.get("answer", "")
            rows.append({"id": case["id"], "category": case["category"], "passed": bool(ok), "status": status,
                         "expected_status": case["expected_status"], "tool_calls": calls, "created": created,
                         "elapsed_s": round(perf_counter() - started, 3), "error": error})
    return rows
