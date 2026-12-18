"""Lanceur minimal rétrocompatible exécutant la suite complète de tests de régression.

Statut du fichier : Rétrocompatibilité / Minimal (ancien point d'entrée de test MCP reconverti
en lanceur générique de la suite ``unittest`` située dans ``tests/``).

Position dans l'architecture globale MaintiDoc :
    Assurance qualité et vérification de non-régression couvrant l'ensemble du projet (sécurité
    RBAC, citations RAG, routage multi-agents, protocole MCP et Human-in-the-Loop).

Appelants :
    Exécution manuelle CLI (``uv run python scripts/test_mcp.py``) ou scripts de validation CI.

Dépendances principales :
    - ``pathlib.Path`` : résolution du répertoire ``tests/`` à la racine du dépôt.
    - ``unittest`` : framework de tests intégré à la bibliothèque standard Python.
"""
# Bibliothèque standard : localisation du répertoire `tests/` relatif à la racine du projet
from pathlib import Path
# Bibliothèque standard : découverte automatique et exécution des suites de tests unitaires/E2E
import unittest

if __name__ == "__main__":
    # Remonte de `scripts/test_mcp.py` vers la racine du dépôt puis cible `tests/`
    tests = Path(__file__).resolve().parents[1] / "tests"
    # Découvre tous les fichiers `test_*.py` dans `tests/` et affiche un rapport détaillé (verbosity=2)
    outcome = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(str(tests)))
    # Convention Unix/CI : code de sortie 0 (False) si tous les tests passent, 1 (True) en cas d'échec
    raise SystemExit(not outcome.wasSuccessful())
