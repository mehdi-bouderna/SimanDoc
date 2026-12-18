"""Wrapper CLI minimal assurant la rétrocompatibilité avec l'ancien point d'entrée documentaire.

Statut du fichier : Rétrocompatibilité / Minimal (ne contient aucune logique propre ; délègue
intégralement l'exécution interactive à ``scripts/agent_graph.py``).

Position dans l'architecture globale MaintiDoc :
    Point d'entrée historique issu des premières étapes du projet (avant l'unification sous le
    graphe multi-agents LangGraph). Conservé pour que les anciennes commandes CLI (ex. :
    ``uv run python scripts/ask_maintidoc.py``) continuent de fonctionner sans duplication de code.

Appelants :
    Exécution directe en ligne de commande par un technicien ou un évaluateur.

Dépendances principales :
    - ``pathlib.Path`` : résolution robuste du chemin vers le fichier frère ``agent_graph.py``.
    - ``runpy.run_path`` : exécute ``agent_graph.py`` comme script principal (``__main__``)
      dans un espace de noms dédié.
"""
# Bibliothèque standard : localisation du script cible dans le même répertoire (`scripts/`)
from pathlib import Path
# Bibliothèque standard : exécution d'un script Python par chemin en déclenchant son bloc `__main__`
from runpy import run_path

if __name__ == "__main__":
    # Délègue directement à `scripts/agent_graph.py` comme s'il avait été lancé depuis le terminal
    run_path(str(Path(__file__).with_name("agent_graph.py")), run_name="__main__")
