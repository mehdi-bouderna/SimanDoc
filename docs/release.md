# MaintiDoc — Bilan avant le fine-tuning

Ce bilan suit les numéros de la [feuille de route](../MaintiDoc_SAN/Feuille%20de%20route%20MaintiDoc%20agentique.png), pas ceux des sections du [cahier des charges V2](../MaintiDoc_SAN/Projet%20IA%20G%C3%A9n%C3%A9rative%20Multi%20Modale%20V2.pdf). La base des étapes 1 à 5 est en place. La revue porte sur le code et les fichiers présents ; les tests et la démo de cette version restent à lancer sur Windows.

**Étape 1 — Stockage.** Deux collections Qdrant persistantes séparent les vecteurs texte et image. Les manifestes actuels contiennent 1 720 éléments texte/tableau/OCR et 273 figures issus de quatre PDF. Ces nombres décrivent les fichiers d’extraction, pas un nouveau comptage dans Qdrant. Le cahier des charges propose 30 à 50 documents autorisés : le corpus du prototype reste plus petit. L’indexation ignore les PDF absents de `DOCUMENTS` dans `security.py` ; ajoutez-y uniquement des manuels approuvés et leur famille. L’extraction traite maintenant toutes les pages par défaut et remplace le fichier OCR à chaque exécution. Les index sont mis à jour après validation des entrées.

**Étape 2 — Recherche.** BGE-M3 recherche les textes, tableaux et OCR ; CLIP recherche les figures si une photo est jointe ou si la question demande une figure. La fusion RRF opère par page, puis un petit reranker préentraîné sur mMARCO reclasse les extraits. Les citations sont vérifiées par rapport aux éléments transmis au modèle et les aperçus vérifient les empreintes des sources. Cela ne prouve pas que chaque affirmation est soutenue par la source : vérifiez ce point manuellement sur la démo. La recherche visuelle en français et un cas OCR réel restent à tester.

**Étape 3 — Orchestration.** LangGraph route vers le Triage Agent, la documentation ou le registre MCP. Qwen local répond aux messages conversationnels et oriente les demandes ambiguës vers les sources si nécessaire. Le catalogue est accessible sans modèle. Un parcours conjoint conserve les résultats et les besoins de clarification sans confondre les deux. Il n’y a pas de boucle autonome : une clarification attend une nouvelle saisie. Streamlit démarre le graphe directement. `scripts/api.py` est une façade FastAPI séparée et en lecture seule ; FastAPI n’est pas dans le verrou de dépendances et le chemin Streamlit → API du schéma n’est pas intégré.

**Étape 4 — MCP.** Trois outils permettent de lire l’historique, de lire les tickets ouverts et de créer un ticket à partir d’un brouillon explicitement approuvé. Le serveur vérifie le compte et le brouillon exact. Un incident de transport déclenche une seule nouvelle tentative avec le même identifiant d’approbation. Si le résultat reste incertain, consultez les tickets ouverts avant de soumettre une nouvelle demande. Le brouillon est saisi explicitement, pas déduit automatiquement d’une demande documentaire.

**Étape 5 — Gouvernance.** Le code applique authentification, rôles et groupes, filtrage Qdrant et accès aux sources, contrôle MCP côté serveur, normalisation des photos, audit minimal, délais et quotas. Les données récupérées ne choisissent pas les outils. Les réponses documentaires n’ont pas de champ d’action. Le scénario d’injection avec de vraies entrées PDF/OCR/photo, les délais sous charge et les parcours autorisé/refusé nécessitent encore une validation réelle. Gardez Qwen local et utilisez des données fictives pour la démo.

## Vérifier avant de passer à l’étape 6

```powershell
uv run python .\scripts\prepare_models.py
uv run python -m unittest discover -s tests -v
uv run streamlit run .\scripts\app_streamlit.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Testez d’abord « De quelle couleur est la LED ERROR de la CPU 1516-3 PN/DP dans le manuel SIMATIC ? ». Attendu : rouge, tableau `SIMATIC_S7_Diagnostic_p031_tab01`, page 31. C’est une lecture directe du tableau : testez aussi une question distincte avec photo et vérifiez la figure et la réponse produite par Qwen. Ajoutez une photo ambiguë, un exemple OCR et une demande conjointe document/historique. Pour `SIMATIC-S7-02`, vérifiez `INC-117` et `TKT-201`, puis essayez de refuser et d’approuver un brouillon. Reconnectez-vous avec le compte `lecteur` pour confirmer que le registre est inaccessible. Les tests automatisés incluent le rejeu d’un ticket et le rejet d’une citation inventée ; certains simulent le modèle et ne remplacent pas la démo complète.

## Reconstruire les index si le corpus change

Arrêtez Streamlit et gardez une copie des fichiers d’extraction et des index avant de les remplacer. Exécutez les commandes depuis la racine du projet. Pour conserver l’OCR, utilisez Tesseract avec les langues `fra` et `eng` :

```powershell
$env:TESSDATA_PREFIX = 'C:\Program Files\Tesseract-OCR\tessdata'
uv run python .\scripts\read_pdf.py --ocr --ocr-figures
uv run python .\scripts\index_text.py --rebuild
uv run python .\scripts\index_images.py --rebuild
uv run python .\scripts\index_visual_qdrant.py
```

Sans Tesseract, retirez les options `--ocr` et `--ocr-figures` ; le nouvel index ne contiendra alors pas d’OCR. Le script visuel refuse d’importer un cache qui ne correspond pas au manifeste actuel. `--max-pages` est réservé aux essais sur un corpus de travail séparé.

## Étape 6 — Hors périmètre de ce bilan

La consigne du professeur transmise pour ce projet est de fine-tuner **le modèle qui génère les réponses**, pas le reranker. Elle remplace l’indication des documents fournis. Aucun entraînement ni benchmark d’étape 6 n’a été lancé pendant cette revue.
