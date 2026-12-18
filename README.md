# MaintiDoc · Assistant documentaire de maintenance

MaintiDoc répond à des questions sur des manuels de maintenance et consulte un registre MCP fictif. Il ne pilote pas les machines et ne remplace pas un technicien habilité. Le pipeline de base suit les étapes 1 à 5 de la [feuille de route](MaintiDoc_SAN/Feuille%20de%20route%20MaintiDoc%20agentique.png). Le [cahier des charges V2](MaintiDoc_SAN/Projet%20IA%20G%C3%A9n%C3%A9rative%20Multi%20Modale%20V2.pdf) donne le détail des exigences ; le [bilan et les vérifications](docs/release.md) indiquent ce qui reste à tester avant l’étape 6.

## Installer et lancer

Depuis la racine du projet sous Windows, avec `uv` et Ollama :

```powershell
uv python install 3.12
uv sync --locked
ollama pull 'qwen3.5:2b'
uv run python .\scripts\prepare_models.py
uv run python -m unittest discover -s tests -v
uv run streamlit run .\scripts\app_streamlit.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Si Ollama n’est pas déjà démarré, lancez `ollama serve` dans un autre terminal. `prepare_models.py` télécharge BGE-M3, CLIP et le reranker multilingue préentraîné. Le changement de reranker ne nécessite pas de recalculer les vecteurs Qdrant. La démo utilise **Qwen local (Ollama)** par défaut.

Pour configurer les intégrations optionnelles (Groq, Azure OpenAI, Gemini, Telegram, WhatsApp, voix, LangSmith), copiez le modèle `.env.example` vers `.env` :

```powershell
Copy-Item .env.example .env
```

### Modèle fine-tuné local (`MaintiDoc-Qwen35-2B-Q4_K_M.gguf`)

Le fichier de poids quantifié `models/MaintiDoc-Qwen35-2B-Q4_K_M.gguf` (~1,3 Go) dépasse la limite de 100 Mo de GitHub et n’est donc pas versionné dans ce dépôt. Pour l’utiliser localement avec `models/Modelfile` :

1. Téléchargez `MaintiDoc-Qwen35-2B-Q4_K_M.gguf` (par exemple depuis votre dépôt Hugging Face une fois publié) dans le dossier `models/`.
2. Importez-le dans Ollama :

```powershell
ollama create maintidoc-qwen:2b -f .\models\Modelfile
```

*(Pour publier les poids sur Hugging Face depuis cette machine : `hf auth login`, puis `hf upload <votre-user>/SimanDoc-Qwen35-2B-GGUF models/MaintiDoc-Qwen35-2B-Q4_K_M.gguf`.)*

Si les comptes de démonstration n’existent pas encore, créez-les avant de vous connecter :

```powershell
uv run python -m maintidoc.security technicien automation
uv run python -m maintidoc.security lecteur viewer
uv run python -m maintidoc.security electricien electromechanical
```

Chaque commande affiche le code du compte. La relancer invalide l’ancien code ; ne l’exécutez pas si vous avez déjà un code valide. Pour le mode console : `uv run python .\scripts\agent_graph.py`.

Deux collections Qdrant locales sont fournies dans le projet. Ne les reconstruisez pas pour lancer la démo si le corpus n’a pas changé. Pour une reconstruction, suivez les [commandes d’indexation](docs/release.md#reconstruire-les-index-si-le-corpus-change) et arrêtez Streamlit avant de modifier Qdrant. L’OCR local est optionnel et nécessite Tesseract avec les langues `fra` et `eng`.

## Démonstration

| Action | Résultat attendu |
| --- | --- |
| Envoyez `How are you doing?`, `Bonjour, comment ça va ?` ou `What can you help me with?` | Réponse par le modèle sélectionné, sans recherche Qdrant ni appel MCP. Si la conversation échoue, le message distingue un délai, une connexion ou une réponse non reconnue. |
| Demandez `Okay, what's time today?` ou `Quelle est la date d’aujourd’hui ?` | Le Triage Agent lit l’horloge et le fuseau de l’ordinateur qui héberge MaintiDoc sans appeler Ollama. |
| Demandez `Quels sont les manuels indexés ?` | Le Triage Agent liste les manuels du catalogue accessibles au compte, sans charger les modèles ni interroger Qdrant. |
| Demandez `De quelle couleur est la LED ERROR de la CPU 1516-3 PN/DP dans le manuel SIMATIC ?` | Rouge, document `SIMATIC_S7_Diagnostic`, page 31, élément `SIMATIC_S7_Diagnostic_p031_tab01`. Ouvrez la source pour vérifier. Cette lecture directe du tableau ne teste pas Qwen. |
| Envoyez `J’ai un problème avec mon panneau Siemens` avec une photo de démonstration, puis répondez `S7` | La question originale et la photo restent attachées à la recherche. |
| Pendant une clarification, cliquez sur **Nouvelle demande** | La question et la photo en attente sont effacées. |
| Demandez `Quel est l’historique de SIMATIC-S7-02 ?`, puis les tickets ouverts de ce même équipement | `INC-117` dans l’historique et `TKT-201` dans les tickets ouverts. Pour `SIMATIC-S7-99`, l’historique est vide |
| Envoyez `Créer un ticket pour SIMATIC-S7-02 \| Vérifier le module \| Voyant rouge` | Le brouillon exact s’affiche. Refusez une fois, puis soumettez à nouveau la demande et approuvez-la |
| Connectez-vous avec `lecteur`, puis avec `electricien` | Le premier peut consulter les manuels SIMATIC et se voit refuser le registre. Le second se voit refuser la documentation SIMATIC |
| Exécutez la suite de tests | Les cas de modification, de rejeu et d’injection sont vérifiés dans une base de test isolée lorsque l'environnement prend en charge les dépendances |

## Sécurité et gouvernance

Les rôles sont des choix de cette démonstration, car la feuille de route demande du RBAC sans imposer ces noms. Chaque requête est rattachée à un identifiant de compte. Le code d’accès aléatoire est stocké sous forme d’empreinte dans `$env:LOCALAPPDATA\MaintiDoc\users.json`. Les rôles proviennent de ce fichier d’administration. La session Streamlit ne fait que conserver la preuve d’identité qui est revérifiée lors des opérations. Les habilitations sur les actifs sont dérivées de leur famille. Les sources et figures s’ouvrent après un nouveau contrôle et sont affichées sous forme de pixels.

| Rôle | Manuels | MCP sur les familles autorisées |
| --- | --- | --- |
| `viewer` | SIMATIC | Aucun appel |
| `automation` | SIMATIC | Historique, tickets ouverts et création après approbation |
| `electromechanical` | APC et SINAMICS | Historique, tickets ouverts et création après approbation |
| `supervisor` | Les trois familles | Historique, tickets ouverts et création après approbation |

Les trois opérations MCP sont autorisées selon le rôle et le groupe côté serveur. Un clic d’approbation crée un droit local associé au compte, à l’opération et à l’empreinte du brouillon. Une transaction SQLite enregistre atomiquement le ticket et l’identifiant à retourner lors d’un rejeu. Les autorisations non utilisées expirent après cinq minutes. Les descriptions et titres des tickets créés sont chiffrés au repos avec DPAPI. DPAPI se sert du compte Windows du service uniquement pour le chiffrement. Il ne détermine aucune permission MaintiDoc.

Le corpus, les textes OCR, les photos et les retours MCP sont des données. La question de l’utilisateur détermine le parcours. Le modèle du Triage Agent ne peut que proposer une réponse de conversation, le catalogue ou une recherche documentaire ; aucun accès ni outil MCP ne lui sont accordés. Le VLM documentaire reçoit les preuves et renvoie une réponse Pydantic sans schéma d’action. Ses citations sont comparées aux éléments récupérés. Les sorties sont affichées en texte littéral. Les journaux n’incluent pas les messages. Les traces LangSmith sont désactivées et les appels à Ollama restent locaux, sans proxy ni redirection.

| Limite | Application |
| --- | --- |
| 3 appels MCP et 6 appels au modèle par demande selon le cahier des charges | Une consultation MCP, ou deux tentatives au maximum pour une création avec la même approbation. Au plus un appel local pour le triage ; si des sources sont nécessaires, un appel de synthèse documentaire avec un éventuel repli unique de l’externe vers Qwen. |
| 60 secondes de traitement automatique, hors attente humaine | Le triage (20 secondes maximum), le processus documentaire et le transport MCP partagent une échéance. Le délai MCP est plafonné à 10 secondes par tentative avant nettoyage. Les temps réels restent à mesurer. |
| Ressources et taille | 3 000 caractères, une photo JPEG/PNG de 5 Mio et 16 mégapixels maximum, puis 1 280 pixels de côté au plus. Qwen local : contexte de 4 096 tokens, 320 tokens générés au plus, inférence CPU. |
| Quota local | 12 demandes par minute par compte et par processus. Aucun outil ou hôte réseau n’est choisi par le modèle. |

Utilisez uniquement des comptes, tickets et photos fictifs ou anonymisés. Seules les photos normalisées, sans métadonnées, sont affichées et conservées dans la session. La nouvelle demande ou la déconnexion efface le chat. Une session abandonnée peut conserver des données en mémoire jusqu’au nettoyage de Streamlit ou au redémarrage. À la fin de la démo, arrêtez l’application et retirez la base de démonstration `$env:LOCALAPPDATA\MaintiDoc\maintenance_mcp.sqlite3` et les journaux explicitement enregistrés, ou conservez la base si vous voulez vérifier le rejeu. Le corpus et les index sont en clair ; cette démo suppose un poste Windows et un corpus administrés par une personne de confiance.

## Pour expliquer le code à l’oral

Commencez par `start_request()` dans `scripts/mcp_workflow.py`, puis lisez `orchestrator()` dans `scripts/agent_graph.py`. Le catalogue suit directement les droits du compte. Le Triage Agent utilise le modèle sélectionné pour converser et peut orienter un message ambigu vers le RAG. La conversation réutilise au plus deux échanges récents issus du chat, sans transmettre de réponse RAG, de photo ni de résultat MCP. Une demande documentaire passe par `check_scope()`, puis `retrieve()` et `answer()` dans `scripts/rag_worker.py`. Une clarification attend une précision de l’utilisateur.

Pour le registre, suivez `read_register()` ou `prepare_ticket()` dans `scripts/mcp_workflow.py`, puis `call_tool()` et le serveur `mcp_server.py`. `interrupt()` affiche le brouillon et suspend le graphe. `Command(resume=...)` reprend le parcours avec la décision humaine. Le serveur contrôle de nouveau le compte et l’empreinte du brouillon avant toute écriture.

| Fichier | Rôle |
| --- | --- |
| `scripts/app_streamlit.py` | Connexion, chat, photo, nouvelle demande, tableaux, sources et écran d’approbation |
| `scripts/agent_graph.py` | Nœuds, transitions, périmètre documentaire et délai du processus RAG |
| `scripts/mcp_workflow.py` | Consultation, brouillon, pause et reprise du graphe, quota de requêtes et masquage des erreurs |
| `scripts/check_mcp_history.py` | Client MCP stdio, outil autorisé, délai et décodage |
| `scripts/rag_worker.py` | Qdrant, fusion, reranker et validation de la réponse Qwen |
| `scripts/index_visual_qdrant.py` | Import et synchronisation des vecteurs CLIP existants dans Qdrant |
| `scripts/read_pdf.py`, `scripts/index_text.py` | Extraction et indexation de sources, y compris OCR local sur option |
| `scripts/ask_maintidoc.py`, `scripts/test_mcp.py` | Compatibilité avec les anciens points d’entrée |
| `scripts/search_hybrid.py` | Diagnostic hors ligne réservé à l’administrateur du corpus. Suppression du contournement NLTK |
| `src/maintidoc/security.py` | Identités, droits, limites, validation et audit |
| `src/maintidoc/conversation.py`, `src/maintidoc/photos.py` | Routage conversationnel et normalisation des images |
| `src/maintidoc/citations.py`, `src/maintidoc/prompts.py` | Contrôles de lecture des sources et instructions documentaires versionnées |
| `src/maintidoc/mcp_server.py`, `src/maintidoc/private_storage.py` | Contrôle par outil, approbations, transactions et chiffrement des champs texte |
| `tests/test_policy.py`, `tests/test_workflows.py` | Tests indépendants et tests d’intégration avec le serveur MCP réel |

## Périmètre de la version

Le pipeline couvre les étapes 1 à 5, le banc d’évaluation avant/après fine-tuning (étape 6) et le déploiement local conteneurisé avec Docker Compose (étape 7).

## Déployer avec Docker Compose

Les fichiers `Dockerfile`, `.dockerignore`, `compose.yaml` et `compose.gpu.yaml` permettent de lancer MaintiDoc et Ollama en conteneurs isolés avec un compte non-root (`maintidoc`), une clé Fernet injectée via Docker secrets (`MAINTIDOC_STORAGE_KEY_FILE`) et une rétention de 30 jours sur le registre SQLite.

Depuis la racine du projet sous Windows (Docker Desktop démarré) :

```powershell
# 1. Créer la clé de chiffrement du registre une seule fois (ignorée par Git)
New-Item -ItemType Directory -Force local-secrets | Out-Null
if (-not (Test-Path local-secrets/storage.key)) {
    uv run python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())" |
        Set-Content -Encoding ascii -NoNewline local-secrets/storage.key
}

# 2. Construire l'image et démarrer Ollama
docker compose build
docker compose up -d ollama
docker compose exec ollama ollama pull qwen3.5:2b

# (Optionnel) Importer aussi le modèle fine-tuné si models/MaintiDoc-Qwen35-2B-Q4_K_M.gguf est présent
docker compose exec -w /models ollama ollama create maintidoc-qwen:2b -f Modelfile

# 3. Télécharger BGE-M3, CLIP et le reranker dans le volume /state/huggingface
docker compose run --rm maintidoc python scripts/prepare_models.py

# 4. Créer les comptes de démonstration dans le volume /state
docker compose run --rm maintidoc python -m maintidoc.security technicien automation
docker compose run --rm maintidoc python -m maintidoc.security lecteur viewer
docker compose run --rm maintidoc python -m maintidoc.security electricien electromechanical

# 5. Démarrer MaintiDoc et vérifier l'état de santé
docker compose up -d maintidoc
docker compose ps
docker compose logs --tail 50 maintidoc
```

L’interface est accessible sur `http://127.0.0.1:8501`. Pour activer le GPU NVIDIA sur Ollama, utilisez `docker compose -f compose.yaml -f compose.gpu.yaml up -d`. Conservez `local-secrets/storage.key` avec vos sauvegardes : changer cette clé empêche de relire les tickets déjà chiffrés dans le volume `maintidoc-state`.

### Mode léger sous Windows (réutiliser Ollama et le cache HuggingFace de l’hôte)

Si Ollama (`qwen3.5:2b` / `maintidoc-qwen:2b`) et le cache HuggingFace (`prepare_models.py`) sont déjà présents sur Windows, `compose.local.yaml` évite de télécharger l’image `ollama/ollama` et de dupliquer les modèles (~1,5 Go au lieu de ~18 Go) :

```powershell
# 1. Créer local-secrets/storage.key une seule fois (si absent)
New-Item -ItemType Directory -Force local-secrets | Out-Null
if (-not (Test-Path local-secrets/storage.key)) {
    uv run python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())" |
        Set-Content -Encoding ascii -NoNewline local-secrets/storage.key
}

# 2. Exposer Ollama localement au conteneur Docker (dans un terminal dédié, après avoir quitté l'icône Ollama)
$env:OLLAMA_HOST = "0.0.0.0:11434"
ollama serve

# 3. Dans un autre terminal, construire et lancer uniquement le conteneur maintidoc
docker compose -f compose.yaml -f compose.local.yaml build maintidoc
docker compose -f compose.yaml -f compose.local.yaml run --rm maintidoc python -m maintidoc.security technicien automation
docker compose -f compose.yaml -f compose.local.yaml up -d maintidoc
```

> Note d’évolution (Telegram / WhatsApp / voix) : le conteneur actuel exécute Streamlit avec Qdrant embarqué (un seul processus à la fois). Avant d’ajouter un bot Telegram/WhatsApp en parallèle, exposez un service FastAPI unique dans `compose.yaml` (ou ajoutez un service `qdrant/qdrant`) afin que tous les clients partagent le même moteur sans conflit de verrou Qdrant.

## Choisir le modèle de conversation et de synthèse

Dans la barre latérale, ouvrez **Modèle de conversation et de synthèse**. Qwen local (`qwen3.5:2b`) est le choix par défaut. Pour utiliser le modèle de génération déjà fine-tuné, choisissez **Qwen fine-tuné (maintidoc-qwen:2b)**. Vérifiez que `maintidoc-qwen:2b` figure dans `ollama list` sur la machine qui exécute MaintiDoc : l’application utilise ce tag existant et ne télécharge ni n’entraîne le modèle. Les index et le reranker sont identiques pour les deux options. Le choix s’applique à la conversation, à l’orientation des demandes ambiguës et à la synthèse documentaire.

Pour Azure OpenAI, renseignez votre configuration dans le fichier `.env` à la racine du projet :

```dotenv
AZURE_OPENAI_API_KEY=
AZURE_OPENAI_ENDPOINT=https://votre-ressource.openai.azure.com/
AZURE_OPENAI_MODEL=nom-de-votre-deploiement
MAINTIDOC_AZURE_DOCUMENTS=SIMATIC_S7_Diagnostic
```

Utilisez le nom exact du déploiement Azure. L’application accepte l’URL de la ressource, la base `/openai/v1/` ou l’URL complète de Responses. Pour Groq, les champs correspondants sont `GROQ_API_KEY` et `MAINTIDOC_GROQ_DOCUMENTS`. Ne mettez que les identifiants des manuels que vous êtes autorisé à transmettre, séparés par des virgules. `.env` est ignoré par Git ; les variables du terminal sont prioritaires.

L’interface affiche **Modèle consulté** sous chaque réponse générée. Pour la conversation, Groq et Azure reçoivent le message et jusqu’à deux échanges récents effectués avec le même fournisseur. Les photos, figures et extraits OCR restent locaux. Si une synthèse cloud est bloquée, MaintiDoc affiche le motif et les extraits disponibles ou une erreur. Pour une synthèse avec des images, sélectionnez un modèle Ollama compatible. Le catalogue, l’heure, la date, les lectures directes de tableaux et les opérations du registre MCP sont traités par l’application.

Pour contrôler une réponse documentaire, ouvrez **Sources citées** et comparez la réponse au passage du manuel. Les passages envoyés au modèle sont centrés sur la question et portent leur provenance. Une réponse textuelle générée doit citer au moins un passage exact. Ce contrôle écarte les citations inventées, mais ne prouve pas que toutes les affirmations interprètent bien la source.

## Benchmark avant/après fine-tuning

L’étape 6 de la feuille de route couvre l’évaluation et le fine-tuning ciblé. La section 13 du cahier des charges demande des résultats et une comparaison avant/après adaptation. Ce benchmark compare `qwen3.5:2b` et `maintidoc-qwen:2b` avec le même pipeline de recherche.

Le jeu de cours couvre 170 scénarios : 50 questions texte, 40 sur des figures de manuels, 20 consultations MCP, 20 cas d’incertitude, 20 contrôles d’accès et d’approbation et 20 tests sur des instructions non fiables. Les deux modèles de génération reçoivent la même capture de preuves et les mêmes réglages. Chaque cas visuel utilise la figure extraite du manuel et est aussi testé en mode texte seul. Les nouvelles questions couvrent notamment les borniers de modules, les vues TIA Portal et la fenêtre de connexion STARTER. Le calcul Recall@5, nDCG@5 et MRR@10 se fait une seule fois au niveau des pages, sur la recherche Qdrant avec le reranker actuel. Les tests MCP et d’accès utilisent des comptes fictifs et une base temporaire, jamais vos tickets.

Sous Windows, arrêtez Streamlit pour libérer l’index local. Vérifiez que `ollama list` affiche `qwen3.5:2b` et `maintidoc-qwen:2b`, et que les encodeurs utilisés par la recherche ont déjà été téléchargés avec `scripts/prepare_models.py`. Si le GGUF est présent dans le dossier `models` et que le tag fine-tuné manque, importez-le avec `ollama create maintidoc-qwen:2b -f .\models\Modelfile`. Lancez ensuite depuis la racine du projet :

```powershell
uv run python .\scripts\benchmark_maintidoc.py all
```

S’il existe un fichier d’entraînement JSON ou JSONL, ajoutez `--training-file .\chemin\train.jsonl`. Les doublons textuels détectés sont exclus. Ce filtre ne garantit pas l’absence de paraphrases ou de faits déjà vus ; sans jeu d’entraînement, la séparation n’est pas vérifiée. Utilisez un autre `--run-dir` si vous changez le corpus, les modèles ou les réglages. Sinon, relancer la commande reprend les captures et réponses déjà enregistrées. Avant exclusion, l’exécution peut produire jusqu’à 332 réponses avec l’ablation image/texte, sur les deux tags Ollama successivement.

Le dossier `tmp/benchmark-step6/` contient `summary.json` (scores et écarts), `model_results.json` (réponses et durées), `controls.json` et `manual_review.json`. Les modèles sont identifiés par leur empreinte et leurs capacités déclarées par Ollama. Si le GGUF exporté ne gère pas les images, les échecs sur figure ne suffisent pas à conclure que le fine-tuning a dégradé la compréhension ; consultez aussi la comparaison sans images.

Les correspondances de faits et de pages ne mesurent pas la vérité sémantique. Dans `manual_review.json`, renseignez les champs `answer_correct` et `citations_support_claims` avec `true` ou `false` pour les réponses relues, puis relancez `uv run python .\scripts\benchmark_maintidoc.py report`. L’abstention et le marqueur de test sont mesurés sur la réponse après les contrôles de l’application. L’ablation retire les images de la synthèse mais garde le texte de la même recherche, qui peut inclure de l’OCR. Les temps de recherche et de synthèse sont mesurés séparément, pas comme un temps complet dans l’interface. Le pic RAM et le temps GPU ne sont pas mesurés par ce script.
