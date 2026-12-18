"""Moteur RAG multimodal isolé en sous-processus (recherche hybride, RRF, Cross-Encoder, synthèse).

Statut du fichier : Actif cœur (exécuté en ligne dans un sous-processus persistant à chaud piloté
par ``scripts/agent_graph.py`` via ``_WarmRagWorker`` avec timeout strict imposé par le parent).

Position dans l'architecture globale MaintiDoc :
    Étape 3 — Cœur du pipeline RAG multimodal online (Retrieval-Augmented Generation).
    Ce module assure de bout en bout une requête documentaire authentifiée :
      1. Filtrage RBAC strict en amont sur Qdrant (``equipment_family`` + ``access_group``).
      2. Recherche hybride : sémantique texte **BGE-M3** (``top_k=12``), recherche visuelle
         **CLIP ViT-B/32** (``limit=5``) si photo ou mot-clé graphique, et recherche lexicale
         exacte (``exact_evidence``).
      3. Contrôle d'obsolescence par empreinte ``document_sha256`` contre le corpus courant.
      4. Fusion de rangs **RRF** (``k=60``) pour retenir les **6 meilleures pages**, puis
         construction d'un pool de **10 passages candidats**.
      5. Reclassement fin par **Cross-Encoder** (``mmarco-mMiniLMv2-L12-H384-v1`` local ou
         Cloudflare BGE-Reranker) pour sélectionner les **4 meilleurs passages** (+ au plus 1
         figure documentaire vérifiée par ``image_sha256``).
      6. Découpage par fenêtre pertinente (``relevant_excerpt``) et émission d'un résultat
         provisoire (``document_excerpt``) en secours avant appel LLM.
      7. Synthèse structurée (Ollama local/fine-tuné, Groq ou Azure OpenAI) forcée au schéma JSON
         Pydantic ``ModelAnswer``, suivie d'une validation stricte anti-hallucination (appartenance
         des citations + preuve textuelle verbatim ``evidence_quote``).

Appelants :
    - ``scripts/agent_graph.py`` (classe ``_WarmRagWorker``) en mode serveur persistant
      ``--serve`` (protocole IPC JSON-Lines sur ``stdin``/``stdout``, avancement sur ``stderr``).
    - Exécution CLI ponctuelle (lecture d'une requête JSON unique sur ``stdin``).

Dépendances principales :
    - ``pydantic`` : validation stricte du contrat JSON (``extra="forbid"``, ``strict=True``).
    - ``langsmith`` (``@traceable``) : observabilité des étapes retriever et synthèse LLM.
    - ``qdrant_client``, ``llama_index``, ``sentence_transformers`` (imports paresseux à la
      demande pour ne pas alourdir le démarrage à froid).
    - ``ollama``, ``langchain_core.prompts.ChatPromptTemplate``, ``PIL.Image``.
    - Backends internes : ``maintidoc.{cloudflare_bge, roboflow_clip, groq_backend, azure_backend,
      citations, prompts, security, tracing}``.

Justification de l'isolation par sous-processus :
    En Python, un thread bloqué dans une inférence C++/PyTorch (BGE-M3, CLIP, Cross-Encoder) ou
    un appel réseau lent ne peut pas être interrompu de manière fiable. Exécuter le RAG dans un
    processus dédié permet au superviseur (``agent_graph.py``) de tuer proprement le worker en
    cas de dépassement de budget temps, tout en gardant les poids en RAM (``@lru_cache``) entre
    requêtes normales via ``--serve``.
"""
# Bibliothèque standard : décodage Base64 de la photo utilisateur transmise via IPC JSON
import base64
# Bibliothèque standard : mise en cache mémoire (singleton) des modèles locaux lourds en mode --serve
from functools import lru_cache
# Bibliothèque standard : redirige tout `print()` parasite des bibliothèques tierces vers stderr
# afin que stdout reste un canal IPC JSON-Lines parfaitement propre.
from contextlib import redirect_stdout
# Bibliothèque standard : lecture d'une photo décodée en mémoire sans écrire de fichier temporaire
from io import BytesIO
# Bibliothèque standard : sérialisation/désérialisation des requêtes, sources et réponses JSON
import json
# Bibliothèque standard : configuration stricte de l'environnement hors-ligne avant import ML
import os
# Bibliothèque standard : nettoyage, tokenisation, détection d'intention visuelle et dé-césure
import re
# Bibliothèque standard : accès à stdin, stdout, stderr et aux arguments (--serve)
import sys
# Bibliothèque standard : mesure fine de latence (perf_counter) et échéances monotones (monotonic)
import time
# Bibliothèque standard : type littéral fermé pour les statuts autorisés de réponse
from typing import Literal

# --- Politique de sécurité et de déterminisme runtime (avant tout import HuggingFace/PyTorch) ---
# L'inférence en production utilise exclusivement le cache local pré-rempli par `prepare_models.py` :
# aucun téléchargement réseau vers Hugging Face Hub n'est autorisé au runtime, et CUDA est masqué
# pour garantir un comportement reproductible et maîtrisé sur CPU.
# Runtime inference uses the local model cache. Download weights during setup.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

# LangSmith : décorateur de traçabilité (nœuds retriever et llm) avec filtrage des secrets
from langsmith import traceable
# Pydantic v2 : définition et validation stricte des schémas JSON structurés imposés au LLM
from pydantic import BaseModel, ConfigDict, Field, ValidationError

# Constantes modèles/fournisseurs et connecteurs cloud (Cloudflare, Roboflow, Groq, Azure, Ollama)
from maintidoc import (
    BGE_PROVIDERS, CLIP_PROVIDERS, IMAGE_EMBEDDING_MODEL, LOCAL_DOCUMENT_MODELS, OLLAMA_MODEL,
    RERANKER_MAX_LENGTH, RERANKER_MODEL, RERANKER_PROVIDERS, TEXT_EMBEDDING_MODEL, azure_backend,
    cloudflare_bge, groq_backend, ollama_url, roboflow_clip,
)
# Outils de citation : résolution sécurisée d'image (vérification RBAC + SHA-256) et preuve exacte
from maintidoc.citations import DATA, citation_image, exact_evidence
# Prompt système anti-hallucination et son numéro de version (enregistré pour la traçabilité)
from maintidoc.prompts import ANSWER_SYSTEM, ANSWER_VERSION
# Sécurité RBAC : référentiel des documents/familles, budget temps, authentification par jeton
from maintidoc.security import DOCUMENTS, FAMILIES, PROCESS_SECONDS, authenticate, document_allowed
# Propagation du contexte de trace LangSmith à travers la frontière inter-processus (IPC)
from maintidoc.tracing import agent_tracing_context, safe_trace_inputs

# Sauvegarde du véritable stdout avant toute redirection via redirect_stdout(sys.stderr) :
# seules les réponses JSON (provisoire ou finale) sont écrites sur OUTPUT.
OUTPUT = sys.stdout
# Hyperparamètres de génération Ollama local :
# - temperature=0.1 : quasi-déterministe, réduit fortement la créativité et les hallucinations
# - num_ctx=4096    : fenêtre de contexte dimensionnée pour 4 extraits (~4200 car.) + prompt + schéma
# - num_predict=320 : plafond de tokens générés pour borner la latence CPU et éviter les digressions
# - num_gpu=0       : exécution CPU homogène
LOCAL_ANSWER_OPTIONS = {"temperature": 0.1, "num_ctx": 4096, "num_predict": 320, "num_gpu": 0}


def mark_stage(stage):
    """Émet un marqueur d'avancement sur ``stderr`` destiné au superviseur ``_WarmRagWorker``.

    Objectif :
        Informer en temps réel le processus parent (et donc la barre de progression Streamlit) de
        l'étape courante (``retrieval``, ``visual``, ``rerank``, ``ollama``, ``groq``, ``azure``)
        sans polluer le flux JSON de ``stdout``.

    Paramètres :
        stage (str) : identifiant court de l'étape du pipeline RAG.
    """
    print(f"MAINTIDOC_STAGE={stage}", file=sys.stderr, flush=True)


class Citation(BaseModel):
    """Référence bibliographique normalisée pointant vers un élément précis d'un manuel.

    Configuration ``extra="forbid"`` et ``strict=True`` : rejette tout champ inattendu et toute
    coercition implicite de type (ex. : une chaîne à la place d'un entier de page >= 1).
    """

    model_config = ConfigDict(extra="forbid", strict=True)
    document_id: str
    page: int = Field(ge=1)
    element_id: str


class Answer(BaseModel):
    """Contrat de sortie public d'une réponse documentaire vérifiée par MaintiDoc.

    Champs :
        status : ``answered`` (réponse sourcée), ``needs_clarification`` (question ambiguë), ou
            ``insufficient_evidence`` (les manuels autorisés ne permettent pas de conclure).
        answer : texte de synthèse borné à 2200 caractères.
        citations : liste d'au plus 8 références ``Citation`` vérifiées.
        uncertainties : points d'incertitude ou limites explicites (au plus 5).
    """

    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["answered", "needs_clarification", "insufficient_evidence"]
    answer: str = Field(min_length=1, max_length=2200)
    citations: list[Citation] = Field(max_length=8)
    uncertainties: list[str] = Field(default_factory=list, max_length=5)


class ModelAnswer(Answer):
    """Schéma JSON interne imposé directement au LLM lors de la génération structurée.

    Justification technique (anti-hallucination) :
        1. Au lieu de demander au LLM de recopier des identifiants complexes (``document_id``,
           ``element_id``) où il pourrait commettre des fautes de frappe, on lui demande de citer
           uniquement les **numéros entiers des sources** (1..N) qui lui ont été fournies.
        2. Le champ ``evidence_quote`` oblige le modèle à extraire un court passage verbatim de la
           source citée ; ``resolve_model_answer()`` vérifie ensuite par programme que cette
           citation existe réellement dans l'extrait source.
    """

    citations: list[int] = Field(description="Numéros des sources fournies, à partir de 1.", max_length=8)
    evidence_quote: str = Field(
        default="", max_length=600,
        description="Court passage exact (moins de 200 caractères) de la première source textuelle citée, ou chaîne vide.",
    )


def _dehyphenate(text: str) -> str:
    """Recompose les mots coupés par un trait d'union de fin de ligne dans les PDF.

    Exemple : ``"ali- mentation"`` devient ``"alimentation"``. Utile pour ne pas rejeter une
    citation verbatim légitime lorsque le LLM a naturellement recollé une césure typographique.
    """
    return re.sub(r"([A-Za-zÀ-ÿ])-\s+([A-Za-zÀ-ÿ])", r"\1\2", text)


def _quote_supported(quote: str, excerpt: str) -> bool:
    """Vérifie qu'une citation ``evidence_quote`` est effectivement appuyée par l'extrait source.

    Objectif :
        Détecter les hallucinations où le LLM invente une phrase ou déforme une valeur numérique
        tout en prétendant citer un extrait valide.

    Étapes de vérification (du plus strict au plus tolérant aux artefacts PDF) :
        1. Longueur minimale : au moins 12 caractères (empêche les citations triviales comme "LED").
        2. Correspondance exacte par sous-chaîne : ``quote in excerpt``.
        3. Correspondance après dé-césure (``_dehyphenate``) pour les mots coupés en fin de ligne.
        4. Tolérance maîtrisée aux tableaux PDF multi-colonnes désentrelacés : exige au moins 4
           tokens alphanumériques et vérifie que **100 % des tokens** de la citation apparaissent
           dans l'extrait (y compris les mots recomposés à partir d'un radical coupé par tiret).

    Paramètres :
        quote (str) : citation extraite du champ ``evidence_quote`` du LLM (espaces normalisés).
        excerpt (str) : texte normalisé de l'extrait documentaire cité.

    Retour :
        bool : ``True`` si la citation est prouvée dans l'extrait, ``False`` sinon.
    """
    if len(quote) < 12:
        return False
    if quote in excerpt:
        return True
    norm_quote = _dehyphenate(quote)
    norm_excerpt = _dehyphenate(excerpt)
    if norm_quote in norm_excerpt:
        return True
    # Tolérance aux citations issues de tableaux PDF multi-colonnes désentrelacés, uniquement si
    # chaque mot/nombre de la citation figure bien dans l'extrait source.
    # Allow de-interleaved multi-column PDF table quotes only when every token is present in the excerpt.
    quote_tokens = re.findall(r"[A-Za-zÀ-ÿ0-9+]+", norm_quote.casefold())
    if len(quote_tokens) < 4:
        return False
    raw_tokens = set(re.findall(r"[A-Za-zÀ-ÿ0-9+]+", excerpt.casefold()))
    excerpt_tokens = raw_tokens | set(re.findall(r"[A-Za-zÀ-ÿ0-9+]+", norm_excerpt.casefold()))
    # Capture les radicaux coupés par un tiret en fin de ligne (ex. "tempéra-") pour reconstruire
    # un mot complet si sa seconde moitié existe dans `raw_tokens`.
    hyphen_stems = {stem.casefold() for stem in re.findall(r"([A-Za-zÀ-ÿ]{2,})-(?:\s|$)", excerpt)}

    def token_present(token: str) -> bool:
        if token in excerpt_tokens:
            return True
        return any(token.startswith(stem) and token[len(stem):] in raw_tokens for stem in hyphen_stems)

    return all(token_present(token) for token in quote_tokens)


def resolve_model_answer(raw, evidence, *, has_images: bool = False):
    """Valide la sortie JSON brute du LLM, résout les numéros de sources et vérifie la citation.

    Objectif :
        Constituer la barrière anti-hallucination finale entre le LLM et l'utilisateur : une
        réponse ``answered`` n'est acceptée que si ses indices de sources existent, si au moins
        une preuve textuelle verbatim (``evidence_quote``) est vérifiée dans le texte cité (sauf
        réponse purement visuelle sur schéma/OCR lorsqu'une image est jointe) et si ``check_citations``
        passe.

    Paramètres :
        raw (str) : chaîne JSON brute renvoyée par Ollama, Groq ou Azure.
        evidence (list[dict]) : liste ordonnée des extraits transmis au prompt (indexés 1..N).
        has_images (bool) : indique si une photo utilisateur ou un schéma documentaire a été fourni.

    Retour :
        dict : réponse conforme au contrat ``Answer`` (enrichie de ``support`` si une preuve
        verbatim a été validée), ou repli sécurisé ``insufficient_evidence``.

    Appelants :
        ``generated_answer()``.
    """
    # 1. Validation structurelle stricte via Pydantic (rejette JSON malformé ou types invalides)
    try:
        answer = ModelAnswer.model_validate_json(raw)
    except ValidationError:
        return insufficient()
    # 2. Contrôle de bornes : interdit au LLM d'inventer un numéro de source inexistant (ex. source 9)
    if any(not 1 <= number <= len(evidence) for number in answer.citations):
        return insufficient()
    # Résolution des numéros (base 1) vers les enregistrements réels avec déduplication en ordre
    cited = [evidence[number - 1] for number in dict.fromkeys(answer.citations)]
    data = answer.model_dump(exclude={"evidence_quote"})
    # 3. Récupération défensive : si le modèle a répondu et fourni un `evidence_quote` exact mais
    # a oublié de remplir le tableau `citations`, on retrouve automatiquement la source correspondante.
    if answer.status == "answered" and not cited and answer.evidence_quote.strip():
        quote = " ".join(answer.evidence_quote.strip(' \t\n"«»“”').split())
        recovered = next(
            (row for row in evidence if row.get("modality") != "schema"
             and _quote_supported(quote, " ".join(row.get("text", "").split()))),
            None,
        )
        if recovered is not None:
            cited = [recovered]
    # Convertit les enregistrements résolus en objets Citation officiels (document_id, page, element_id)
    data["citations"] = [reference(row) for row in cited]
    # 4. Vérification de la preuve textuelle verbatim pour toute réponse affirmative citant du texte
    if answer.status == "answered":
        text_cited = [row for row in cited if row.get("modality") != "schema"]
        visual_cited = has_images and any(row.get("modality") in {"schema", "ocr"} for row in cited)
        if text_cited:
            quote = " ".join(answer.evidence_quote.strip(' \t\n"«»“”').split())
            matched = next(
                (row for row in text_cited if _quote_supported(quote, " ".join(row.get("text", "").split()))),
                None,
            )
            if matched is not None:
                # Trace exacte de la preuve vérifiée (affichable/auditable pour justifier la réponse)
                data["support"] = {**reference(matched), "quote": quote}
            elif not visual_cited:
                # Rejet sécurisé : aucune preuve verbatim trouvée dans les extraits cités
                return insufficient("Le modèle n’a pas donné de citation textuelle vérifiable dans l’extrait. "
                                    "Précisez le modèle de l’équipement ou la page du manuel.")
    return check_citations(data, evidence)


def insufficient(message="Les références disponibles ne suffisent pas à appuyer une réponse."):
    """Construit une réponse normalisée ``insufficient_evidence`` sans aucune citation inventée.

    Principe de sûreté industrielle : en maintenance critique (automates, onduleurs, variateurs),
    il est préférable de s'abstenir explicitement plutôt que de fournir une procédure hallucinée.
    """
    return {"status": "insufficient_evidence", "answer": message, "citations": [], "uncertainties": []}


def reference(record):
    """Extrait le triplet de provenance canonique ``(document_id, page, element_id)`` d'un extrait."""
    return {"document_id": record["document_id"], "page": int(record["page_number"]),
            "element_id": record["element_id"]}


def check_citations(answer, evidence):
    """Vérifie l'appartenance stricte des citations aux preuves récupérées et la cohérence du statut.

    Objectif :
        Dernier garde-fou garantissant qu'aucune citation hors corpus autorisé ne peut sortir du
        worker et qu'une réponse ``answered`` possède toujours au moins une citation et un texte
        non vide. Note : cette fonction contrôle l'appartenance aux sources (et non l'inférence
        sémantique, déjà encadrée par ``evidence_quote``).

    Paramètres :
        answer (dict) : dictionnaire de réponse déjà désérialisé.
        evidence (list[dict]) : preuves autorisées fournies au LLM.

    Retour :
        dict : ``answer`` si valide, sinon ``insufficient()``.
    """
    def key(item):
        return item["document_id"], item["page"], item["element_id"]

    allowed = {key(reference(record)) for record in evidence}
    if any(key(citation) not in allowed for citation in answer["citations"]):
        return insufficient()
    if answer["status"] == "answered" and not answer["citations"]:
        return insufficient()
    if not answer["answer"].strip():
        return insufficient()
    return answer


def validate_answer(raw, evidence):
    """Valide directement un JSON déjà au format public ``Answer`` (utilisé par les tests unitaires)."""
    try:
        answer = Answer.model_validate_json(raw).model_dump()
    except ValidationError:
        return insufficient()
    return check_citations(answer, evidence)


def relevant_excerpt(question, record, limit=1050):
    """Extrait la fenêtre de texte la plus pertinente d'un enregistrement dans une limite de caractères.

    Objectif :
        Respecter la fenêtre de contexte du Cross-Encoder (``limit=1300``) et du LLM local
        (``limit=1050``, ``num_ctx=4096``) sans tronquer arbitrairement la fin d'une page ou
        casser la structure d'un tableau technique.

    Stratégies selon la modalité :
        - **Texte court** (``len(text) <= limit``) : retourné intégralement sans perte.
        - **Tableau** (``modality == "table"``) : conserve systématiquement la **ligne d'en-tête**
          (indispensable pour interpréter les colonnes) puis sélectionne les lignes ayant le plus
          fort recouvrement lexical avec la question, enfin réordonne les lignes conservées dans
          leur ordre d'apparition original.
        - **Texte continu / OCR** : génère des fenêtres glissantes de taille ``limit`` avec un
          **pas de 50 %** (``limit // 2``), rognées proprement aux frontières de mots pour éviter
          les mots coupés, et choisit la fenêtre maximisant le nombre de termes communs avec la
          question (après filtrage des mots vides FR/EN).

    Paramètres :
        question (str) : question de l'utilisateur.
        record (dict) : enregistrement issu de ``texts.json``, ``tables.json`` ou ``ocr.json``.
        limit (int) : budget maximal en caractères (défaut : 1050 pour la synthèse LLM).

    Retour :
        str : extrait prêt pour le reranker ou le prompt LLM.
    """
    text = record["text"].strip()
    if len(text) <= limit:
        return text
    # Extraction des mots-clés significatifs (>= 3 caractères) en retirant les mots outils FR/EN
    terms = set(re.findall(r"\w{3,}", question.casefold())) - {
        "quelle", "quel", "quelles", "quels", "dans", "selon", "manuel", "pour", "avec", "les", "des", "une",
        "the", "which", "what", "does", "with", "from", "manual", "how",
    }

    def overlap(passage):
        # Score lexical simple : cardinal de l'intersection entre mots-clés question et passage
        return len(terms.intersection(re.findall(r"\w{3,}", passage.casefold())))

    if record.get("modality") == "table":
        # Pour les tableaux, on préserve toujours l'en-tête et des lignes entières (jamais coupées)
        header, *rows = text.splitlines()
        remaining = limit - len(header)
        kept = []
        # Trie les lignes par recouvrement décroissant, ajoute tant que le budget caractères suffit
        for index, row in sorted(enumerate(rows), key=lambda entry: -overlap(entry[1])):
            if row.strip() and len(row) + 1 <= remaining:
                kept.append((index, row))
                remaining -= len(row) + 1
        # Restaure l'ordre original des lignes retenues (sorted(kept) trie sur `index`)
        return "\n".join([header, *(row for _, row in sorted(kept))]) if kept else ""

    # Fenêtres glissantes chevauchantes (recouvrement de 50 % pour ne jamais couper une phrase clé
    # entre deux blocs consécutifs).
    windows = []
    for start in range(0, len(text), max(1, limit // 2)):
        end = start + limit
        piece = text[start:end]
        # Ajuste le début et la fin sur des espaces pour ne jamais livrer de mot tronqué
        if start and not text[start - 1].isspace():
            piece = piece.split(None, 1)[1] if len(piece.split(None, 1)) == 2 else ""
        if end < len(text) and not text[end].isspace():
            piece = piece.rsplit(None, 1)[0] if len(piece.rsplit(None, 1)) == 2 else ""
        windows.append(piece.strip())
    # Retourne la fenêtre maximisant le recouvrement lexical (départage sur la longueur utile)
    return max(windows, key=lambda piece: (overlap(piece), len(piece)))


def page_key(record):
    """Retourne la clé de regroupement par page ``(document_id, page_number)`` pour la fusion RRF."""
    return record["document_id"], int(record["page_number"])


def fuse_rrf(text_hits, image_hits, k=60):
    """Fusionne les classements texte (BGE-M3) et visuel (CLIP) par Reciprocal Rank Fusion (RRF).

    Formule mathématique (Cormack et al., 2009) :
        ``score(p) = sum_i ( 1 / (k + rang_i(p)) )`` avec ``k = 60``.
        Chaque modalité (texte, image) ne vote qu'une seule fois par page ``p`` (via l'ensemble
        ``seen``), en prenant le meilleur rang obtenu par cette page dans la modalité.

    Justification technique :
        Les scores cosinus de BGE-M3 (1024-dim) et de CLIP (512-dim) n'ont ni la même distribution
        ni la même dynamique. RRF ne dépend que des **rangs**, ce qui élimine tout besoin de
        calibration fragile, tout en favorisant fortement les pages confirmées à la fois par le
        texte et par les schémas.

    Paramètres :
        text_hits (list[dict]) : résultats Qdrant issus de ``maintidoc_text``.
        image_hits (list[dict]) : résultats Qdrant issus de ``maintidoc_visual``.
        k (int) : constante d'amortissement (défaut : 60).

    Retour :
        list[tuple[str, int]] : clés ``(document_id, page_number)`` triées par score RRF décroissant.
    """
    scores = {}
    for hits in (text_hits, image_hits):
        # Déduplication par modalité : une page qui a à la fois un bloc texte et 2 tableaux dans
        # text_hits ne doit pas recevoir 3 votes textuels qui écraseraient le signal visuel.
        seen = set()
        for rank, record in enumerate(hits, start=1):
            key = page_key(record)
            if key not in seen:
                scores[key] = scores.get(key, 0.0) + 1 / (k + rank)
                seen.add(key)
    return sorted(scores, key=scores.get, reverse=True)


@lru_cache(maxsize=1)
def text_embedder():
    """Charge paresseusement et met en cache le bi-encodeur texte local **BGE-M3** (1024-dim, CPU).

    Le décorateur ``@lru_cache(maxsize=1)`` garantit un chargement unique par cycle de vie du
    worker ``--serve`` (gain de plusieurs secondes sur toutes les requêtes suivantes).
    """
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    return HuggingFaceEmbedding(model_name=TEXT_EMBEDDING_MODEL, device="cpu")


@lru_cache(maxsize=1)
def visual_embedder():
    """Charge paresseusement et met en cache le double encodeur **CLIP ViT-B/32** (512-dim, CPU)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(IMAGE_EMBEDDING_MODEL, device="cpu")


@lru_cache(maxsize=1)
def reranker():
    """Charge paresseusement et met en cache le **Cross-Encoder** local (``mmarco-mMiniLMv2``).

    Différence Bi-Encoder vs Cross-Encoder :
        - Le **Bi-Encoder** (BGE-M3 / CLIP) encode requête et document *séparément* en vecteurs
          fixes -> très rapide pour fouiller tout l'index Qdrant, mais sans attention croisée.
        - Le **Cross-Encoder** prend la paire ``(question, passage)`` concaténée et applique une
          self-attention complète entre tous les tokens de la question et du passage -> précision
          nettement supérieure, mais trop lent sur tout le corpus, d'où son usage ciblé sur les
          10 meilleurs candidats issus de RRF.
    """
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER_MODEL, device="cpu", max_length=RERANKER_MAX_LENGTH)


def _record_timing(timings: list[dict] | None, component: str, start: float):
    """Ajoute une mesure de latence (en secondes, précision ms) à la liste de métriques."""
    if timings is not None:
        timings.append({"component": component, "duration_s": round(time.perf_counter() - start, 3)})


def _point_metadata(payload: dict) -> dict:
    """Extrait le dictionnaire de métadonnées d'un point Qdrant créé via LlamaIndex.

    LlamaIndex sérialise le ``TextNode`` complet dans le champ ``_node_content`` du payload
    Qdrant ; cette fonction sait relire ce champ lorsque l'on interroge Qdrant directement (mode
    BGE-M3 Cloudflare sans instancier LlamaIndex).
    """
    raw_node = payload.get("_node_content")
    if isinstance(raw_node, str):
        try:
            meta = json.loads(raw_node).get("metadata")
            if isinstance(meta, dict):
                return meta
        except ValueError:
            pass
    return payload


@traceable(run_type="retriever", name="rag_retrieve", process_inputs=safe_trace_inputs)
def retrieve(question, photo, actor, documents, *, ranked_pages=None, timings=None,
             clip_provider="local", bge_provider="local", reranker_provider="local"):
    """Exécute la cascade complète de recherche hybride, fusion RRF et reclassement Cross-Encoder.

    Objectif :
        Identifier les **4 meilleurs passages** autorisés (et au plus **1 schéma documentaire**
        vérifié par SHA-256) répondant à ``question`` et à l'éventuelle ``photo`` utilisateur,
        sous contrôle d'accès RBAC strict à chaque étape.

    Architecture en entonnoir (justification des hyperparamètres Top-K) :
        1. **Recherche texte Qdrant (`top_k=12`)** : rappel large via BGE-M3 (Cloudflare ou local)
           avec pré-filtrage Qdrant ``equipment_family`` + ``access_group`` (un utilisateur ne peut
           jamais voir remonter un vecteur hors de son périmètre RBAC).
        2. **Recherche visuelle Qdrant (`limit=5`)** : déclenchée si une photo est jointe ou si la
           question évoque un élément visuel (schéma, figure, plan...). Si texte + photo sont tous
           deux présents, leurs vecteurs CLIP normalisés sont moyennés ``(v_text + v_photo) / 2``.
        3. **Contrôle de fraîcheur SHA-256** : croise les hits Qdrant avec les JSON courants
           (``texts.json``, ``tables.json``, ``ocr.json``) pour rejeter tout vecteur périmé.
        4. **Fusion RRF (`k=60`, top `6` pages)** : combine les rangs texte et image au niveau page.
        5. **Pool de `10` candidats** : rassemble les éléments des 6 meilleures pages, enrichis par
           deux signaux déterministes : ``exact_evidence`` (recherche lexicale/exacte de codes
           défauts/références) et ``visual_passage`` (texte de la page du meilleur schéma CLIP).
        6. **Reclassement Cross-Encoder (`10` -> `4` passages finaux)** : score chaque paire
           ``(question, extrait_1300_car)`` via Cloudflare BGE-Reranker ou CrossEncoder local,
           puis ne conserve que les **4 meilleurs passages** pour limiter le bruit et le phénomène
           *Lost in the Middle* dans la fenêtre de contexte du LLM.

    Paramètres :
        question (str) : requête (éventuellement enrichie du tour précédent pour la recherche).
        photo (bytes | None) : image JPEG/PNG validée fournie par le technicien.
        actor : objet utilisateur authentifié (rôle et groupes RBAC).
        documents (list[str]) : liste des identifiants de manuels autorisés pour cette requête.
        ranked_pages (list | None) : liste optionnelle remplie avec l'ordre final des pages (debug/eval).
        timings (list[dict] | None) : accumulateur de latences par composant.
        clip_provider, bge_provider, reranker_provider (str) : choix ``local`` vs fournisseur cloud.

    Retour :
        tuple[list[dict], list[str]] : ``(corpus, images)`` où ``corpus`` contient jusqu'à 4
        passages textuels/tabulaires (+ 1 entrée descriptive si une figure est jointe) et
        ``images`` les chemins disque vérifiés des figures documentaires à passer au VLM.
    """
    # Imports paresseux : évite de charger Pillow et qdrant_client si le worker n'en a pas besoin
    from PIL import Image
    from qdrant_client import QdrantClient, models

    def permitted(row):
        # Double vérification RBAC côté Python (défense en profondeur en plus du filtre Qdrant) :
        # vérifie que le document est dans le périmètre demandé, correspond à sa famille et est
        # autorisé pour l'acteur courant.
        doc = row.get("document_id")
        return (doc in documents and row.get("access_group") == FAMILIES[DOCUMENTS[doc]]
                and document_allowed(actor, doc, row["access_group"]))

    image_hits = []
    # Déclenchement conditionnel de CLIP : évite de charger/appeler CLIP sur une pure question
    # textuelle qui ne mentionne ni photo ni schéma/figure/diagramme.
    visual_requested = photo is not None or re.search(
        r"\b(?:sch[ée]mas?|figures?|images?|photos?|illustrations?|plans?|diagrammes?)\b",
        question, re.I,
    )
    families = sorted({DOCUMENTS[doc] for doc in documents})
    qdrant = QdrantClient(path=str(DATA / "qdrant_db"))
    try:
        # --- Étape A : Recherche sémantique texte (BGE-M3 Cloud avec repli automatique local) ---
        cloud_text_vec = None
        if bge_provider == "cloudflare":
            t0 = time.perf_counter()
            cloud_text_vec = cloudflare_bge.embed_text(question, timeout=30.0)
            if cloud_text_vec is not None:
                _record_timing(timings, "RAG · Encodage BGE-M3 Cloud (Cloudflare)", t0)
            else:
                _record_timing(timings, "RAG · BGE-M3 Cloud indisponible (repli local)", t0)

        if cloud_text_vec is not None:
            t0 = time.perf_counter()
            # Pré-filtrage RBAC directement dans Qdrant avant la recherche de plus proches voisins
            text_filter = models.Filter(must=[
                models.FieldCondition(key="equipment_family", match=models.MatchAny(any=families)),
                models.FieldCondition(key="access_group", match=models.MatchAny(any=sorted(actor.groups))),
            ])
            # top_k=12 : rappel suffisant pour capturer plusieurs pages, tableaux et blocs OCR
            points = qdrant.query_points(
                collection_name="maintidoc_text", query=cloud_text_vec.tolist(),
                query_filter=text_filter, limit=12, with_payload=True,
            ).points
            text_hits = [
                meta for hit in points if hit.payload
                and permitted(meta := _point_metadata(hit.payload))
            ]
            _record_timing(timings, "RAG · Recherche texte Qdrant (BGE-M3 Cloud)", t0)
        else:
            # Chemin local : LlamaIndex + HuggingFaceEmbedding (BAAI/bge-m3) sur CPU
            from llama_index.core import VectorStoreIndex
            from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters
            from llama_index.vector_stores.qdrant import QdrantVectorStore

            bge_cold = text_embedder.cache_info().currsize == 0
            t0 = time.perf_counter()
            embed = text_embedder()
            _record_timing(timings, "RAG · Chargement BGE-M3 local (à froid)" if bge_cold else "RAG · Chargement BGE-M3 local (cache)", t0)
            t0 = time.perf_counter()
            store = QdrantVectorStore(client=qdrant, collection_name="maintidoc_text")
            index = VectorStoreIndex.from_vector_store(store, embed_model=embed)
            # Filtres de métadonnées LlamaIndex traduits en filtres Qdrant natifs (RBAC strict)
            filters = MetadataFilters(filters=[
                MetadataFilter(key="equipment_family", value=families, operator=FilterOperator.IN),
                MetadataFilter(key="access_group", value=sorted(actor.groups), operator=FilterOperator.IN),
            ])
            hits = index.as_retriever(similarity_top_k=12, filters=filters).retrieve(question)
            text_hits = [hit.node.metadata for hit in hits if permitted(hit.node.metadata)]
            _record_timing(timings, "RAG · Recherche texte (BGE-M3 local + Qdrant)", t0)

        # --- Étape B : Recherche visuelle multimodale (CLIP ViT-B/32 Cloud ou local) ---
        if visual_requested:
            mark_stage("visual")
            visual = None
            used_cloud_clip = False
            if clip_provider == "roboflow":
                t0 = time.perf_counter()
                visual = roboflow_clip.encode_query(question, photo, timeout=30.0)
                if visual is not None:
                    used_cloud_clip = True
                    _record_timing(timings, "RAG · Encodage CLIP Cloud (Roboflow)", t0)
                else:
                    _record_timing(timings, "RAG · CLIP Cloud indisponible (repli local)", t0)
            if visual is None:
                clip_cold = visual_embedder.cache_info().currsize == 0
                t0 = time.perf_counter()
                clip = visual_embedder()
                _record_timing(timings, "RAG · Chargement CLIP local (à froid)" if clip_cold else "RAG · Chargement CLIP local (cache)", t0)
                t0 = time.perf_counter()
                # Encodage normalisé L2 de la requête texte dans l'espace commun CLIP 512-dim
                visual = clip.encode([question], normalize_embeddings=True)[0]
                if photo:
                    # Fusion multimodale tardive dans l'espace latent CLIP : barycentre entre
                    # l'embedding de la question texte et l'embedding de la photo terrain.
                    with Image.open(BytesIO(photo)) as image:
                        visual = (visual + clip.encode([image], normalize_embeddings=True)[0]) / 2
                _record_timing(timings, "RAG · Encodage CLIP local", t0)
            t0 = time.perf_counter()
            # Pré-filtrage RBAC sur la collection visuelle dédiée `maintidoc_visual`
            image_filter = models.Filter(must=[
                models.FieldCondition(key="document_id", match=models.MatchAny(any=documents)),
                models.FieldCondition(key="access_group", match=models.MatchAny(any=sorted(actor.groups))),
            ])
            # limit=5 : top-5 des schémas les plus proches par similarité cosinus
            image_hits = [hit.payload for hit in qdrant.query_points(
                collection_name="maintidoc_visual", query=visual.tolist(),
                query_filter=image_filter, limit=5, with_payload=True,
            ).points if hit.payload and permitted(hit.payload)]
            search_label = (
                "RAG · Recherche visuelle Qdrant (CLIP Cloud)"
                if used_cloud_clip else "RAG · Recherche visuelle Qdrant (CLIP local)"
            )
            _record_timing(timings, search_label, t0)
    finally:
        # Libère impérativement le verrou Qdrant avant de poursuivre vers le reranker et le LLM
        qdrant.close()

    # --- Étape C : Contrôle d'intégrité/fraîcheur, fusion RRF et constitution des 10 candidats ---
    # Ne retient que les enregistrements issus de l'extraction courante autorisée, même si un
    # point Qdrant provenait d'une version antérieure d'un manuel (vérification `document_sha256`).
    # Use only current, authorized extraction records, even if a stored hit is stale.
    t0 = time.perf_counter()
    records = []
    for filename in ("texts.json", "tables.json", "ocr.json"):
        path = DATA / "processed" / filename
        if path.is_file():
            records.extend(row for row in json.loads(path.read_text(encoding="utf-8")) if permitted(row))
    versions = {row["element_id"]: row["document_sha256"] for row in records}
    text_hits = [hit for hit in text_hits if hit.get("document_sha256") and
                 versions.get(hit["element_id"]) == hit["document_sha256"]]
    # Fusion RRF (k=60) sur les pages : on garde les 6 meilleures pages multimodales
    pages = fuse_rrf(text_hits, image_hits)[:6]
    page_order = {page: position for position, page in enumerate(pages)}
    corpus = [row for row in records if page_key(row) in page_order]
    corpus.sort(key=lambda row: page_order[page_key(row)])
    hits_order = {row["element_id"]: rank for rank, row in enumerate(text_hits)}
    candidates = sorted(corpus, key=lambda row: hits_order.get(row["element_id"], len(text_hits)))
    # Injection garantie de deux signaux complémentaires (extras) dans le pool de 10 candidats :
    # 1. `exact_evidence` : recherche lexicale exacte (codes défauts Fxxxx, références précises)
    #    qui compense les angles morts de la recherche purement dense sur les codes alphanumériques.
    # 2. `visual_passage` : texte de la page contenant le schéma CLIP classé #1.
    visual_passage = next((row for row in corpus if page_key(row) == page_key(image_hits[0])), None) if image_hits else None
    extras = []
    for row in (exact_evidence(question, records), visual_passage):
        if row is not None and row not in extras:
            extras.append(row)
    # Pool borné à exactement 10 candidats maximum avant le reclassement Cross-Encoder coûteux
    candidates = [row for row in candidates if row not in extras][:10 - len(extras)] + extras
    _record_timing(timings, "RAG · Fusion RRF & sélection corpus", t0)

    # --- Étape D : Reclassement fin (Cross-Encoder Cloud ou local) sur les 10 candidats ---
    if len(candidates) > 1:
        mark_stage("rerank")
        # Fenêtre de 1300 caractères adaptée au max_length du Cross-Encoder (512 tokens)
        passages = [relevant_excerpt(question, row, limit=1300) for row in candidates]
        reranked = False
        if reranker_provider == "cloudflare":
            t0 = time.perf_counter()
            order = cloudflare_bge.rerank(question, passages, timeout=30.0)
            if order is not None:
                candidates = [candidates[idx] for idx in order]
                reranked = True
                _record_timing(timings, "RAG · Reclassement Cloud (Cloudflare BGE-Reranker)", t0)
            else:
                _record_timing(timings, "RAG · Reranker Cloud indisponible (repli local)", t0)
        if not reranked:
            rerank_cold = reranker.cache_info().currsize == 0
            t0 = time.perf_counter()
            ranker = reranker()
            _record_timing(timings, "RAG · Chargement Reranker local (à froid)" if rerank_cold else "RAG · Chargement Reranker local (cache)", t0)
            t0 = time.perf_counter()
            # Le Cross-Encoder évalue conjointement chaque paire (question, passage) par
            # attention croisée complète et produit un logit de pertinence par candidat.
            pairs = [(question, passage) for passage in passages]
            scores = ranker.predict(pairs)
            candidates = [row for _, row in sorted(zip(scores, candidates), key=lambda item: -item[0])]
            _record_timing(timings, "RAG · Reclassement local (CrossEncoder)", t0)
    # Sélection finale des 4 meilleurs passages pour la synthèse (compromis couverture / précision /
    # fenêtre de contexte 4096 tokens).
    corpus = candidates[:4]

    # --- Étape E : Sélection d'au plus 1 schéma documentaire vérifié (RBAC + SHA-256) ---
    images = []
    for row in image_hits:
        if page_key(row) in page_order:
            # citation_image revérifie les droits RBAC, le confinement chemin et le hash image_sha256
            path = citation_image(actor, reference(row), expected_hash=row.get("image_sha256"))
            if path:
                images.append(str(path))
                corpus.append({**row, "text": "Figure documentaire jointe."})
                break
    if ranked_pages is not None:
        ranked_pages.extend(dict.fromkeys(page_key(row) for row in [*corpus, *candidates[4:]]))
    return corpus, images


def record_generation(reply, requested, provider, *, model=None, fallback_reason=None):
    """Attache les métadonnées de génération (fournisseur demandé vs effectif, modèle, repli)."""
    reply["generation"] = {
        "requested": requested, "provider": provider, "model": model, "fallback_reason": fallback_reason,
    }
    return reply


def generated_answer(content, evidence, model, *, requested, provider, fallback_reason=None, has_images=False):
    """Valide la réponse LLM via ``resolve_model_answer`` et ajoute les empreintes de versions.

    Les empreintes enregistrées (modèle LLM, version du prompt système, modèle reranker et
    ``document_sha256`` de chaque manuel cité) assurent la reproductibilité et l'auditabilité.
    """
    reply = resolve_model_answer(content, evidence, has_images=has_images)
    reply["versions"] = {
        "model": model,
        "prompt": ANSWER_VERSION,
        "reranker": RERANKER_MODEL,
        "documents": {row["document_id"]: row["document_sha256"] for row in evidence},
    }
    return record_generation(reply, requested, provider, model=model, fallback_reason=fallback_reason)


def answer(request):
    """Point d'entrée principal d'une requête documentaire dans le worker RAG isolé.

    Objectif :
        Authentifier l'acteur à partir du jeton fourni, restreindre les documents autorisés,
        enrichir éventuellement la requête de recherche avec le tour précédent (pour résoudre les
        coréférences courtes comme « Et pour la LED SF ? »), exécuter ``retrieve()`` puis
        ``answer_from_records()``, et attacher les métriques complètes ``timings``.

    Paramètres :
        request (dict) : payload IPC envoyé par ``agent_graph.py`` (``question``, ``documents``,
            ``credential``, ``provider``, ``bge_provider``, ``clip_provider``, ``reranker_provider``,
            optionnellement ``photo`` en Base64, ``session_context``, ``deadline``,
            ``langsmith_headers``).

    Retour :
        dict : réponse structurée conforme au contrat MaintiDoc avec ``timings`` et ``generation``.
    """
    t_worker = time.perf_counter()
    timings: list[dict] = []
    deadline = request.get("deadline")
    requested = request.get("provider", "ollama")
    # Re-authentification systématique côté worker (principe Zero-Trust entre processus)
    actor = authenticate(request["credential"])
    documents = [doc for doc in request["documents"] if document_allowed(actor, doc)]
    if not documents:
        reply = record_generation(insufficient(), requested, "none")
        reply["timings"] = {"worker_total_s": round(time.perf_counter() - t_worker, 3), "components": timings}
        return reply
    # Décodage Base64 strict (validate=True rejette tout caractère non Base64)
    photo = base64.b64decode(request["photo"], validate=True) if request.get("photo") else None
    question = request["question"]
    session_context = request.get("session_context") or []
    # Validation des fournisseurs contre les listes blanches (repli silencieux sur "local")
    clip_provider = request.get("clip_provider", "local")
    if clip_provider not in CLIP_PROVIDERS:
        clip_provider = "local"
    bge_provider = request.get("bge_provider", "local")
    if bge_provider not in BGE_PROVIDERS:
        bge_provider = "local"
    reranker_provider = request.get("reranker_provider", "local")
    if reranker_provider not in RERANKER_PROVIDERS:
        reranker_provider = "local"
    # Enrichissement de la requête de recherche pour les questions de suivi courtes (< 140 car.) :
    # préfixe la dernière question utilisateur du même fil afin d'aider BGE-M3 à retrouver le bon
    # sujet même si la question actuelle contient un pronom ("celui-ci", "et sa couleur ?").
    retrieval_query = question
    if session_context and len(question) < 140 and "\nPrécision du technicien : " not in question:
        prev_user = next(
            (str(m.get("content", "")).strip() for m in reversed(session_context)
             if m.get("role") == "user" and str(m.get("content", "")).strip() not in question),
            "",
        )
        if prev_user:
            retrieval_query = f"{prev_user}\n{question}"
    mark_stage("retrieval")
    trace_parent = request.get("langsmith_headers")
    trace_meta = {
        "actor": actor.name,
        "provider": requested,
        "bge_provider": bge_provider,
        "clip_provider": clip_provider,
        "reranker_provider": reranker_provider,
        "documents": documents,
    }
    # Raccorde la trace du sous-processus worker à la trace parente LangSmith via `trace_parent`
    with agent_tracing_context(parent=trace_parent, tags=["rag_worker", requested], metadata=trace_meta):
        t_ret = time.perf_counter()
        records, images = retrieve(retrieval_query, photo, actor, documents, timings=timings,
                                   clip_provider=clip_provider, bge_provider=bge_provider,
                                   reranker_provider=reranker_provider)
        if not timings:
            _record_timing(timings, "RAG · Recherche documentaire", t_ret)
        reply = answer_from_records(question, records, images, photo=photo, requested=requested,
                                    deadline=deadline, emit_excerpts=True, timings=timings,
                                    session_context=session_context)
    reply["timings"] = {"worker_total_s": round(time.perf_counter() - t_worker, 3), "components": timings}
    return reply


@traceable(run_type="llm", name="rag_synthesis", process_inputs=safe_trace_inputs)
def answer_from_records(question, records, images, *, photo, requested, deadline,
                        emit_excerpts=False, seed=None, timings=None, session_context=None):
    """Synthétise une réponse sourcée et validée à partir des extraits déjà sélectionnés.

    Objectif :
        Construire le prompt final avec les sources numérotées, émettre éventuellement un message
        provisoire de secours (``document_excerpt``), interroger le modèle sélectionné (Groq,
        Groq Qwen, Azure OpenAI ou Ollama local/fine-tuné) avec sortie JSON contrainte par le
        schéma ``ModelAnswer``, puis valider strictement les citations et ``evidence_quote``.

    Paramètres :
        question (str) : question posée par le technicien.
        records (list[dict]) : jusqu'à 4 extraits textuels/tabulaires (+ éventuelle figure).
        images (list[str]) : chemins d'images documentaires à joindre au VLM.
        photo (bytes | None) : photo terrain envoyée par le technicien (placée en premier).
        requested (str) : fournisseur demandé (``ollama``, ``ollama_finetuned``, ``groq``,
            ``groq_qwen``, ``azure``).
        deadline (float | None) : horodatage monotone limite de fin de traitement.
        emit_excerpts (bool) : si ``True``, envoie sur ``OUTPUT`` une réponse provisoire contenant
            les 2 meilleurs extraits avant l'appel LLM (repli gracieux en cas de timeout).
        seed (int | None) : graine aléatoire optionnelle (reproductibilité en évaluation).
        timings (list[dict] | None) : accumulateur de durées par étape.
        session_context (list[dict] | None) : au plus 6 derniers tours de conversation.

    Retour :
        dict : réponse finale validée (``answered``, ``needs_clarification``,
        ``insufficient_evidence``, ``document_excerpt`` ou ``error``).

    Exceptions possibles :
        - ``TimeoutError`` : si le budget temps est déjà épuisé avant l'appel Ollama.
        - ``ollama.ResponseError`` : relancée pour les erreurs Ollama autres que les cas connus
          (400 image non supportée par le modèle fine-tuné, 404 tag absent).
    """
    from langchain_core.prompts import ChatPromptTemplate
    from ollama import Client, ResponseError

    t_prep = time.perf_counter()
    # 1. Extraction d'une fenêtre ciblée (<= 1050 car.) par passage pour tenir dans num_ctx=4096
    evidence = []
    for row in records:
        excerpt = relevant_excerpt(question, row)
        if excerpt:
            evidence.append({**row, "text": excerpt})
    if not evidence:
        _record_timing(timings, "RAG · Préparation des extraits", t_prep)
        return record_generation(insufficient(), requested, "none")

    # 2. Vérification de politique cloud (ex. : clé configurée, règles de gouvernance des données)
    cloud_backend = {"groq": groq_backend, "groq_qwen": groq_backend, "azure": azure_backend}.get(requested)
    cloud = cloud_backend.settings() if cloud_backend else None
    fallback_reason = cloud_backend.block_reason(
        evidence, has_images=bool(photo or images), config=cloud,
    ) if cloud_backend else None

    # 3. Mécanisme de dégradation gracieuse (provisional=True) :
    # Envoie immédiatement sur stdout un colis de secours contenant les 2 meilleurs extraits vérifiés.
    # Si le LLM dépasse le timeout, `_WarmRagWorker` tue le worker et renvoie ces extraits utiles
    # au technicien au lieu d'une erreur vide.
    sources = [row for row in evidence if row.get("modality") != "schema"][:2] if emit_excerpts else []
    if sources:
        excerpt_reply = {
            "status": "document_excerpt",
            "answer": "La synthèse n’a pas abouti. Voici les extraits récupérés :\n\n"
                      + "\n\n".join(row["text"] for row in sources),
            "citations": [reference(row) for row in sources],
            "uncertainties": [],
        }
        print(json.dumps({
            **record_generation(excerpt_reply, requested, "none", fallback_reason=fallback_reason),
            "provisional": True,
        }), file=OUTPUT, flush=True)

    # 4. Assemblage du contexte conversationnel récent (6 derniers tours, tronqués à 320 car.)
    # avec consigne explicite de ne jamais inventer un fait absent des sources numérotées.
    context_lines = []
    for turn in (session_context or [])[-6:]:
        role = turn.get("role")
        content = str(turn.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            speaker = "Technicien" if role == "user" else "MaintiDoc"
            context_lines.append(f"- {speaker} : {content[:320]}")
    context_block = (
        "Contexte récent de la conversation (pour résoudre les références ou précisions, "
        "sans jamais inventer un fait absent des sources) :\n" + "\n".join(context_lines) + "\n\n"
        if context_lines else ""
    )
    # Prompt structuré via LangChain ChatPromptTemplate (séparation nette instructions système / données)
    instructions = ChatPromptTemplate.from_messages([
        ("system", ANSWER_SYSTEM),
        ("human", "{context}Question : {question}\nPhoto utilisateur en premier : {has_photo}\n"
                  "Sources numérotées, avec leur provenance : {sources}"),
    ])
    messages = instructions.format_messages(
        context=context_block, question=question, has_photo=bool(photo),
        sources=json.dumps([
            {"source": number, **reference(row), "type": row["modality"], "text": row["text"]}
            for number, row in enumerate(evidence, start=1)
        ], ensure_ascii=False),
    )
    chat_messages = [{"role": "system", "content": messages[0].content},
                     {"role": "user", "content": messages[1].content}]
    # Schéma JSON issu de ModelAnswer : transmis au moteur de décodage structuré (Structured Outputs)
    schema = ModelAnswer.model_json_schema()
    _record_timing(timings, "RAG · Préparation prompt & extraits", t_prep)
    # Ordre conventionnel annoncé dans le prompt : photo utilisateur en premier, puis schéma manuel
    attached_images = ([photo] if photo else []) + list(images)
    remaining = None if deadline is None else deadline - time.monotonic()

    # --- Branche 1 : Fournisseurs Cloud (Groq / Groq Qwen / Azure OpenAI) ---
    if cloud_backend is not None:
        if fallback_reason is None:
            # Exige au moins 5 s de budget restant avant de lancer un appel réseau cloud
            if remaining is None or remaining >= 5:
                mark_stage(requested)
                t_llm = time.perf_counter()
                timeout = 60.0 if remaining is None else min(15, remaining)
                if requested in {"groq", "groq_qwen"}:
                    model = (groq_backend.VISION_MODEL
                             if (attached_images or requested == "groq_qwen") else groq_backend.MODEL)
                    kwargs = {"api_key": cloud["GROQ_API_KEY"]}
                    if attached_images:
                        kwargs["images"] = attached_images
                    if requested == "groq_qwen":
                        kwargs["model"] = model
                    content = groq_backend.complete(chat_messages, schema, timeout=timeout, **kwargs)
                else:
                    model = cloud["AZURE_OPENAI_MODEL"] or azure_backend.DEFAULT_MODEL
                    kwargs = {"config": cloud}
                    if attached_images:
                        kwargs["images"] = attached_images
                    content = azure_backend.complete(chat_messages, schema, timeout=timeout, **kwargs)
                _record_timing(timings, f"Synthèse LLM · {requested.capitalize()} ({model})", t_llm)
                if content:
                    t_val = time.perf_counter()
                    reply = generated_answer(content, evidence, model, requested=requested, provider=requested,
                                             has_images=bool(attached_images))
                    _record_timing(timings, "RAG · Validation Pydantic & citations", t_val)
                    return reply
                fallback_reason = "cloud_failed"
            else:
                fallback_reason = "time_budget"
        # Si le backend cloud est bloqué, indisponible ou sans budget, on restitue les extraits
        # vérifiés plutôt que de basculer silencieusement vers un autre fournisseur non demandé.
        unavailable = {
            "status": "error",
            "answer": "Le modèle sélectionné n’a pas pu produire la synthèse. Consultez le motif ou sélectionnez un autre modèle.",
            "citations": [], "uncertainties": [],
        }
        return record_generation(excerpt_reply if sources else unavailable, requested, "none",
                                 fallback_reason=fallback_reason)

    # --- Branche 2 : Synthèse 100 % locale via Ollama (Qwen3.5 VLM ou modèle fine-tuné MaintiDoc) ---
    mark_stage("ollama")
    remaining = None if deadline is None else deadline - time.monotonic()
    if remaining is not None and remaining <= 0:
        raise TimeoutError("Délai documentaire dépassé.")
    model = LOCAL_DOCUMENT_MODELS.get(requested, OLLAMA_MODEL)
    options = LOCAL_ANSWER_OPTIONS.copy()
    if seed is not None:
        options["seed"] = seed
    t_llm = time.perf_counter()
    # Sécurité SSRF/proxy : trust_env=False ignore les variables HTTP_PROXY du système et
    # follow_redirects=False bloque toute redirection HTTP vers un hôte tiers.
    client = Client(host=ollama_url(), timeout=remaining,
                    trust_env=False, follow_redirects=False)
    try:
        # format=schema active le décodage contraint par grammaire JSON côté Ollama ;
        # think=False désactive les chaînes de pensée longues (latence réduite sur CPU) ;
        # keep_alive="5m" maintient le modèle chargé en RAM entre requêtes rapprochées.
        raw = client.chat(
            model=model,
            messages=[chat_messages[0], {**chat_messages[1],
                       "images": ([photo] if photo else []) + images}],
            format=schema, think=False, keep_alive="5m", options=options,
        )
    except ResponseError as error:
        _record_timing(timings, f"Synthèse LLM · Ollama ({model})", t_llm)
        # Cas pédagogique connu : le modèle texte fine-tuné ne possède pas d'encodeur vision
        if requested == "ollama_finetuned" and error.status_code == 400 and attached_images:
            return record_generation({
                "status": "error",
                "answer": f"Le modèle {model} ne prend pas en charge les images. Sélectionnez Qwen local (qwen3.5:2b), Azure ou Groq pour analyser une photo.",
                "citations": [], "uncertainties": [],
            }, requested, "none")
        if requested != "ollama_finetuned" or error.status_code != 404:
            raise
        return record_generation({
            "status": "error",
            "answer": f"Ollama ne trouve pas {model}. Vérifiez que ce tag figure dans ollama list.",
            "citations": [], "uncertainties": [],
        }, requested, "none")
    _record_timing(timings, f"Synthèse LLM · Ollama ({model})", t_llm)
    t_val = time.perf_counter()
    reply = generated_answer(raw["message"]["content"], evidence, model,
                             requested=requested, provider="ollama",
                             has_images=bool(attached_images))
    _record_timing(timings, "RAG · Validation Pydantic & citations", t_val)
    return reply


def serve():
    """Boucle serveur persistante (protocole JSON-Lines) gardant les encodeurs chauds en RAM.

    Objectif :
        Traiter successivement chaque requête JSON reçue sur ``sys.stdin`` (une par ligne) et
        écrire la réponse JSON sur ``OUTPUT`` (``stdout`` original) tout en redirigeant toute
        sortie standard accidentelle des bibliothèques ML vers ``sys.stderr``.

    Appelants :
        ``_WarmRagWorker._start()`` dans ``scripts/agent_graph.py`` (option ``--serve``).
    """
    for line in sys.stdin:
        if not line.strip():
            continue
        with redirect_stdout(sys.stderr):
            response = answer(json.loads(line))
        print(json.dumps(response), file=OUTPUT, flush=True)


if __name__ == "__main__":
    # Mode persistant (--serve) utilisé par agent_graph.py, ou mode one-shot pour débogage/tests
    if "--serve" in sys.argv[1:]:
        serve()
    else:
        with redirect_stdout(sys.stderr):
            response = answer(json.load(sys.stdin))
        print(json.dumps(response))
