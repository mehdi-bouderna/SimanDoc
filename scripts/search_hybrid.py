"""Script de diagnostic offline pour tester la recherche hybride (BGE-M3 + CLIP + RRF).

Statut du fichier : Diagnostic offline (outil de test/démonstration réservé à l'administrateur
du corpus ; n'est PAS utilisé en production par l'application utilisateur).

Position dans l'architecture globale MaintiDoc :
    Prototype / outil de vérification de l'Étape 3 — Recherche hybride multimodale.
    Permet de vérifier rapidement, après indexation, que :
      - Qdrant (``maintidoc_text``) renvoie bien les pages/tableaux pertinents via BGE-M3 ;
      - le cache CLIP (``clip_schemas.npz``) retrouve les schémas techniques pertinents ;
      - la fusion de rangs **RRF (Reciprocal Rank Fusion)** combine efficacement les deux modalités.

Avertissement sécurité (à mentionner en soutenance) :
    Contrairement à ``scripts/rag_worker.py`` (moteur de production), ce script de diagnostic
    n'applique **aucun filtrage RBAC** (``access_group``), n'exécute pas le Cross-Encoder de
    reclassement et ne vérifie pas les empreintes SHA-256. Il est strictement destiné au
    diagnostic local par l'administrateur du corpus.

Appelants :
    Exécution manuelle CLI (``uv run python scripts/search_hybrid.py``).

Dépendances principales :
    - ``llama_index`` (``VectorStoreIndex``, ``HuggingFaceEmbedding``, ``QdrantVectorStore``) :
      interrogation sémantique de la collection Qdrant ``maintidoc_text`` avec BGE-M3.
    - ``sentence_transformers.SentenceTransformer`` : encodage CLIP ViT-B/32 de la requête visuelle.
    - ``numpy`` : calcul vectorisé de la similarité cosinus par produit matriciel.
    - ``qdrant_client.QdrantClient`` : connexion embarquée à ``data/qdrant_db``.
"""
# Bibliothèque standard : chargement des métadonnées associées au cache visuel CLIP
import json
# Bibliothèque standard : lecture portable du fichier clip_metadata.json
from pathlib import Path
# NumPy : chargement de la matrice d'embeddings CLIP et produit scalaire vectorisé
import numpy as np
# Sentence-Transformers : charge le double encodeur CLIP ViT-B/32 pour encoder la requête texte
from sentence_transformers import SentenceTransformer
# LlamaIndex : interface de haut niveau pour construire un retriever sur un vector store existant
from llama_index.core import VectorStoreIndex
# Wrapper Hugging Face de LlamaIndex pour le bi-encodeur multilingue BAAI/bge-m3
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
# Adaptateur LlamaIndex vers la base vectorielle Qdrant
from llama_index.vector_stores.qdrant import QdrantVectorStore
# Client Qdrant embarqué pointant sur le dossier local data/qdrant_db
from qdrant_client import QdrantClient

# --- 1. Chargement des modèles d'embedding et des bases vectorielles ---
# 1. Load models & databases
print("Loading BGE-M3, Qdrant, and CLIP...")
# Bi-encodeur texte BGE-M3 (1024 dimensions, multilingue FR/EN) exécuté sur CPU
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3", device="cpu")
qdrant = QdrantClient(path="data/qdrant_db")
vector_store = QdrantVectorStore(client=qdrant, collection_name="maintidoc_text")
# Reconstruit l'index LlamaIndex par-dessus la collection existante sans ré-indexer les vecteurs
text_index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)

# Double encodeur CLIP ViT-B/32 (512 dimensions) + matrice pré-calculée des schémas normalisés L2
clip_model = SentenceTransformer("sentence-transformers/clip-ViT-B-32", device="cpu")
image_vectors = np.load("data/indices/clip_schemas.npz")["embeddings"]
image_meta = json.loads(Path("data/indices/clip_metadata.json").read_text(encoding="utf-8"))


def search_text(question: str, top_k: int = 5) -> list[dict]:
    """Interroge Qdrant (``maintidoc_text``) par similarité sémantique BGE-M3.

    Objectif :
        Vectoriser la question en langage naturel avec BGE-M3 et récupérer les ``top_k`` pages
        ou tableaux les plus proches dans Qdrant.

    Paramètres :
        question (str) : requête technique (en français ou en anglais).
        top_k (int) : nombre maximum de passages retournés (défaut : 5 pour ce diagnostic ;
            le moteur de production ``rag_worker.py`` utilise ``top_k=12`` pour un rappel plus large).

    Retour :
        list[dict] : résultats ordonnés par rang croissant (1..top_k) avec ``doc``, ``page``,
        ``element_id`` et ``text``.
    """
    # Recherche approximative/exacte des plus proches voisins dans Qdrant via LlamaIndex
    hits = text_index.as_retriever(similarity_top_k=top_k).retrieve(question)
    results = []
    for rank, h in enumerate(hits, start=1):
        results.append({
            "rank": rank,
            "doc": h.node.metadata["document_id"],
            "page": int(h.node.metadata["page_number"]),
            "element_id": h.node.metadata["element_id"],
            "text": h.node.text,
        })
    return results


def search_images(visual_query: str, top_k: int = 3) -> list[dict]:
    """Effectue une recherche cross-modale texte -> image dans l'espace latent CLIP.

    Objectif :
        Projeter une description visuelle dans l'espace CLIP 512 dimensions et identifier les
        ``top_k`` schémas techniques les plus similaires.

    Paramètres :
        visual_query (str) : description textuelle de l'élément visuel recherché (CLIP étant
            majoritairement entraîné en anglais, une formulation anglaise donne souvent un signal
            visuel plus fort en diagnostic).
        top_k (int) : nombre de schémas à retourner (défaut : 3).

    Retour :
        list[dict] : liste ordonnée par rang croissant avec ``doc``, ``page``, ``element_id``
        et ``image_path``.

    Justification mathématique :
        Les vecteurs images (``image_vectors``, forme ``(N, 512)``) et le vecteur requête
        (``q_vec``, forme ``(512,)``) étant tous deux normalisés L2 (norme = 1), le produit
        matrice-vecteur ``image_vectors @ q_vec`` calcule directement la similarité cosinus exacte
        de tous les schémas en une seule opération BLAS.
    """
    # Encodage normalisé L2 de la requête visuelle dans l'espace commun 512-dim de CLIP
    q_vec = clip_model.encode([visual_query], normalize_embeddings=True)[0]
    # Similarité cosinus exacte : cos(u_i, q) = u_i · q puisque ||u_i||_2 = ||q||_2 = 1
    scores = image_vectors @ q_vec
    # Tri décroissant des indices (-scores) pour sélectionner les top_k meilleurs schémas
    best = np.argsort(-scores)[:top_k]
    results = []
    for rank, idx in enumerate(best, start=1):
        rec = image_meta[int(idx)]
        results.append({
            "rank": rank,
            "doc": rec["document_id"],
            "page": int(rec["page_number"]),
            "element_id": rec["element_id"],
            "image_path": rec["image_path"],
        })
    return results


def fuse_rrf(text_hits: list[dict], image_hits: list[dict], k: int = 60) -> list[dict]:
    """Fusionne les classements texte et image par page via Reciprocal Rank Fusion (RRF).

    Objectif :
        Combiner les résultats issus de deux moteurs hétérogènes (BGE-M3 texte et CLIP visuel)
        au niveau de la page ``(document_id, page_number)`` sans avoir à calibrer ni normaliser
        leurs scores bruts respectifs.

    Formule mathématique (Cormack, Clarke & Büttcher, 2009) :
        ``score(p) = sum_i ( 1 / (k + rang_i(p)) )``
        avec ``k = 60`` (constante de lissage empirique standard) et ``rang_i(p) >= 1`` le rang
        de la page ``p`` dans le classement ``i``.
        - Une page bien classée à la fois en texte ET en image cumule deux contributions et
          remonte mécaniquement en tête.
        - Le paramètre ``k = 60`` évite qu'un unique rang 1 atypique n'écrase complètement une
          page régulièrement classée dans le top-5 des deux modalités.

    Paramètres :
        text_hits (list[dict]) : résultats classés de ``search_text()``.
        image_hits (list[dict]) : résultats classés de ``search_images()``.
        k (int) : constante d'amortissement RRF (défaut : 60).

    Retour :
        list[dict] : pages triées par ``rrf_score`` décroissant (arrondi à 5 décimales).
    """
    scores = {}
    for hit in text_hits + image_hits:
        key = (hit["doc"], hit["page"])
        # Accumulation de la contribution réciproque 1 / (k + rang) pour chaque apparition
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + hit["rank"])

    ranked = sorted(scores.items(), key=lambda x: -x[1])
    return [{"doc": doc, "page": page, "rrf_score": round(score, 5)} for (doc, page), score in ranked]


# --- 3. Exécution d'un scénario de test multimodal (CPU SIMATIC 1516-3 PN/DP) ---
# 3. Test it!
question_fr = "De quelle couleur est la LED ERROR de la CPU 1516-3 PN/DP ?"
visual_en = "LED status indicator panel on front of SIMATIC CPU module"

text_hits = search_text(question_fr)
image_hits = search_images(visual_en)
fused = fuse_rrf(text_hits, image_hits)

print("\n--- Top Winning Pages (RRF) ---")
for item in fused[:3]:
    print(item)

print("\n--- Matching Diagrams ---")
for img in image_hits[:2]:
    print(f"Page {img['page']} | {img['element_id']} -> {img['image_path']}")

# Fermeture propre du client Qdrant embarqué pour libérer les verrous fichiers
qdrant.close()
