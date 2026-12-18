"""Pré-téléchargement offline des modèles IA locaux avant l'inférence hors-ligne.

Statut du fichier : Ingestion / Préparation offline (exécuté une seule fois lors de l'installation
de la machine ou après un changement de modèle ; jamais invoqué au runtime).

Position dans l'architecture globale MaintiDoc :
    Étape 0 (Setup offline) — Séparation stricte entre phase d'installation connectée et phase
    d'inférence hors-ligne.
    Par sécurité et pour garantir un temps de réponse prévisible, ``scripts/rag_worker.py`` impose
    ``HF_HUB_OFFLINE=1`` et ``TRANSFORMERS_OFFLINE=1`` au démarrage. Ce script télécharge donc à
    l'avance dans le cache local Hugging Face les poids des trois modèles neuronaux locaux utilisés
    par le pipeline RAG multimodal :
      1. **BGE-M3** (``TEXT_EMBEDDING_MODEL``) : bi-encodeur texte multilingue 1024 dimensions.
      2. **CLIP ViT-B/32** (``IMAGE_EMBEDDING_MODEL``) : double encodeur texte/image 512 dimensions.
      3. **Cross-Encoder mMARCO** (``RERANKER_MODEL``) : modèle de reclassement fin par paires
         ``(question, passage)`` borné à ``RERANKER_MAX_LENGTH`` tokens.

Appelants :
    Exécution manuelle en ligne de commande lors du déploiement initial (``uv run python
    scripts/prepare_models.py``).

Dépendances principales :
    - ``llama_index.embeddings.huggingface.HuggingFaceEmbedding`` : télécharge et met en cache BGE-M3.
    - ``sentence_transformers`` (``SentenceTransformer``, ``CrossEncoder``) : télécharge et met en
      cache CLIP ViT-B/32 et le Cross-Encoder de reclassement.
    - ``maintidoc`` : constantes centralisées des identifiants de modèles Hugging Face.
"""
# Wrapper LlamaIndex autour des modèles d'embeddings Hugging Face (ici BAAI/bge-m3)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
# Sentence-Transformers :
# - CrossEncoder       : encode conjointement (requête, passage) pour le reclassement précis
# - SentenceTransformer : encode séparément images/textes (ici CLIP ViT-B/32)
from sentence_transformers import CrossEncoder, SentenceTransformer

# Identifiants centralisés des modèles locaux afin que setup, indexation et inférence
# utilisent exactement les mêmes révisions de modèles.
from maintidoc import IMAGE_EMBEDDING_MODEL, RERANKER_MAX_LENGTH, RERANKER_MODEL, TEXT_EMBEDDING_MODEL


def main():
    """Instancie sur CPU les trois modèles locaux afin de peupler le cache Hugging Face.

    Objectif :
        Forcer le téléchargement complet (poids, tokenizers, configurations) de BGE-M3, CLIP et
        du Cross-Encoder pendant la phase connectée de setup, afin que ``rag_worker.py`` puisse
        ensuite tourner sans aucun accès réseau sortant vers Hugging Face.

    Justification technique :
        L'exécution forcée sur ``device="cpu"`` assure la compatibilité sur tout poste dépourvu
        de GPU dédié et correspond au mode d'exécution déterministe de ``rag_worker.py``.
    """
    # 1. Bi-encodeur texte multilingue (1024 dim) pour la collection Qdrant `maintidoc_text`
    HuggingFaceEmbedding(model_name=TEXT_EMBEDDING_MODEL, device="cpu")
    # 2. Double encodeur vision-langage CLIP ViT-B/32 (512 dim) pour `maintidoc_visual`
    SentenceTransformer(IMAGE_EMBEDDING_MODEL, device="cpu")
    # 3. Cross-Encoder multilingue (mmarco-mMiniLMv2-L12-H384-v1) pour le reranking top-10 -> top-4
    CrossEncoder(RERANKER_MODEL, device="cpu", max_length=RERANKER_MAX_LENGTH)


if __name__ == "__main__":
    main()
