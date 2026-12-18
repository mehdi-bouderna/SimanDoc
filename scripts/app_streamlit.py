"""
===============================================================================
MaintiDoc / SIMANDOC — Interface Web Locale Streamlit (Console de Maintenance)
===============================================================================
Statut du fichier : Interface active (console opérateur locale Streamlit).

Rôle dans l'architecture globale (Étape 5 — Interfaces & Exploitation) :
    Ce module constitue la console web locale interactive destinée aux
    techniciens et superviseurs de maintenance industrielle. Il offre un accès
    unifié au graphe multi-agents LangGraph (`agent_graph.app`), au moteur RAG
    multimodal hybride (texte + schémas/OCR + photos terrain) et au serveur MCP
    (historique d'interventions, tickets ouverts et création de tickets avec
    validation humaine HITL).

Position & flux d'exécution :
    Navigateur opérateur ──► Streamlit (`app_streamlit.py`)
                                ├── Authentification RBAC (`maintidoc.security`)
                                ├── Orchestration LangGraph (`mcp_workflow.start_request` / `resume_ticket`)
                                ├── Rendu sécurisé des sources PDF/PNG (`PyMuPDF` + `PIL`)
                                └── Sélection dynamique des moteurs LLM / BGE-M3 / CLIP / Reranker

Appelants / Clients :
    Lancé directement via `uv run streamlit run scripts/app_streamlit.py` (ou via
    Docker Compose). Utilisé par les opérateurs en local ou en démonstration.

Dépendances principales :
    - `streamlit` : framework UI réactif Python (session state, chat, tableaux).
    - `PIL` (Pillow) : inspection de dimensions et ré-encodage PNG des figures.
    - `pymupdf` (fitz, import paresseux) : rastérisation en pixels PNG des pages
      PDF citées (anti-fuite : aucun fichier PDF brut n'est exposé au navigateur).
    - `agent_graph` & `mcp_workflow` : graphe multi-agents LangGraph et cycle
      Human-in-the-Loop (HITL) avec checkpointer mémoire.
    - `maintidoc.*` : sécurité RBAC, citations vérifiées, backends cloud/locaux.

Fonctionnalités principales :
    1. Porte d'authentification RBAC par code personnel (mot de passe masqué).
    2. Barre latérale de contrôle : périmètre manuels/équipements, consultation
       rapide des tickets MCP, choix du LLM et des encodeurs (Local vs Cloud).
    3. Rendu sécurisé des réponses sans interprétation Markdown arbitraire
       (`st.text` + détection de tableaux `|` rendus en `st.dataframe`).
    4. Prévisualisation à la demande des pages PDF et figures citées en PNG
       après revérification systématique des droits d'accès (ACL).
    5. Validation humaine (HITL) obligatoire des brouillons de tickets MCP avec
       expiration automatique au bout de 5 minutes (`approval_deadline`).
===============================================================================
"""
# Encodage Base64 utilisé pour embarquer les aperçus PNG (pages PDF et figures) dans des balises <img> inline.
import base64
# Échappement HTML strict (anti-XSS) lors de l'injection du périmètre utilisateur dans l'en-tête industriel.
from html import escape
# Tampon binaire en mémoire pour inspecter/convertir les images (photos technicien et figures) sans écriture disque.
from io import BytesIO
# Journalisation standard Python (affichage des événements d'audit et diagnostic dans la console Streamlit).
import logging
# Expressions régulières pour nettoyer les caractères de contrôle/glyphes corrompus issus de l'extraction PDF.
import re
# Horloge monotone immunisée contre les sauts d'horloge système, utilisée pour contrôler l'expiration HITL (5 min).
from time import monotonic

# Pillow : lecture sécurisée des métadonnées d'image et conversion de figures en PNG.
from PIL import Image
# Streamlit : moteur d'interface web réactive (rerun à chaque interaction, état persistant via st.session_state).
import streamlit as st

# Graphe multi-agents compilé (LangGraph) incluant le checkpointer mémoire pour les interruptions HITL.
from agent_graph import app
# Constantes des modèles locaux et connecteurs optionnels cloud (Azure, Groq, Cloudflare BGE/Reranker, Roboflow CLIP).
from maintidoc import (
    FINETUNED_OLLAMA_MODEL, LOCAL_DOCUMENT_MODELS, azure_backend, cloudflare_bge, groq_backend,
    roboflow_clip,
)
# Contrôle d'accès et résolution physique sécurisée des sources citées (PDF original et figure extraite).
from maintidoc.citations import citation_allowed, citation_image, citation_pdf
# Gestion de la mémoire conversationnelle multi-tours et de la fusion des précisions (clarification).
from maintidoc.conversation import (
    merge_clarification, recent_dialogue, recent_session_context, social_intent,
)
# Politique RBAC : catalogues de documents/rôles, limites d'entrée, authentification par jeton et journal d'audit.
from maintidoc.security import (
    DOCUMENTS, QUESTION_LIMIT, ROLES, allowed_documents, audit, authenticate,
)
# Façades d'exécution du graphe LangGraph : démarrage d'une requête et reprise après approbation/refus de ticket.
from mcp_workflow import allowed_equipments, resume_ticket, start_request

logging.basicConfig(level=logging.INFO, format="%(message)s")
st.set_page_config(
    page_title="MaintiDoc | Console de maintenance",
    layout="wide",
    initial_sidebar_state="auto",
)

st.html("""
<style>
[data-testid="stMainBlockContainer"] {
    max-width: 76rem;
    padding-top: 4rem;
    padding-bottom: 1.75rem;
}
.md-nameplate {
    --enamel: #18272e;
    --machined-edge: #33474e;
    --indicator: #7adbc6;
    --ink: #edf4f2;
    --muted: #b3c5c6;
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    align-items: center;
    gap: 1rem 2rem;
    padding: 1rem 1.3rem;
    color: var(--ink);
    background: var(--enamel);
    border: 1px solid var(--machined-edge);
    border-left: 4px solid var(--indicator);
    border-radius: 0.35rem;
}
.md-nameplate h1 {
    margin: 0;
    padding: 0;
    color: inherit;
    font-family: Bahnschrift, 'Segoe UI', system-ui, sans-serif;
    font-size: clamp(1.7rem, 3vw, 2.25rem);
    font-weight: 680;
    letter-spacing: -0.027em;
}
.md-nameplate p {
    margin: 0.25rem 0 0;
    color: var(--muted);
    line-height: 1.4;
}
.md-nameplate .md-scope {
    border-left: 1px solid var(--machined-edge);
    padding-left: 1rem;
    color: var(--ink);
    font-size: 0.9rem;
    font-variant-numeric: tabular-nums;
}
.st-key-maintidoc_transcript [data-testid="stChatMessage"] {
    border-radius: 0.55rem;
    padding: 0.7rem 0.85rem;
}
:is(.st-key-maintidoc_transcript, .st-key-maintidoc_composer) [data-testid="stText"],
:is(.st-key-maintidoc_transcript, .st-key-maintidoc_composer) [data-testid="stText"] :where(div, pre, span) {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}
@media (max-width: 660px) {
    [data-testid="stMainBlockContainer"] { padding-inline: 1rem; }
    .md-nameplate { grid-template-columns: minmax(0, 1fr); gap: 0.7rem; }
    .md-nameplate .md-scope { border-left: 0; padding-left: 0; }
}
</style>
""")


def show_nameplate(scope: str = ""):
    """Affiche le bandeau industriel (« plaque signalétique ») en haut de la console.

    Paramètres
    ----------
    scope : str, optionnel
        Résumé du périmètre RBAC de l'opérateur connecté (ex. « 2 manuels et 1 équipement »).
        Échappé via `html.escape` pour prévenir toute injection HTML/XSS.
    """
    scope_label = f'<p class="md-scope">{escape(scope)}</p>' if scope else ""
    st.html(
        '<header class="md-nameplate"><div><h1>MaintiDoc</h1>'
        '<p>Manuels techniques et suivi des interventions</p></div>'
        f'{scope_label}</header>'
    )

# Libellés lisibles des backends LLM sélectionnables dans la barre latérale (local Ollama vs cloud Groq/Azure).
PROVIDER_LABELS = {
    "ollama": "Qwen local (Ollama)",
    "ollama_finetuned": f"Qwen fine-tuné ({FINETUNED_OLLAMA_MODEL})",
    "groq_qwen": "Groq (Qwen3.8-27B · Texte & Vision)",
    "groq": "Groq (GPT-OSS 20B)",
    "azure": "Azure (GPT-4.1-mini · Texte & Vision)",
}

# Choix du moteur d'embeddings visuels CLIP (local ViT-B-32 vs API Roboflow dans le même espace vectoriel 512 dim).
CLIP_PROVIDER_LABELS = {
    "local": "CLIP local (clip-ViT-B-32)",
    "roboflow": "CLIP Cloud (Roboflow ViT-B-32)",
}

# Choix du moteur d'embeddings texte BGE-M3 (local vs Cloudflare Workers AI, même espace 1024 dim que Qdrant).
BGE_PROVIDER_LABELS = {
    "local": "BGE-M3 local (BAAI/bge-m3)",
    "cloudflare": "BGE-M3 Cloud (Cloudflare Workers AI)",
}

# Choix du Cross-Encoder de reclassement (local mMiniLMv2 vs Cloudflare BGE-Reranker sans surcharger la RAM locale).
RERANKER_PROVIDER_LABELS = {
    "local": "Reranker local (mMiniLMv2)",
    "cloudflare": "Reranker Cloud (Cloudflare BGE-Reranker)",
}

# Correspondance entre les statuts internes renvoyés par le graphe multi-agents et les badges visuels (libellé, couleur).
STATUS_LABELS = {
    "answered": ("Réponse sourcée", "green"),
    "document_excerpt": ("Extraits documentaires", "orange"),
    "needs_clarification": ("Clarification requise", "orange"),
    "insufficient_evidence": ("Preuves insuffisantes", "orange"),
    "conversation": ("Conversation", "blue"),
    "conversation_unavailable": ("Réponse indisponible", "orange"),
    "clock": ("Horloge locale", "blue"),
    "catalog": ("Manuels accessibles", "blue"),
    "empty": ("Aucun résultat", "gray"),
    "created": ("Ticket créé", "green"),
    "already_created": ("Ticket déjà créé", "blue"),
    "ticket_rejected": ("Brouillon refusé", "gray"),
    "denied": ("Accès refusé", "red"),
    "invalid_input": ("Entrée invalide", "red"),
    "mcp_error": ("Erreur MCP", "red"),
    "timeout": ("Délai dépassé", "red"),
    "error": ("Erreur", "red"),
}

# ---------------------------------------------------------------------------
# Porte d'authentification RBAC : bloque l'accès à l'interface tant qu'aucun
# jeton personnel valide n'est stocké dans la session Streamlit.
# ---------------------------------------------------------------------------
if "token" not in st.session_state:
    with st.container(horizontal=True, horizontal_alignment="center"):
        with st.container(width=520):
            show_nameplate()
            with st.form("connexion"):
                st.subheader("Accéder à la console")
                code = st.text_input(
                    "Code personnel MaintiDoc",
                    type="password",
                    placeholder="Saisissez votre code d’accès",
                )
                if st.form_submit_button("Se connecter", type="primary", width="stretch"):
                    try:
                        # Vérification cryptographique (SHA-256 à temps constant) dans le registre utilisateurs.
                        actor = authenticate(code)
                    except PermissionError:
                        st.error("Code personnel invalide.")
                    else:
                        audit("login", actor)
                        st.session_state.token = code
                        st.session_state.role = actor.role
                        st.rerun()
    # Arrêt immédiat du rendu : aucun widget métier ni donnée ne s'exécute sans authentification.
    st.stop()

# Revérification systématique du jeton à chaque rerun Streamlit (détecte une révocation ou un changement de rôle).
token = st.session_state.token
try:
    actor = authenticate(token)
except PermissionError:
    st.session_state.clear()
    st.rerun()

# Si le rôle de l'utilisateur a changé côté serveur, on invalide la session pour éviter toute fuite d'état caché.
if actor.role != st.session_state.get("role"):
    st.session_state.clear()
    st.rerun()

# Initialisation idempotente des clés d'état de session (historique UI, clarification, ticket HITL, prompt en file).
for key, default in (("messages", []), ("clarification", None), ("pending_ticket", None), ("queued_prompt", None)):
    if key not in st.session_state:
        st.session_state[key] = default


def reset_request():
    """Réinitialise la demande en cours et purge tout brouillon HITL non validé.

    Si un ticket était en attente d'approbation humaine, l'annulation est journalisée
    dans l'audit et le thread LangGraph associé est supprimé du checkpointer afin de
    libérer la mémoire et d'empêcher toute reprise ultérieure.
    """
    pending = st.session_state.pending_ticket
    if pending:
        audit("ticket_approval", actor, "cancelled")
        app.checkpointer.delete_thread(pending["config"]["configurable"]["thread_id"])
    st.session_state.clarification = None
    st.session_state.pending_ticket = None
    st.session_state.queued_prompt = None


def inline_image(png: bytes, label: str):
    """Affiche une image PNG encodée en Data URI Base64 dans un cadre stylisé.

    Choix technique : l'encodage inline évite de stocker des fichiers temporaires
    accessibles sur le disque ou par URL statique non protégée.

    Paramètres
    ----------
    png : bytes
        Octets bruts de l'image au format PNG.
    label : str
        Texte alternatif (attribut HTML `alt`) décrivant l'aperçu.
    """
    encoded = base64.b64encode(png).decode("ascii")
    st.html(
        f'<div style="border:1px solid rgba(148,163,184,0.28);border-radius:10px;padding:8px;background:rgba(15,23,42,0.35)">'
        f'<img src="data:image/png;base64,{encoded}" alt="{label}" style="max-width:100%;border-radius:6px">'
        f'</div>'
    )


def show_user_photo(photo_bytes: bytes):
    """Affiche la photo soumise par le technicien avec ses métadonnées normalisées.

    Paramètres
    ----------
    photo_bytes : bytes
        Image déjà validée et ré-encodée en JPEG sûr par `validated_photo` dans le pipeline.
    """
    with Image.open(BytesIO(photo_bytes)) as img:
        width, height = img.size
        fmt = img.format or "IMAGE"
    col_img, _ = st.columns([1.15, 2])
    with col_img:
        with st.container(border=True):
            st.image(photo_bytes, caption=f"Photo technicien · {fmt} ({width}×{height} px)", width="stretch")


def _clean_pdf_text(text: str) -> str:
    """Supprime les caractères de remplacement Unicode et codes de contrôle PDF résiduels.

    Paramètres
    ----------
    text : str
        Ligne brute issue d'un manuel PDF ou d'une réponse synthétisée.

    Retourne
    --------
    str
        Chaîne nettoyée prête pour un affichage littéral sûr.
    """
    return re.sub(r"[\ufffd\u25a1\u25af\x00-\x08\x0b\x0c\x0e-\x1f]", "", text).strip()


def _parse_pipe_table(lines: list[str]) -> list[dict[str, str]] | None:
    """Convertit un bloc de lignes séparées par `|` en liste de dictionnaires pour `st.dataframe`.

    Cette fonction gère les en-têtes dupliqués (suffixés `(2)`, `(3)`), complète les lignes
    de longueur irrégulière et retourne `None` si le bloc ne forme pas un tableau valide
    d'au moins 2 lignes et 2 colonnes.

    Paramètres
    ----------
    lines : list[str]
        Lignes consécutives contenant au moins deux séparateurs `|`.

    Retourne
    --------
    list[dict[str, str]] | None
        Lignes tabulaires structurées ou `None` en cas d'échec de parsing.
    """
    rows = []
    for raw in lines:
        cells = [_clean_pdf_text(cell) for cell in raw.split("|")]
        if any(cells):
            rows.append(cells)
    if len(rows) < 2:
        return None
    width = max(len(r) for r in rows)
    if width < 2:
        return None
    padded = [r + [""] * (width - len(r)) for r in rows]
    headers = [cell or f"Colonne {idx + 1}" for idx, cell in enumerate(padded[0])]
    # Déduplication des noms de colonnes exigée par Streamlit/Arrow pour l'affichage DataFrame.
    seen = {}
    unique_headers = []
    for h in headers:
        count = seen.get(h, 0) + 1
        seen[h] = count
        unique_headers.append(h if count == 1 else f"{h} ({count})")
    data_rows = []
    for row in padded[1:]:
        if all(not cell for cell in row):
            continue
        data_rows.append(dict(zip(unique_headers, row)))
    return data_rows or None


def render_structured_answer(answer_text: str):
    """Affiche une réponse en texte littéral sûr et transforme les tableaux `|` en DataFrames interactifs.

    Sécurité (défense en profondeur) : on utilise `st.text` plutôt que `st.markdown`
    afin qu'aucun texte non fiable (issu d'un PDF, d'un OCR ou d'un LLM) ne puisse injecter
    de HTML, de liens trompeurs ou d'images distantes dans l'interface opérateur.

    Paramètres
    ----------
    answer_text : str
        Réponse textuelle produite par le graphe MaintiDoc.
    """
    lines = answer_text.splitlines()
    text_buf: list[str] = []
    table_buf: list[str] = []

    def flush_text():
        nonlocal text_buf
        cleaned = "\n".join(_clean_pdf_text(line) for line in text_buf).strip()
        if cleaned:
            st.text(cleaned)
        text_buf = []

    def flush_table():
        nonlocal table_buf
        if not table_buf:
            return
        parsed = _parse_pipe_table(table_buf)
        if parsed:
            st.dataframe(parsed, width="stretch", hide_index=True)
        else:
            text_buf.extend(table_buf)
            flush_text()
        table_buf = []

    for line in lines:
        if "|" in line and line.count("|") >= 2:
            flush_text()
            table_buf.append(line)
        else:
            flush_table()
            text_buf.append(line)
    flush_table()
    flush_text()


def show_page(citation: dict):
    """Rastérise à la volée la page PDF et/ou la figure d'une citation en pixels PNG.

    Sécurité anti-fuite (RBAC + intégrité) :
    - `citation_pdf` et `citation_image` revérifient les droits de `actor`,
      l'existence réelle de `element_id` dans les manifestes indexés et l'empreinte
      SHA-256 du fichier source avant toute lecture.
    - Seuls les pixels PNG de la page demandée sont envoyés au navigateur (jamais
      le PDF entier ni de chemin disque).

    Paramètres
    ----------
    citation : dict
        Référence vérifiée contenant `document_id`, `page` (1-indexée) et `element_id`.
    """
    # Import paresseux de PyMuPDF (fitz) pour ne pas ralentir le démarrage initial de Streamlit.
    import pymupdf

    pdf = citation_pdf(actor, citation)
    image = citation_image(actor, citation)
    with st.container(border=True):
        if not (pdf or image):
            st.warning("Source indisponible ou modifiée depuis l’extraction.")
            return
        st.caption(f"Aperçu · {citation['document_id']} — Page {citation['page']} ({citation['element_id']})")
        page_panel, image_panel = st.columns(2) if pdf and image else (st, st)
        if pdf:
            with page_panel.container():
                st.caption("Page du manuel")
                with pymupdf.open(pdf) as document:
                    # Conversion 1-indexé (métadonnée citation) -> 0-indexé (PyMuPDF).
                    page = document[citation["page"] - 1]
                    pixels = page.get_pixmap(matrix=pymupdf.Matrix(0.9, 0.9))
                    inline_image(pixels.tobytes("png"), "Page du manuel")
        if image:
            with image_panel.container():
                st.caption("Figure citée")
                with Image.open(image) as figure:
                    buffer = BytesIO()
                    figure.save(buffer, format="PNG")
                inline_image(buffer.getvalue(), "Figure citée")


def show_generation(generation: dict):
    """Affiche la provenance du modèle de synthèse et la raison d'un éventuel repli (fallback).

    Permet à l'opérateur (et au jury en soutenance) de vérifier en toute transparence
    pourquoi un fournisseur cloud n'a pas été appelé (ex. données OCR/images conservées
    en local, manuel non approuvé pour le cloud, ou budget temps dépassé).

    Paramètres
    ----------
    generation : dict
        Métadonnées de génération (`provider`, `model`, `requested`, `fallback_reason`).
    """
    provider = generation.get("provider")
    names = {"azure": "Azure OpenAI", "groq": "Groq", "groq_qwen": "Groq", "ollama": "Qwen local (Ollama)"}
    if provider == "table_lookup":
        st.caption("Lecture directe dans le tableau du manuel, sans modèle.")
    elif provider == "none":
        st.caption("Aucune synthèse générée par un modèle.")
    elif provider in names:
        st.text(f"Modèle consulté : {names[provider]} ({generation['model']})")
    reasons = {
        "images_local": "les photos et figures restent sur cet ordinateur",
        "ocr_local": "les extraits OCR restent sur cet ordinateur",
        "not_configured": "vérifiez la clé, le point d’accès et les manuels autorisés",
        "manual_not_approved": "un extrait vient d’un manuel non autorisé pour ce fournisseur",
        "time_budget": "le temps restant après la recherche ne permettait pas l’appel",
        "cloud_failed": "le fournisseur n’a pas renvoyé de réponse utilisable",
    }
    reason = reasons.get(generation.get("fallback_reason"))
    if reason:
        requested = names.get(generation.get("requested"), "Fournisseur externe")
        st.caption(f"{requested} n’a pas produit la synthèse : {reason}.")


def show_response(response: dict, message_id: int):
    """Rend intégralement une réponse structurée du graphe multi-agents dans le fil de discussion.

    Étapes d'affichage :
    1. En-tête : badge de statut, latence totale et chaîne d'agents parcourus (`agent_trace`).
    2. Provenance LLM (`show_generation`) et corps de réponse sûr (`render_structured_answer`).
    3. Sections optionnelles : complément registre MCP, incertitudes, tableaux historique/tickets.
    4. Sources citées filtrées par RBAC (`citation_allowed`) avec boutons d'aperçu PNG.
    5. Panneaux dépliables d'observabilité : ventilation des temps par composant et trace agents.

    Paramètres
    ----------
    response : dict
        Dictionnaire `result` renvoyé par `agent_graph.app`.
    message_id : int
        Index du message dans `st.session_state.messages` (garantit l'unicité des clés Streamlit).
    """
    status = response.get("status", "answered")
    label, color = STATUS_LABELS.get(status, (status, "gray"))
    trace = response.get("agent_trace", [])

    if status == "conversation_unavailable":
        label = {
            "timeout": "Délai dépassé",
            "offline": "Ollama inaccessible",
            "model_missing": "Modèle non installé",
            "invalid_response": "Réponse non reconnue",
            "server_error": "Erreur du fournisseur",
            "not_configured": "Fournisseur non configuré",
        }.get(response.get("reason"), label)
    timings = response.get("timings") if isinstance(response.get("timings"), dict) else None
    total_s = timings.get("total_s") if timings else None
    with st.container(horizontal=True, gap="small", vertical_alignment="center"):
        st.badge(label, color=color)
        if total_s is not None:
            st.badge(f"⏱ {total_s:.2f} s", color="gray")
        if trace:
            flow = " → ".join(step["agent"] for step in trace)
            st.caption(flow)

    if generation := response.get("generation"):
        show_generation(generation)
    render_structured_answer(response["answer"])
    if register := response.get("register"):
        label, color = STATUS_LABELS.get(register["status"], (register["status"], "gray"))
        if register["status"] == "answered":
            label = "Registre consulté"
        st.badge(f"MCP · {label}", color=color)
        st.text(register["answer"])

    uncertainties = response.get("uncertainties", [])
    if uncertainties:
        with st.container(border=True):
            st.caption("Points d’attention & incertitudes")
            for uncertainty in uncertainties:
                st.text(f"• {uncertainty}")

    if "history" in response:
        rows = response["history"]
        if rows:
            st.caption(f"Historique des interventions ({len(rows)})")
            st.dataframe(
                rows,
                width="stretch",
                hide_index=True,
                column_config={
                    "ticket_id": st.column_config.TextColumn("ID Intervention", width="small"),
                    "equipment_id": st.column_config.TextColumn("Équipement", width="medium"),
                    "date": st.column_config.TextColumn("Date", width="small"),
                    "note": st.column_config.TextColumn("Compte-rendu", width="large"),
                },
            )
        else:
            st.info("Aucune intervention enregistrée.")

    if "tickets" in response:
        rows = response["tickets"]
        if rows:
            st.caption(f"Tickets ouverts ({len(rows)})")
            st.dataframe(
                rows,
                width="stretch",
                hide_index=True,
                column_config={
                    "ticket_id": st.column_config.TextColumn("ID Ticket", width="medium"),
                    "equipment_id": st.column_config.TextColumn("Équipement", width="medium"),
                    "title": st.column_config.TextColumn("Titre", width="medium"),
                    "description": st.column_config.TextColumn("Description", width="large"),
                    "status": st.column_config.TextColumn("Statut", width="small"),
                },
            )
        else:
            st.info("Aucun ticket ouvert.")

    # Filtrage RBAC défensif avant affichage : aucune citation hors périmètre ne peut être listée ni ouverte.
    citations = [c for c in response.get("citations", []) if citation_allowed(actor, c)]
    if citations:
        with st.expander(f"Sources citées ({len(citations)})", expanded=True):
            support = response.get("support")
            if support and {key: support[key] for key in ("document_id", "page", "element_id")} in citations:
                st.caption(f"Extrait cité : {support['document_id']}, page {support['page']}")
                st.text(support["quote"])
            st.dataframe(
                citations,
                width="stretch",
                hide_index=True,
                column_config={
                    "document_id": st.column_config.TextColumn("Manuel", width="medium"),
                    "page": st.column_config.NumberColumn("Page", width="small"),
                    "element_id": st.column_config.TextColumn("Élément", width="medium"),
                },
            )
            btn_cols = st.columns(min(len(citations), 3))
            for index, citation in enumerate(citations):
                with btn_cols[index % 3]:
                    if st.button(
                        f"Ouvrir p.{citation['page']} · {citation['document_id']}",
                        key=f"source-{message_id}-{index}",
                        width="stretch",
                    ):
                        try:
                            show_page(citation)
                        except (OSError, ValueError, IndexError):
                            st.warning("Source indisponible.")

    if timings and timings.get("components"):
        components = timings["components"]
        denom = total_s if total_s and total_s > 0 else sum(item["duration_s"] for item in components) or 1.0
        rows = [
            {
                "component": item["component"],
                "duration_s": float(item["duration_s"]),
                "share_pct": min(100.0, round((float(item["duration_s"]) / denom) * 100.0, 1)),
            }
            for item in components
        ]
        header = (f"Temps d’exécution par composant ({total_s:.2f} s total)"
                  if total_s is not None else "Temps d’exécution par composant")
        with st.expander(header, expanded=True):
            st.dataframe(
                rows,
                width="stretch",
                hide_index=True,
                column_config={
                    "component": st.column_config.TextColumn("Composant", width="large"),
                    "duration_s": st.column_config.NumberColumn("Durée (s)", format="%.3f s", width="small"),
                    "share_pct": st.column_config.ProgressColumn("Part (%)", min_value=0, max_value=100, format="%.1f%%", width="medium"),
                },
            )

    if trace:
        with st.expander(f"Orchestration multi-agents ({len(trace)} étapes)", expanded=False):
            st.dataframe(
                trace,
                width="stretch",
                hide_index=True,
                column_config={
                    "agent": st.column_config.TextColumn("Agent", width="medium"),
                    "role": st.column_config.TextColumn("Rôle", width="medium"),
                    "decision": st.column_config.TextColumn("Action / Statut", width="large"),
                    "duration_s": st.column_config.NumberColumn("Durée (s)", format="%.3f s", width="small"),
                },
            )


authorized_docs = allowed_documents(actor)
equipments = allowed_equipments(actor)

with st.sidebar:
    st.subheader("Session opérateur")
    st.text(actor.name)
    roles = {
        "automation": "Maintenance des automates",
        "electromechanical": "Maintenance électromécanique",
        "viewer": "Lecture seule",
        "supervisor": "Supervision",
    }
    st.caption(roles.get(actor.role, actor.role))
    if st.button("Nouvelle demande", key="new-request", width="stretch"):
        reset_request()
        st.session_state.messages.clear()
        st.rerun()
    if st.button("Se déconnecter", key="logout", width="stretch"):
        reset_request()
        st.session_state.clear()
        st.rerun()

    st.divider()
    with st.expander("Manuels et équipements"):
        st.dataframe(
            [{"Manuel": doc, "Famille": DOCUMENTS[doc]} for doc in authorized_docs],
            width="stretch", hide_index=True,
        )
        if equipments:
            st.caption("Équipements du périmètre")
            st.text("\n".join(equipments))

    with st.expander("Tickets ouverts"):
        if not ROLES[actor.role][1]:
            st.caption("Votre compte n’a pas accès au registre de maintenance.")
        elif equipments:
            selected = st.selectbox("Équipement", equipments)
            if st.button("Consulter les tickets", width="stretch"):
                try:
                    output, _ = start_request(app, f"Tickets ouverts pour {selected}", token=token)
                    st.session_state.sidebar_tickets = (selected, output["result"])
                except (PermissionError, ValueError) as error:
                    st.warning(str(error))
            cached = st.session_state.get("sidebar_tickets")
            if cached and cached[0] == selected:
                reply = cached[1]
                if rows := reply.get("tickets"):
                    st.dataframe(rows, width="stretch", hide_index=True)
                elif reply["status"] == "empty":
                    st.caption("Aucun ticket ouvert.")
                else:
                    st.text(reply["answer"])

    with st.expander("Modèle de conversation et de synthèse"):
        provider = st.radio("Fournisseur", tuple(PROVIDER_LABELS), format_func=PROVIDER_LABELS.get)
        if provider in {"groq", "groq_qwen", "azure"}:
            st.caption("Le fournisseur sélectionné reçoit le message et les échanges récents effectués avec lui. "
                       "Pour les questions documentaires, seuls les extraits autorisés peuvent être transmis.")
        if provider in {"groq", "groq_qwen"}:
            cloud = groq_backend.settings()
            if not cloud["GROQ_API_KEY"] or not cloud["MAINTIDOC_GROQ_DOCUMENTS"]:
                st.warning("Configurez la clé et les manuels autorisés dans .env pour utiliser Groq.")
        elif provider == "azure":
            cloud = azure_backend.settings()
            if not all(cloud[key] for key in (
                "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "MAINTIDOC_AZURE_DOCUMENTS",
            )):
                st.warning("Configurez la clé, le point d’accès et les manuels autorisés dans .env pour utiliser Azure.")
        else:
            st.caption(f"Modèle local : {LOCAL_DOCUMENT_MODELS[provider]}.")
            if provider == "ollama_finetuned":
                st.caption("Ce modèle doit déjà figurer dans ollama list sur cet ordinateur.")

    with st.expander("Encodeur texte (BGE-M3)"):
        bge_provider = st.radio(
            "Moteur BGE-M3",
            tuple(BGE_PROVIDER_LABELS),
            format_func=BGE_PROVIDER_LABELS.get,
        )
        if bge_provider == "cloudflare":
            if not cloudflare_bge.is_configured():
                st.warning("Configurez CLOUDFLARE_ACCOUNT_ID et CLOUDFLARE_API_TOKEN dans .env pour utiliser BGE-M3 Cloud.")
            else:
                st.caption("Cloudflare Workers AI (@cf/baai/bge-m3, 1024 dim) : même espace vectoriel que l’index Qdrant, sans charger BGE-M3 localement. Repli automatique en local si indisponible.")
        else:
            st.caption("BGE-M3 local : tout reste sur cet ordinateur.")

    with st.expander("Encodeur visuel (CLIP)"):
        clip_provider = st.radio(
            "Moteur CLIP",
            tuple(CLIP_PROVIDER_LABELS),
            format_func=CLIP_PROVIDER_LABELS.get,
        )
        if clip_provider == "roboflow":
            if not roboflow_clip.is_configured():
                st.warning("Configurez ROBOFLOW_API_KEY dans .env pour utiliser CLIP Cloud.")
            else:
                st.caption("Roboflow Cloud (ViT-B-32, 512 dim) : même espace vectoriel que l’index Qdrant, sans charger CLIP localement. Repli automatique en local si indisponible.")
        else:
            st.caption("CLIP local : tout reste sur cet ordinateur.")

    with st.expander("Reranker (Reclassement)"):
        reranker_provider = st.radio(
            "Moteur Reranker",
            tuple(RERANKER_PROVIDER_LABELS),
            format_func=RERANKER_PROVIDER_LABELS.get,
        )
        if reranker_provider == "cloudflare":
            if not cloudflare_bge.is_configured():
                st.warning("Configurez CLOUDFLARE_ACCOUNT_ID et CLOUDFLARE_API_TOKEN dans .env pour utiliser le Reranker Cloud.")
            else:
                st.caption("Cloudflare Workers AI (@cf/baai/bge-reranker-base) : reclassement rapide sans charger CrossEncoder en RAM. Repli automatique en local si indisponible.")
        else:
            st.caption("Reranker local : tout reste sur cet ordinateur.")

def queue_prompt(question: str):
    """Place une question d'exemple en file d'attente pour exécution au prochain rerun Streamlit."""
    st.session_state.queued_prompt = question


def show_starters():
    """Affiche des boutons de démarrage rapide adaptés aux droits RBAC de l'opérateur."""
    st.subheader("Ouvrir une demande")
    st.caption("Posez une question, joignez une photo ou essayez un exemple de votre périmètre.")
    examples = [("Lister mes manuels", "Quels sont les manuels indexés ?")]
    if "SIMATIC_S7_Diagnostic" in authorized_docs:
        examples.append(("Identifier le voyant ERROR",
                         "De quelle couleur est la LED ERROR de la CPU 1516-3 PN/DP dans le manuel SIMATIC ?"))
    if ROLES[actor.role][1] and equipments:
        examples.append(("Consulter un historique", f"Quel est l’historique de {equipments[0]} ?"))
    with st.container(horizontal=True, gap="small"):
        for label, question in examples:
            st.button(label, on_click=queue_prompt, args=(question,))


def show_ticket_approval(pending):
    """Affiche la carte de validation humaine (HITL) pour un brouillon de ticket MCP.

    Principe de sécurité : le graphe LangGraph est suspendu sur `interrupt(...)`
    avant toute écriture en base. Tant que l'opérateur ne clique pas sur « Approuver
    et créer », aucun jeton d'approbation HMAC n'est émis et aucun appel `create_ticket`
    n'est exécuté. Après décision (approbation ou refus), le thread est purgé du checkpointer.

    Paramètres
    ----------
    pending : dict
        Contient `config` (thread_id + échéance) et `draft` (equipment_id, title, description).
    """
    draft = pending["draft"]
    with st.container(border=True):
        st.subheader("Vérifier le brouillon")
        st.caption("Aucun ticket n’a encore été créé. Relisez son contenu avant de décider.")
        st.text(f"Équipement : {draft['equipment_id']}\nTitre : {draft['title']}\nDescription : {draft['description']}")
        approve, refuse = st.columns(2)
        approved = approve.button("Approuver et créer", type="primary", width="stretch")
        refused = refuse.button("Refuser", width="stretch")
        if not (approved or refused):
            return
        try:
            with st.spinner("Enregistrement de la décision…"):
                # Reprise du graphe LangGraph avec signature HMAC du brouillon exact si `approved=True`.
                response = resume_ticket(app, pending["config"], draft, approved, token=token)
        except (PermissionError, ValueError) as error:
            st.error(str(error))
            return
        st.session_state.messages.append(("assistant", response))
        if response.get("status") in {"created", "already_created"}:
            st.session_state.pop("sidebar_tickets", None)
        # Nettoyage systématique du checkpoint LangGraph pour empêcher la réutilisation du thread.
        app.checkpointer.delete_thread(pending["config"]["configurable"]["thread_id"])
        st.session_state.pending_ticket = None
        st.rerun()


manual_label = "manuel" if len(authorized_docs) == 1 else "manuels"
equipment_label = "équipement" if len(equipments) == 1 else "équipements"
show_nameplate(f"{len(authorized_docs)} {manual_label} et {len(equipments)} {equipment_label}")

# Vérification de l'expiration HITL (5 minutes) avant l'affichage du fil et du compositeur.
pending = st.session_state.pending_ticket
expired = bool(pending and pending["config"]["configurable"]["approval_deadline"] <= monotonic())
if expired:
    reset_request()
    pending = None

with st.container(height=320 if pending else 440, border=True, autoscroll=True, key="maintidoc_transcript"):
    if not st.session_state.messages and not pending:
        show_starters()
    for index, item in enumerate(st.session_state.messages):
        role, payload = item[:2]
        with st.chat_message(role):
            if role == "user":
                st.text(payload)
                if len(item) > 2 and item[2]:
                    show_user_photo(item[2])
            else:
                show_response(payload, index)
    activity = st.empty()

# Nesting the input keeps it inline instead of floating over the transcript.
prompt = None
with st.container(key="maintidoc_composer"):
    if expired:
        st.warning("Brouillon expiré. Soumettez une nouvelle demande.")
    if pending:
        show_ticket_approval(pending)
    else:
        if st.session_state.clarification:
            st.info("Une précision est attendue. La question et sa photo restent attachées à votre demande.")
        prompt = st.chat_input(
            "Posez une question ou joignez une photo",
            key="maintidoc_prompt", accept_file=True,
            file_type=["png", "jpg", "jpeg"], max_chars=QUESTION_LIMIT, max_upload_size=5,
        )
        feedback = st.empty()

queued = st.session_state.pop("queued_prompt", None) if pending is None else None
if prompt or queued:
    message = prompt.text.strip() if prompt else queued
    if not message:
        feedback.warning("Ajoutez une question à la photo.")
        st.stop()
    uploaded_photo = prompt.files[0].getvalue() if prompt and prompt.files else None
    # Fusionne l'éventuelle clarification en attente (question initiale + photo conservée) avec la précision saisie.
    question, photo = merge_clarification(st.session_state.clarification, message, uploaded_photo)
    try:
        with activity.container():
            with st.chat_message("user"):
                st.text(message)
            with st.spinner("MaintiDoc prépare la réponse…"):
                # Exécution du graphe multi-agents LangGraph avec contexte RBAC, préférences de moteurs et mémoire récente.
                output, config = start_request(
                    app, question, photo, token=token, provider=provider,
                    clip_provider=clip_provider, bge_provider=bge_provider,
                    reranker_provider=reranker_provider,
                    chat_history=recent_dialogue(st.session_state.messages, provider),
                    session_context=recent_session_context(
                        st.session_state.messages, clarification=st.session_state.clarification,
                    ),
                )
    except (PermissionError, ValueError) as error:
        activity.empty()
        feedback.warning(str(error))
        st.stop()
    activity.empty()

    # Ne stocke et n'affiche que la photo normalisée (ré-encodée et dépouillée de ses EXIF) validée par le workflow.
    display_photo = output.get("user_photo") if uploaded_photo is not None else None
    st.session_state.messages.append(("user", message, display_photo))
    # Détection d'une interruption LangGraph (Human-in-the-Loop pour la création d'un ticket de maintenance).
    interruptions = output.get("__interrupt__", ())
    if interruptions:
        st.session_state.clarification = None
        st.session_state.pending_ticket = {"config": config, "draft": interruptions[0].value["draft"]}
    else:
        response = output["result"]
        st.session_state.messages.append(("assistant", response))
        # Si le système demande une précision, on mémorise question + photo normalisée pour le tour suivant.
        if response["status"] == "needs_clarification" and not response.get("restart"):
            st.session_state.clarification = {
                "question": question,
                "photo": output.get("user_photo"),
                "prompt": response.get("answer", ""),
            }
        elif not social_intent(message):
            st.session_state.clarification = None
    st.rerun()
