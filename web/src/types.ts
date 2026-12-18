/**
 * @file types.ts
 * @description Contrats de données TypeScript partagés entre le frontend React et le backend FastAPI.
 *
 * Position dans l'architecture :
 * - Définit le typage strict de tous les objets échangés avec `scripts/web_api.py` (REST + SSE)
 *   et `scripts/live_call.py` (WebSocket temps réel Gemini 4 Live).
 * - Garantit la cohérence statique à la compilation (`tsc --noEmit`) entre les réponses JSON
 *   du pipeline multi-agents RAG/MCP et l'affichage dans les composants UI.
 *
 * Composants appelants :
 * - `App.tsx`, `api.ts`, `AssistantThread.tsx`, `Sidebar.tsx`, `EvidenceModal.tsx`,
 *   `TicketsModal.tsx`, `VideoCallModal.tsx`, et les composants `ai-elements/*`.
 *
 * Dépendances : aucune (module de types pur, entièrement effacé après transpilation).
 *
 * Moment d'intervention : utilisé uniquement à la compilation TypeScript pour sécuriser
 * l'ensemble des flux de données de l'interface SIMANDOC (Étape 7).
 */

/**
 * Profil authentifié de l'utilisateur connecté et son périmètre RBAC (Role-Based Access Control).
 * Renvoyé par `POST /api/login` et `GET /api/me` dans `scripts/web_api.py`.
 */
export interface Actor {
  /** Nom complet ou identifiant lisible de l'opérateur / ingénieur. */
  name: string;
  /** Rôle métier déterminant les permissions documentaires et MCP (ex. Technicien, Responsable). */
  role: string;
  /** Liste blanche des identifiants de manuels PDF accessibles à cet acteur. */
  documents: string[];
  /** Liste blanche des identifiants d'équipements interrogeables dans le registre MCP. */
  equipments: string[];
  /** Autorisation de déclencher la création de tickets de maintenance (soumise à validation HITL). */
  can_create_tickets: boolean;
}

/**
 * Descripteur d'un fournisseur LLM sélectionnable dans le sélecteur de modèles (`ModelSelector`).
 */
export interface ProviderOption {
  /** Identifiant technique attendu par le backend (ex. `groq_qwen`, `azure`, `ollama_finetuned`). */
  id: string;
  /** Libellé complet affiché dans le menu déroulant. */
  label: string;
  /** Indique si la clé API ou le serveur local (Ollama) est opérationnel côté backend. */
  available: boolean;
  /** `true` pour un modèle hébergé dans le cloud, `false` pour une exécution locale souveraine. */
  cloud: boolean;
}

/**
 * Configuration globale renvoyée par le serveur lors de l'initialisation de session.
 * Permet d'adapter dynamiquement l'UI aux capacités disponibles sur la machine hôte.
 */
export interface AppConfig {
  /** Préférences par défaut appliquées au démarrage de la session. */
  defaults: {
    provider: string;
    bge_provider: string;
    clip_provider: string;
    reranker_provider: string;
  };
  /** Catalogue complet des modèles LLM déclarés côté backend et leur disponibilité. */
  providers: ProviderOption[];
  /** Disponibilité des moteurs de recherche vectorielle/reranking distants (Cloudflare, Roboflow). */
  retrieval: {
    cloudflare: boolean;
    roboflow: boolean;
  };
  /** Active le bouton micro (transcription vocale Whisper/Groq via `POST /api/voice`). */
  voice_enabled: boolean;
  /** Active le bouton d'appel vidéo temps réel (`VideoCallModal` + `gemini-4-live`). */
  live_video_enabled?: boolean;
}

/**
 * Préférences actives de routage IA choisies par l'utilisateur pour chaque requête de chat.
 * Transmises dans le corps JSON de `POST /api/chat` et `POST /api/chat/stream`.
 */
export interface Preferences {
  /** Fournisseur LLM de génération (ex. `groq_qwen`, `azure`, `ollama`, `ollama_finetuned`). */
  provider: string;
  /** Moteur d'embeddings textuels BGE-M3 (`cloudflare` ou `local`). */
  bge_provider: string;
  /** Moteur d'embeddings visuels CLIP pour la recherche d'images (`roboflow` ou `local`). */
  clip_provider: string;
  /** Moteur de reranking sémantique (`cloudflare` ou `local`). */
  reranker_provider: string;
}

/**
 * Preuve documentaire vérifiée (citation) rattachée à une réponse RAG.
 * Utilisée par `Sources` (badges cliquables) et `EvidenceModal` (visionneuse de preuve PDF/figure).
 */
export interface Citation {
  /** Identifiant unique de la citation dans la réponse. */
  id: string;
  /** Identifiant du manuel technique source (ex. `SIMATIC_S7_1200F`). */
  document_id: string;
  /** Numéro de page exact dans le document PDF original. */
  page: number;
  /** Identifiant interne du chunk ou de la figure extraite lors de l'ingestion. */
  element_id: string;
  /** Nature de l'élément indexé (ex. `text`, `table`, `figure`). */
  source_type: string;
  /** Extrait textuel indexé correspondant à la preuve. */
  excerpt: string;
  /** Endpoint protégé permettant de charger le rendu visuel (image PNG de la page/figure). */
  image_url: string;
}

/**
 * Mesure de latence d'un composant élémentaire du pipeline backend (ex. embedding, Qdrant, LLM).
 */
export interface TimingComponent {
  /** Nom lisible de l'étape mesurée côté serveur. */
  component: string;
  /** Durée d'exécution en secondes. */
  duration_s: number;
}

/**
 * Récapitulatif de télémétrie temporelle renvoyé avec la réponse pour l'observabilité académique.
 */
export interface Timings {
  /** Latence totale de bout en bout en secondes. */
  total_s?: number;
  /** Décomposition étape par étape affichée en barres proportionnelles dans `ToolTrace`. */
  components?: TimingComponent[];
}

/**
 * Étape exécutée par un agent spécialisé au sein de l'orchestrateur multi-agents LangGraph/SIMANDOC.
 */
export interface AgentStep {
  /** Nom de l'agent sollicité (ex. `Orchestrator`, `RAGAgent`, `MCPAgent`, `Verifier`). */
  agent: string;
  /** Durée éventuelle de l'agent en secondes. */
  duration_s?: number;
  /** Résultat synthétique de l'étape. */
  outcome?: string;
}

/**
 * Ligne d'historique d'intervention issue du serveur MCP (registre de maintenance).
 */
export interface HistoryRow {
  ticket_id?: string;
  date?: string;
  note?: string;
  equipment_id?: string;
}

/**
 * Ticket de maintenance ouvert issu du serveur MCP.
 */
export interface TicketRow {
  ticket_id?: string;
  title?: string;
  description?: string;
  status?: string;
  equipment_id?: string;
}

/**
 * Brouillon de ticket proposé par l'agent avant toute écriture en base MCP.
 * Soumis à validation humaine explicite (Human-in-the-Loop / HITL) via `Confirmation` ou `VideoCallModal`.
 */
export interface TicketDraft {
  /** Identifiant normalisé de l'équipement concerné. */
  equipment_id: string;
  /** Titre court résumant l'anomalie détectée. */
  title: string;
  /** Description détaillée de l'incident à consigner. */
  description: string;
}

/**
 * Charge utile complète d'une réponse structurée produite par le backend SIMANDOC.
 * Agrège la réponse textuelle, les citations vérifiées, la trace multi-agents, les métriques
 * de latence et les données structurées issues du serveur MCP.
 */
export interface AssistantResult {
  /** Statut final du pipeline (ex. `ok`, `denied`, `error`, `mcp_error`). */
  status: string;
  /** Texte principal de la réponse au format Markdown/GFM. */
  answer: string;
  /** Citations documentaires vérifiées et filtrées par le périmètre RBAC. */
  citations?: Citation[];
  /** Chaîne des agents exécutés lors du traitement de la question. */
  agent_trace?: AgentStep[];
  /** Métriques détaillées de temps de réponse. */
  timings?: Timings | null;
  /** Métadonnées sur le modèle LLM ayant généré la réponse (et éventuel motif de repli). */
  generation?: {
    provider?: string;
    model?: string;
    reason?: string;
  } | null;
  /** Extrait verbatim mis en avant comme preuve principale dans le composant `Sources`. */
  support?: {
    quote?: string;
    document_id?: string;
    page?: number;
  } | null;
  /** Liste des réserves, limites ou incertitudes signalées par le garde-fou anti-hallucination. */
  uncertainties?: string[];
  /** Historique d'interventions MCP retourné directement par la requête. */
  history?: HistoryRow[];
  /** Tickets MCP ouverts retournés directement par la requête. */
  tickets?: TicketRow[];
  /** Bloc combiné lorsque l'orchestrateur a interrogé à la fois le RAG documentaire et le registre MCP. */
  register?: {
    status?: string;
    answer?: string;
    history?: HistoryRow[];
    tickets?: TicketRow[];
  };
}

/**
 * Résumé léger d'une conversation persistée en base SQLite côté backend (affiché dans `Sidebar`).
 */
export interface ConversationSummary {
  id: string;
  title: string;
  /** Horodatage Unix de création (en secondes). */
  created_at: number;
  /** Horodatage Unix de dernière mise à jour (en secondes). */
  updated_at: number;
}

/**
 * Modèle de message conservé dans l'état local React (`App.tsx`) et synchronisé
 * avec le store externe `@assistant-ui/react` (`useExternalStoreRuntime`).
 */
export interface ChatItem {
  /** Identifiant unique du message (UUID v4 ou ID restauré depuis la base). */
  id: string;
  /** Auteur du message dans le fil de discussion. */
  role: "user" | "assistant";
  /** Contenu textuel principal du message. */
  text: string;
  /** Aperçu Data URL base64 d'une image jointe par l'utilisateur (multimodal). */
  imagePreview?: string;
  /** Étapes de raisonnement capturées en streaming SSE puis conservées pour relecture. */
  thinkingSteps?: string[];
  /** Résultat structuré complet renvoyé par le pipeline IA (citations, timings, MCP). */
  result?: AssistantResult;
  /** Brouillon de ticket en attente de validation HITL (Human-in-the-Loop). */
  ticketDraft?: TicketDraft;
  /** État final de la décision humaine une fois le brouillon approuvé ou refusé. */
  ticketResolved?: "approved" | "refused";
  /** Message d'erreur éventuel affiché en mode dégradé. */
  error?: string;
  /** Date JavaScript de création du message. */
  createdAt: Date;
}
