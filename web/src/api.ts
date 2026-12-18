/**
 * @file api.ts
 * @description Couche cliente HTTP/SSE centralisant toutes les communications avec le backend FastAPI.
 *
 * Position dans l'architecture :
 * - Interface unique entre le frontend React (`web/src/`) et les routes REST / Server-Sent Events
 *   exposées par `scripts/web_api.py` (proxifiées par Vite en développement ou servies sur la même origine en production).
 * - Gère automatiquement l'authentification par jeton de session (`Authorization: Bearer <sessionId>`),
 *   la normalisation des erreurs HTTP (`ApiError`) et le décodage incrémental du flux SSE (`POST /api/chat/stream`).
 *
 * Composants appelants :
 * - `App.tsx` (login, session, chat streaming, historique, validation HITL, transcription vocale).
 * - `TicketsModal.tsx` (`fetchTickets`).
 * - `EvidenceModal.tsx` (`citationImageUrl`).
 *
 * Dépendances :
 * - API natives du navigateur : `fetch`, `ReadableStreamDefaultReader`, `TextDecoder`.
 * - `./types` : contrats de données TypeScript partagés avec le backend.
 *
 * Moment d'intervention : à chaque interaction réseau (authentification, envoi d'une question,
 * streaming du raisonnement, consultation de preuves ou du registre MCP).
 */

// Importation uniquement des types (aucun coût à l'exécution) décrivant les échanges JSON backend
import type {
  Actor, AppConfig, AssistantResult, ConversationSummary, HistoryRow, Preferences, TicketDraft, TicketRow,
} from "./types";

/**
 * Erreur métier encapsulant le code HTTP renvoyé par `scripts/web_api.py`.
 * Permet notamment à `App.tsx` de détecter une expiration de session (`status === 401`)
 * pour rediriger proprement l'utilisateur vers `LoginView`.
 */
export class ApiError extends Error {
  /** Code de statut HTTP associé à l'échec (ex. 400, 401, 403, 500). */
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

/**
 * Helper générique pour exécuter une requête JSON authentifiée auprès du backend.
 *
 * Étapes clés :
 * 1. Injecte `Content-Type: application/json` et, si présent, l'en-tête `Authorization: Bearer <sessionId>`.
 * 2. Parse la réponse JSON de manière tolérante (évite un crash si le corps est vide).
 * 3. Lève une `ApiError` typée dès que `res.ok` est faux.
 *
 * @template T - Type attendu de la réponse JSON désérialisée.
 * @param url - Route relative de l'API (ex. `/api/me`).
 * @param options - Options standards `fetch` (méthode, corps JSON, en-têtes additionnels).
 * @param sessionId - Jeton de session optionnel issu de `POST /api/login`.
 * @returns Promesse résolue avec la donnée typée `T`.
 */
async function requestJson<T>(
  url: string,
  options: RequestInit = {},
  sessionId?: string | null,
): Promise<T> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...(options.headers as Record<string, string> | undefined),
  };
  // Transmission sécurisée du jeton de session via en-tête Bearer (contrôlé par RBAC côté backend)
  if (sessionId) {
    headers["Authorization"] = `Bearer ${sessionId}`;
  }
  const res = await fetch(url, { ...options, headers });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new ApiError(data.error || `Erreur HTTP ${res.status}`, res.status);
  }
  return data as T;
}

/**
 * Authentifie un utilisateur à partir de sa clé d'accès MaintiDoc (`POST /api/login`).
 * Retourne l'identifiant de session, le profil RBAC (`Actor`) et la configuration serveur (`AppConfig`).
 */
export function login(key: string): Promise<{ session_id: string; actor: Actor; config: AppConfig }> {
  return requestJson("/api/login", {
    method: "POST",
    body: JSON.stringify({ key }),
  });
}

/**
 * Vérifie une session existante stockée dans `sessionStorage` et recharge le profil + la config (`GET /api/me`).
 */
export function fetchMe(sessionId: string): Promise<{ actor: Actor; config: AppConfig }> {
  return requestJson("/api/me", { method: "GET" }, sessionId);
}

/**
 * Invalide la session côté serveur (`POST /api/logout`) lors de la déconnexion volontaire.
 */
export function logout(sessionId: string): Promise<{ status: string }> {
  return requestJson("/api/logout", { method: "POST" }, sessionId);
}

/**
 * Réinitialise la mémoire conversationnelle active côté backend (`POST /api/new-chat`)
 * sans supprimer les conversations archivées dans l'historique.
 */
export function clearChat(sessionId: string): Promise<{ status: string }> {
  return requestJson("/api/new-chat", { method: "POST" }, sessionId);
}

/**
 * Union discriminée des deux types de réponses possibles après une requête de chat :
 * - `response` : réponse finale complète du pipeline RAG/MCP.
 * - `ticket_draft` : interruption Human-in-the-Loop (HITL) demandant validation d'un brouillon de ticket.
 */
export type ChatReply =
  | { type: "response"; result: AssistantResult; conversation_id?: string; conversation?: ConversationSummary | null }
  | { type: "ticket_draft"; draft: TicketDraft; conversation_id?: string; conversation?: ConversationSummary | null };

/**
 * Envoie une requête de chat en mode JSON synchrone classique (`POST /api/chat`).
 * Sert également de repli automatique (fallback) si le navigateur ne supporte pas le streaming `ReadableStream`.
 */
export function sendChat(
  sessionId: string,
  payload: { text: string; image_base64?: string | null } & Preferences,
): Promise<ChatReply> {
  return requestJson(
    "/api/chat",
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
    sessionId,
  );
}

/**
 * Envoie une question (texte + image optionnelle + préférences LLM/RAG) sur l'endpoint
 * Server-Sent Events `POST /api/chat/stream` et remonte en temps réel chaque étape du raisonnement.
 *
 * Justification technique :
 * - Contrairement à `EventSource` (limité à HTTP GET et sans en-tête `Authorization` natif),
 *   l'utilisation de `fetch` + `res.body.getReader()` permet d'envoyer un payload POST volumineux
 *   (ex. photo encodée en base64) tout en conservant le jeton Bearer et le streaming temps réel.
 *
 * Protocole SSE attendu depuis `scripts/web_api.py` (trames séparées par `\n\n`) :
 * - `data: {"type": "step", "label": "..."}` -> notifie l'UI via `onStep` (affiché dans `Reasoning`).
 * - `data: {"type": "error", "error": "..."}` -> interrompt le flux en levant une `ApiError`.
 * - `data: {"type": "done", "payload": ChatReply}` -> livre la réponse structurée finale ou le brouillon HITL.
 *
 * @param sessionId - Jeton de session Bearer.
 * @param payload - Question utilisateur, éventuelle image Data URL et choix de modèles/moteurs RAG.
 * @param onStep - Callback invoqué à chaque jalon d'exécution émis par l'orchestrateur backend.
 * @returns Promesse résolue avec la `ChatReply` finale.
 */
export async function sendChatStream(
  sessionId: string,
  payload: { text: string; image_base64?: string | null } & Preferences,
  onStep: (label: string) => void,
): Promise<ChatReply> {
  const res = await fetch("/api/chat/stream", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${sessionId}`,
    },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw new ApiError(data.error || `Erreur HTTP ${res.status}`, res.status);
  }
  const reader = res.body?.getReader();
  // Repli transparent sur l'endpoint bloquant si le flux binaire n'est pas disponible
  if (!reader) {
    return sendChat(sessionId, payload);
  }
  const decoder = new TextDecoder();
  // Tampon accumulant les morceaux réseau (un événement SSE peut être découpé sur plusieurs paquets TCP)
  let buffer = "";
  let finalReply: ChatReply | null = null;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    // `{ stream: true }` préserve les séquences UTF-8 multi-octets coupées entre deux chunks
    buffer += decoder.decode(value, { stream: true });
    // En SSE, chaque événement complet est délimité par une ligne vide (`\n\n`)
    const parts = buffer.split("\n\n");
    // Le dernier fragment (potentiellement incomplet) reste dans le tampon pour la lecture suivante
    buffer = parts.pop() || "";
    for (const part of parts) {
      // Extraction de la ligne `data: ...` conformément à la spécification SSE
      const line = part
        .split("\n")
        .find((l) => l.startsWith("data:"));
      if (!line) continue;
      const jsonStr = line.slice(5).trim();
      if (!jsonStr) continue;
      const evt = JSON.parse(jsonStr);
      if (evt.type === "step" && typeof evt.label === "string") {
        // Mise à jour temps réel du panneau de réflexion (`Reasoning`)
        onStep(evt.label);
      } else if (evt.type === "error") {
        throw new ApiError(evt.error || "Erreur de traitement.", 400);
      } else if (evt.type === "done" && evt.payload) {
        finalReply = evt.payload as ChatReply;
      }
    }
  }
  // Sécurité : si le flux s'est coupé avant l'événement `done`, on signale une réponse incomplète
  if (!finalReply) {
    throw new ApiError("Réponse incomplète du serveur.", 500);
  }
  return finalReply;
}

/**
 * Récupère la liste des conversations enregistrées pour l'utilisateur courant (`GET /api/conversations`).
 */
export function listConversations(sessionId: string): Promise<{ conversations: ConversationSummary[] }> {
  return requestJson("/api/conversations", { method: "GET" }, sessionId);
}

/**
 * Format sérialisé d'un message tel que persisté par le backend SQLite et renvoyé par `loadConversation`.
 */
export interface StoredMessagePayload {
  id: string;
  role: "user" | "assistant";
  text: string;
  /** Horodatage Unix en secondes (converti en `Date` côté client dans `App.tsx`). */
  created_at: number;
  result?: AssistantResult;
  ticketDraft?: TicketDraft;
  ticketResolved?: "approved" | "refused";
}

/**
 * Recharge tous les messages d'une conversation passée et réactive son contexte côté serveur
 * (`GET /api/conversations/:convId`).
 */
export function loadConversation(
  sessionId: string,
  convId: string,
): Promise<{ conversation_id: string; messages: StoredMessagePayload[] }> {
  return requestJson(`/api/conversations/${encodeURIComponent(convId)}`, { method: "GET" }, sessionId);
}

/**
 * Supprime définitivement une conversation de l'historique utilisateur (`DELETE /api/conversations/:convId`).
 */
export function deleteConversation(sessionId: string, convId: string): Promise<{ deleted: boolean }> {
  return requestJson(`/api/conversations/${encodeURIComponent(convId)}`, { method: "DELETE" }, sessionId);
}

/**
 * Interroge le registre MCP (tickets ouverts et historique d'interventions) filtré selon
 * le périmètre RBAC de l'utilisateur (`GET /api/tickets`).
 */
export function fetchTickets(
  sessionId: string,
): Promise<{ can_read: boolean; tickets: TicketRow[]; history: HistoryRow[] }> {
  return requestJson("/api/tickets", { method: "GET" }, sessionId);
}

/**
 * Transmet la décision humaine HITL (approbation ou refus) pour le brouillon de ticket en attente
 * (`POST /api/ticket/decision`). Le backend n'écrit dans le registre MCP qu'en cas d'approbation explicite.
 */
export function decideTicket(
  sessionId: string,
  approved: boolean,
): Promise<{ type: "response"; result: AssistantResult }> {
  return requestJson(
    "/api/ticket/decision",
    {
      method: "POST",
      body: JSON.stringify({ approved }),
    },
    sessionId,
  );
}

/**
 * Envoie un enregistrement audio encodé en base64 (`audio/webm` ou `audio/mp4`) vers `POST /api/voice`
 * pour transcription Speech-to-Text avant soumission comme question textuelle.
 */
export function transcribeVoice(
  sessionId: string,
  audioBase64: string,
  mimeType: string,
): Promise<{ transcript: string }> {
  return requestJson(
    "/api/voice",
    {
      method: "POST",
      body: JSON.stringify({ audio_base64: audioBase64, mime_type: mimeType }),
    },
    sessionId,
  );
}

/**
 * Construit l'URL authentifiée d'une image de preuve documentaire (rendu de page PDF ou figure extraite).
 *
 * Justification technique :
 * - Les balises HTML `<img src="...">` ne peuvent pas envoyer d'en-tête HTTP `Authorization: Bearer`.
 * - L'identifiant de session est donc passé dans le paramètre de requête `sid` afin que `scripts/web_api.py`
 *   vérifie à la fois l'authentification et les droits RBAC sur le manuel avant de servir le fichier PNG.
 *
 * @param baseUrl - Chemin relatif renvoyé dans `citation.image_url`.
 * @param sessionId - Jeton de session de l'utilisateur authentifié.
 * @returns URL complète prête pour l'attribut `src` de `<img>`.
 */
export function citationImageUrl(baseUrl: string, sessionId: string): string {
  const sep = baseUrl.includes("?") ? "&" : "?";
  return `${baseUrl}${sep}sid=${encodeURIComponent(sessionId)}`;
}
