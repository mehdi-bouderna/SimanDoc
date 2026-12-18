/**
 * @file App.tsx
 * @description Composant racine et orchestrateur d'état principal de l'interface web SIMANDOC (Étape 7).
 *
 * Position dans l'architecture :
 * - Point central qui coordonne l'authentification RBAC, la persistance des conversations,
 *   le streaming SSE du pipeline multi-agents RAG/MCP (`scripts/web_api.py`), la validation humaine HITL
 *   de création de tickets, la transcription vocale et l'appel vidéo temps réel (`scripts/live_call.py`).
 * - Fait le pont entre notre état applicatif React (`items: ChatItem[]`) et le runtime externe de
 *   `@assistant-ui/react` (`useExternalStoreRuntime` + `AssistantRuntimeProvider`), tout en exposant
 *   les données métier riches (citations, timings, traces, brouillons HITL) via `ThreadUIContext`.
 *
 * Composant parent : `main.tsx`.
 * Composants enfants : `LoginView`, `Sidebar`, `AssistantThread`, `TicketsModal`, `VideoCallModal`, `EvidenceModal`.
 *
 * Dépendances :
 * - `@assistant-ui/react` : primitives de chat et synchronisation avec notre store React (`useExternalStoreRuntime`).
 * - `lucide-react` : icônes de menu mobile et d'appel vidéo.
 * - `react` : hooks d'état, mémoïsation et effets de cycle de vie.
 * - `./api` : couche cliente REST/SSE vers `scripts/web_api.py`.
 * - `./components/Avatar3D` (`preloadDefaultAvatar`) : préchargement silencieux du modèle 3D `.glb`.
 *
 * Moment d'intervention : monté en permanence ; affiche `LoginView` avant authentification, puis le
 * workspace complet (barre latérale + fil de chat + modales).
 */

// Primitives de runtime @assistant-ui/react reliant notre état React local à l'interface de chat
import {
  AssistantRuntimeProvider,
  useExternalStoreRuntime,
  type AppendMessage,
  type ThreadMessageLike,
} from "@assistant-ui/react";
// Icônes de navigation mobile et du bouton d'appel vidéo Gemini 4 Live
import { Menu, Video } from "lucide-react";
// Hooks standards React pour gérer la session, le fil de messages et optimiser les callbacks
import { useCallback, useEffect, useMemo, useState } from "react";
// Fonctions clientes HTTP/SSE communiquant avec les routes FastAPI de `scripts/web_api.py`
import {
  ApiError,
  clearChat,
  decideTicket,
  deleteConversation,
  fetchMe,
  listConversations,
  loadConversation,
  login,
  logout,
  sendChatStream,
  transcribeVoice,
} from "./api";
// Composant de fil conversationnel et contexte React transportant les métadonnées métier SIMANDOC
import { AssistantThread, ThreadUIContext } from "./components/AssistantThread";
// Préchargement silencieux en RAM du fichier `/avatar.glb` dès la connexion réussie
import { preloadDefaultAvatar } from "./components/Avatar3D";
// Modale de vérification visuelle des pages PDF et figures extraites (contrôlée par RBAC)
import { EvidenceModal } from "./components/EvidenceModal";
// Vue d'authentification par clé d'accès MaintiDoc
import { LoginView } from "./components/LoginView";
// Barre latérale (historique, bascules RAG Cloud/Local, périmètre RBAC)
import { Sidebar } from "./components/Sidebar";
// Modale de consultation directe du registre MCP (tickets ouverts et historique d'interventions)
import { TicketsModal } from "./components/TicketsModal";
// Modale d'appel vidéo/vocal full-duplex `gemini-4-live` avec avatar 3D lip-sync
import { VideoCallModal } from "./components/VideoCallModal";
// Contrats TypeScript partagés avec le backend
import type { Actor, AppConfig, ChatItem, Citation, ConversationSummary, Preferences } from "./types";

/** Clé `sessionStorage` conservant l'identifiant de session le temps de l'onglet navigateur. */
const SESSION_KEY = "simandoc_session_id";

/**
 * Composant racine SIMANDOC gérant la session utilisateur, les échanges IA multimodaux et les modales.
 *
 * @returns Écran de chargement, formulaire `LoginView`, ou interface complète de chat & maintenance.
 */
export default function App() {
  // Restauration paresseuse de la session depuis `sessionStorage` (survit à un rafraîchissement F5)
  const [sessionId, setSessionId] = useState<string | null>(() => sessionStorage.getItem(SESSION_KEY));
  const [actor, setActor] = useState<Actor | null>(null);
  const [config, setConfig] = useState<AppConfig | null>(null);
  // Préférences de routage IA (LLM + moteurs RAG hybrides) initialisées puis écrasées par `config.defaults`
  const [prefs, setPrefs] = useState<Preferences>({
    provider: "groq_qwen",
    bge_provider: "cloudflare",
    clip_provider: "roboflow",
    reranker_provider: "cloudflare",
  });

  const [loginError, setLoginError] = useState<string | null>(null);
  const [loginLoading, setLoginLoading] = useState(false);
  // Évite un flash de `LoginView` pendant que `GET /api/me` valide une session existante
  const [booting, setBooting] = useState(Boolean(sessionId));

  // Source de vérité unique des messages affichés dans le fil et synchronisés avec `@assistant-ui/react`
  const [items, setItems] = useState<ChatItem[]>([]);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [ticketsOpen, setTicketsOpen] = useState(false);
  // États pilotant le streaming SSE temps réel dans `Reasoning`
  const [isRunning, setIsRunning] = useState(false);
  const [thinkingSteps, setThinkingSteps] = useState<string[]>([]);
  const [thinkingStartedAt, setThinkingStartedAt] = useState<number | null>(null);
  // Pièce jointe photo en attente d'envoi (glisser-déposer, collage Ctrl+V ou sélecteur de fichier)
  const [pendingImage, setPendingImage] = useState<{ dataUrl: string; name: string } | null>(null);
  // Citation active ouverte dans `EvidenceModal` (partagée entre le chat texte et `VideoCallModal`)
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const [decidingTicketId, setDecidingTicketId] = useState<string | null>(null);
  const [transcribing, setTranscribing] = useState(false);
  const [dark, setDark] = useState(true);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  // Raccourci URL `?call=1` permettant d'ouvrir directement l'appel vidéo Live (utile pour démos mobiles)
  const [callOpen, setCallOpen] = useState(() => new URLSearchParams(window.location.search).get("call") === "1");

  // Précharge silencieusement `/avatar.glb` 1,2 s après connexion afin que l'appel vidéo s'ouvre instantanément
  useEffect(() => {
    if (!actor || !config?.live_video_enabled) return;
    const timer = window.setTimeout(() => preloadDefaultAvatar(), 1200);
    return () => window.clearTimeout(timer);
  }, [actor, config?.live_video_enabled]);

  // Vérification initiale de la session stockée (`GET /api/me`) puis chargement de l'historique des conversations
  useEffect(() => {
    if (!sessionId) {
      setBooting(false);
      return;
    }
    fetchMe(sessionId)
      .then(async (data) => {
        setActor(data.actor);
        setConfig(data.config);
        setPrefs(data.config.defaults);
        const hist = await listConversations(sessionId).catch(() => ({ conversations: [] }));
        setConversations(hist.conversations);
      })
      .catch(() => {
        // Session expirée ou serveur redémarré : purge locale et retour propre à l'écran de connexion
        sessionStorage.removeItem(SESSION_KEY);
        setSessionId(null);
      })
      .finally(() => setBooting(false));
  }, [sessionId]);

  /**
   * Authentifie l'opérateur via `POST /api/login`, mémorise le `session_id`, charge son profil RBAC,
   * les paramètres serveurs par défaut et la liste de ses conversations enregistrées.
   */
  const handleLogin = async (key: string) => {
    setLoginLoading(true);
    setLoginError(null);
    try {
      const data = await login(key);
      sessionStorage.setItem(SESSION_KEY, data.session_id);
      setSessionId(data.session_id);
      setActor(data.actor);
      setConfig(data.config);
      setPrefs(data.config.defaults);
      setItems([]);
      setActiveConversationId(null);
      const hist = await listConversations(data.session_id).catch(() => ({ conversations: [] }));
      setConversations(hist.conversations);
    } catch (err) {
      setLoginError(err instanceof Error ? err.message : "Échec de connexion.");
    } finally {
      setLoginLoading(false);
    }
  };

  /**
   * Ferme la session côté backend (`POST /api/logout`) puis efface toutes les données sensibles en mémoire.
   */
  const handleLogout = async () => {
    if (sessionId) {
      await logout(sessionId).catch(() => {});
    }
    sessionStorage.removeItem(SESSION_KEY);
    setSessionId(null);
    setActor(null);
    setItems([]);
    setConversations([]);
    setActiveConversationId(null);
    setPendingImage(null);
  };

  /**
   * Réinitialise la conversation active (`POST /api/new-chat`) pour repartir avec une fenêtre de contexte vierge.
   */
  const handleNewChat = async () => {
    if (sessionId) {
      await clearChat(sessionId).catch(() => {});
    }
    setItems([]);
    setActiveConversationId(null);
    setPendingImage(null);
  };

  /**
   * Restaure une conversation historique depuis SQLite (`GET /api/conversations/:id`) et reconvertit
   * les horodatages Unix (secondes) en objets `Date` JavaScript.
   */
  const handleSelectConversation = async (convId: string) => {
    if (!sessionId || isRunning) return;
    try {
      const data = await loadConversation(sessionId, convId);
      setActiveConversationId(data.conversation_id);
      setItems(
        data.messages.map((m) => ({
          id: m.id,
          role: m.role,
          text: m.text,
          result: m.result,
          ticketDraft: m.ticketDraft,
          ticketResolved: m.ticketResolved,
          createdAt: new Date(m.created_at * 1000),
        })),
      );
      setPendingImage(null);
    } catch {
      // Ignore un échec ponctuel de chargement sans perturber la conversation en cours
    }
  };

  /**
   * Supprime une conversation côté serveur puis met à jour immédiatement la barre latérale.
   */
  const handleDeleteConversation = async (convId: string) => {
    if (!sessionId) return;
    await deleteConversation(sessionId, convId).catch(() => {});
    setConversations((prev) => prev.filter((c) => c.id !== convId));
    if (activeConversationId === convId) {
      setActiveConversationId(null);
      setItems([]);
    }
  };

  /**
   * Pipeline principal d'envoi d'une question (texte et/ou photo) vers `POST /api/chat/stream`.
   *
   * Étapes clés :
   * 1. Ajout optimiste immédiat du message utilisateur dans `items` + initialisation du chrono `thinkingStartedAt`.
   * 2. Ouverture du flux SSE (`sendChatStream`) : chaque événement `step` dédupliqué alimente `thinkingSteps`
   *    en direct dans le composant `Reasoning`, tout en restant conservé dans le message final pour relecture.
   * 3. Synchronisation de l'historique de la barre latérale (création ou remontée en tête de la conversation active).
   * 4. Gestion des deux issues possibles :
   *    - `ticket_draft` -> affiche la carte de validation humaine HITL (`Confirmation`).
   *    - `response` -> affiche la réponse Markdown, citations vérifiées, trace agents et tableaux MCP.
   * 5. En cas d'erreur `401` (`ApiError`), force la reconnexion proprement.
   */
  const dispatchQuestion = useCallback(
    async (text: string, attachedPhoto?: { dataUrl: string; name: string } | null) => {
      if (!sessionId || isRunning) return;
      const trimmed = text.trim();
      const image = attachedPhoto !== undefined ? attachedPhoto : pendingImage;
      if (!trimmed && !image) return;

      const userItem: ChatItem = {
        id: crypto.randomUUID(),
        role: "user",
        text: trimmed || "Analyse cette photo.",
        imagePreview: image?.dataUrl,
        createdAt: new Date(),
      };
      // Tableau local mutable permettant d'attacher l'historique exact des étapes SSE au message assistant final
      const capturedSteps: string[] = ["Analyse de la demande"];
      setItems((prev) => [...prev, userItem]);
      setPendingImage(null);
      setThinkingSteps([...capturedSteps]);
      setThinkingStartedAt(Date.now());
      setIsRunning(true);

      try {
        const reply = await sendChatStream(
          sessionId,
          {
            text: trimmed,
            image_base64: image?.dataUrl || null,
            ...prefs,
          },
          (label) => {
            // Déduplique les jalons consécutifs identiques avant mise à jour de l'UI
            if (capturedSteps[capturedSteps.length - 1] !== label) {
              capturedSteps.push(label);
              setThinkingSteps([...capturedSteps]);
            }
          },
        );
        // Met à jour l'identifiant et l'ordre chronologique dans la barre latérale
        if (reply.conversation_id) {
          setActiveConversationId(reply.conversation_id);
        }
        if (reply.conversation) {
          const created = reply.conversation;
          setConversations((prev) => [created, ...prev.filter((c) => c.id !== created.id)]);
        } else if (reply.conversation_id) {
          const activeId = reply.conversation_id;
          setConversations((prev) => {
            const target = prev.find((c) => c.id === activeId);
            if (!target) return prev;
            return [{ ...target, updated_at: Math.floor(Date.now() / 1000) }, ...prev.filter((c) => c.id !== activeId)];
          });
        }
        if (reply.type === "ticket_draft") {
          // Interruption HITL : aucun ticket n'est encore écrit en base MCP avant approbation humaine
          setItems((prev) => [
            ...prev,
            {
              id: crypto.randomUUID(),
              role: "assistant",
              text: "Aucun ticket n'a encore été créé. Vérifiez le brouillon ci-dessous avant de confirmer.",
              thinkingSteps: [...capturedSteps],
              ticketDraft: reply.draft,
              createdAt: new Date(),
            },
          ]);
        } else {
          setItems((prev) => [
            ...prev,
            {
              id: crypto.randomUUID(),
              role: "assistant",
              text: reply.result.answer || "",
              thinkingSteps: [...capturedSteps],
              result: reply.result,
              createdAt: new Date(),
            },
          ]);
        }
      } catch (err) {
        if (err instanceof ApiError && err.status === 401) {
          sessionStorage.removeItem(SESSION_KEY);
          setSessionId(null);
          setActor(null);
          return;
        }
        const msg = err instanceof Error ? err.message : "Erreur de communication avec SIMANDOC.";
        setItems((prev) => [
          ...prev,
          {
            id: crypto.randomUUID(),
            role: "assistant",
            text: msg,
            error: msg,
            createdAt: new Date(),
          },
        ]);
      } finally {
        setIsRunning(false);
        setThinkingSteps([]);
        setThinkingStartedAt(null);
      }
    },
    [sessionId, isRunning, pendingImage, prefs],
  );

  /**
   * Soumet la décision HITL (approbation ou refus) pour un brouillon de ticket (`POST /api/ticket/decision`),
   * fige l'état du message porteur du brouillon puis ajoute la confirmation/annulation renvoyée par le serveur MCP.
   */
  const handleTicketDecision = useCallback(
    async (messageId: string, approved: boolean) => {
      if (!sessionId || decidingTicketId) return;
      setDecidingTicketId(messageId);
      try {
        const reply = await decideTicket(sessionId, approved);
        setItems((prev) => [
          ...prev.map((m) =>
            m.id === messageId
              ? { ...m, ticketResolved: approved ? ("approved" as const) : ("refused" as const) }
              : m,
          ),
          {
            id: crypto.randomUUID(),
            role: "assistant",
            text: reply.result.answer || "",
            result: reply.result,
            createdAt: new Date(),
          },
        ]);
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Erreur lors de la validation du ticket.";
        setItems((prev) => [
          ...prev,
          { id: crypto.randomUUID(), role: "assistant", text: msg, error: msg, createdAt: new Date() },
        ]);
      } finally {
        setDecidingTicketId(null);
      }
    },
    [sessionId, decidingTicketId],
  );

  /**
   * Envoie l'audio dicté en base64 vers `POST /api/voice` (Whisper/Groq) puis injecte automatiquement
   * la transcription obtenue dans le pipeline conversationnel `dispatchQuestion`.
   */
  const handleVoiceRecorded = useCallback(
    async (audioBase64: string, mimeType: string) => {
      if (!sessionId) return;
      setTranscribing(true);
      try {
        const { transcript } = await transcribeVoice(sessionId, audioBase64, mimeType);
        if (transcript) {
          await dispatchQuestion(transcript, null);
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Échec de la transcription vocale.";
        setItems((prev) => [
          ...prev,
          { id: crypto.randomUUID(), role: "assistant", text: msg, error: msg, createdAt: new Date() },
        ]);
      } finally {
        setTranscribing(false);
      }
    },
    [sessionId, dispatchQuestion],
  );

  /**
   * Adaptateur requis par `useExternalStoreRuntime` : projette chaque `ChatItem` métier SIMANDOC
   * vers le format minimal `ThreadMessageLike` compris par `@assistant-ui/react`.
   */
  const convertMessage = useCallback((item: ChatItem): ThreadMessageLike => ({
    id: item.id,
    role: item.role,
    content: [{ type: "text", text: item.text }],
    createdAt: item.createdAt,
  }), []);

  /**
   * Callback déclenché par `ComposerPrimitive.Send` lorsque l'utilisateur valide le champ texte :
   * extrait les segments textuels d'`AppendMessage` et appelle `dispatchQuestion`.
   */
  const onNew = useCallback(
    async (message: AppendMessage) => {
      const text = message.content
        .filter((part): part is { type: "text"; text: string } => part.type === "text")
        .map((part) => part.text)
        .join("\n");
      await dispatchQuestion(text);
    },
    [dispatchQuestion],
  );

  /**
   * Runtime externe `@assistant-ui/react` : conserve React comme unique source de vérité (`items`),
   * tout en bénéficiant de l'auto-scroll, de l'accessibilité clavier et des primitives de composeur/copie.
   */
  const runtime = useExternalStoreRuntime<ChatItem>({
    messages: items,
    isRunning,
    convertMessage,
    onNew,
  });

  // Indexation O(1) des `ChatItem` par identifiant afin que `UserMessage` et `AssistantMessage`
  // retrouvent instantanément leurs métadonnées enrichies (citations, timings, HITL, aperçu photo)
  const itemsById = useMemo(() => {
    const map: Record<string, ChatItem> = {};
    for (const item of items) map[item.id] = item;
    return map;
  }, [items]);

  if (booting) {
    return (
      <div className="flex h-dvh items-center justify-center bg-[#212121] text-sm text-[#8e8e8e]">
        Chargement...
      </div>
    );
  }

  if (!sessionId || !actor || !config) {
    return <LoginView onLogin={handleLogin} error={loginError} loading={loginLoading} />;
  }

  return (
    <div
      className={`flex h-dvh overflow-hidden ${
        dark ? "bg-[#212121] text-[#ececec]" : "bg-white text-neutral-900"
      }`}
    >
      <Sidebar
        actor={actor}
        config={config}
        prefs={prefs}
        conversations={conversations}
        activeConversationId={activeConversationId}
        onSelectConversation={handleSelectConversation}
        onDeleteConversation={handleDeleteConversation}
        onOpenTickets={() => setTicketsOpen(true)}
        onChangePrefs={setPrefs}
        onNewChat={handleNewChat}
        onLogout={handleLogout}
        dark={dark}
        onToggleTheme={() => setDark((d) => !d)}
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />

      <main className="flex min-w-0 flex-1 flex-col">
        {/* Whisper-quiet top bar (ModelSelector & Context live cleanly inside Composer) */}
        <header className="flex items-center justify-between gap-2 px-3 py-2.5 sm:px-4 sm:py-3">
          <div className="flex items-center gap-2 min-w-0">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              className={`shrink-0 rounded-lg p-1.5 lg:hidden ${
                dark ? "text-[#9b9b9b] hover:bg-[#2a2a2a]" : "text-neutral-600 hover:bg-neutral-100"
              }`}
              aria-label="Menu"
            >
              <Menu className="h-5 w-5" />
            </button>
            <span className="text-sm font-semibold tracking-tight lg:hidden">SIMANDOC</span>
          </div>

          {config.live_video_enabled && (
            <button
              type="button"
              onClick={() => setCallOpen(true)}
              className={`shrink-0 inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-medium transition ${
                dark
                  ? "border-[#333333] bg-[#1a1a1a] text-white hover:bg-[#262626]"
                  : "border-neutral-200 bg-white text-neutral-900 hover:bg-neutral-100"
              }`}
            >
              <Video className="h-3.5 w-3.5" />
              <span className="hidden xs:inline sm:inline">Appel vidéo</span>
            </button>
          )}
        </header>

        <ThreadUIContext.Provider
          value={{
            items,
            itemsById,
            actor,
            providers: config.providers,
            prefs,
            onChangeProvider: (provider) => setPrefs((p) => ({ ...p, provider })),
            onNewChat: handleNewChat,
            dark,
            voiceEnabled: config.voice_enabled,
            isRunning,
            thinkingSteps,
            thinkingStartedAt,
            pendingImage,
            setPendingImage,
            onQuickPrompt: (prompt) => dispatchQuestion(prompt, null),
            onOpenCitation: setActiveCitation,
            onTicketDecision: handleTicketDecision,
            onVoiceRecorded: handleVoiceRecorded,
            decidingTicketId,
            transcribing,
          }}
        >
          <AssistantRuntimeProvider runtime={runtime}>
            <AssistantThread />
          </AssistantRuntimeProvider>
        </ThreadUIContext.Provider>
      </main>

      {ticketsOpen && (
        <TicketsModal
          sessionId={sessionId}
          dark={dark}
          onClose={() => setTicketsOpen(false)}
        />
      )}

      {callOpen && (
        <VideoCallModal
          sessionId={sessionId}
          onClose={() => setCallOpen(false)}
          onOpenCitation={setActiveCitation}
        />
      )}

      <EvidenceModal
        citation={activeCitation}
        sessionId={sessionId}
        onClose={() => setActiveCitation(null)}
      />
    </div>
  );
}
