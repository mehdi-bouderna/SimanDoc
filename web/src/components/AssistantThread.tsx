/**
 * @file components/AssistantThread.tsx
 * @description Fil conversationnel multimodal principal construit sur `@assistant-ui/react` et les briques `ai-elements/*`.
 *
 * Position dans l'architecture :
 * - Cœur de l'expérience de chat de l'interface web SIMANDOC (Étape 7), monté à l'intérieur de
 *   `AssistantRuntimeProvider` et `ThreadUIContext.Provider` dans `App.tsx`.
 * - Relie les primitives headless `@assistant-ui/react` (`ThreadPrimitive`, `MessagePrimitive`,
 *   `ComposerPrimitive`, `ActionBarPrimitive`) à toutes les briques IA explicables et multimodales :
 *   - Streaming SSE temps réel du raisonnement (`Reasoning`) et télémétrie multi-agents (`ToolTrace`).
 *   - Réponses techniques riches en Markdown/GFM (`MarkdownContent`) + tableaux MCP + incertitudes.
 *   - Validation humaine Human-in-the-Loop pour la création de tickets (`Confirmation`).
 *   - Citations vérifiées cliquables (`Sources`) ouvrant les pages PDF/figures (`EvidenceModal`).
 *   - Saisie multimodale : texte, photo (upload, Ctrl+V, glisser-déposer jusqu'à 5 Mo) et dictée vocale (`MediaRecorder` -> `POST /api/voice`).
 *   - Contrôles intégrés au composeur : sélecteur de modèles Cloud/Local (`ModelSelector`) et jauge de contexte (`ContextMeter`).
 *
 * Composant parent : `App.tsx`.
 * Composants enfants : `Confirmation`, `ContextMeter`, `ModelSelector`, `Reasoning`, `Sources`,
 * `Suggestions`, `ToolTrace`, `MarkdownContent`.
 *
 * Dépendances :
 * - `@assistant-ui/react` : primitives de thread, gestion de scroll automatique, état de message (`useAuiState`) et copie.
 * - `lucide-react` : icônes d'interface (envoi, micro, image, copie, accordéons).
 * - API Web natives : `FileReader`, `MediaRecorder`, `navigator.mediaDevices.getUserMedia`.
 *
 * Moment d'intervention : affiché en permanence dans la zone principale dès que l'utilisateur est connecté.
 */

// Primitives headless @assistant-ui/react structurant le viewport, les messages, la barre d'actions et le composeur
import {
  ActionBarPrimitive,
  ComposerPrimitive,
  MessagePrimitive,
  ThreadPrimitive,
  useAuiState,
} from "@assistant-ui/react";
// Icônes vectorielles pour les contrôles du composeur et des bulles de messages
import {
  ArrowDown,
  ArrowUp,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  ImagePlus,
  Loader2,
  Mic,
  Square,
  X,
} from "lucide-react";
// Hooks React, Context API et types d'événements multimodaux (fichiers, presse-papiers, drag-and-drop)
import {
  createContext,
  useContext,
  useRef,
  useState,
  type ChangeEvent,
  type ClipboardEvent,
  type DragEvent,
} from "react";
// Contrats métier partagés avec le backend FastAPI
import type { Actor, ChatItem, Citation, Preferences, ProviderOption } from "../types";
// Briques UI IA inspirées de shadcn/ui AI Elements
import { Confirmation } from "./ai-elements/confirmation";
import { ContextMeter } from "./ai-elements/context";
import { ModelSelector } from "./ai-elements/model-selector";
import { Reasoning } from "./ai-elements/reasoning";
import { Sources } from "./ai-elements/sources";
import { Suggestions } from "./ai-elements/suggestion";
import { ToolTrace } from "./ai-elements/tool";
// Rendu sécurisé Markdown/GFM pour les réponses techniques
import { MarkdownContent } from "./MarkdownContent";

/**
 * Valeur du contexte React `ThreadUIContext` injecté par `App.tsx`.
 * Complète le store `@assistant-ui/react` (qui ne stocke que le texte des messages) avec toutes les
 * métadonnées enrichies SIMANDOC (citations, timings, traces, brouillons HITL, préférences et callbacks).
 */
export interface ThreadUIContextValue {
  items: ChatItem[];
  itemsById: Record<string, ChatItem>;
  actor: Actor;
  providers: ProviderOption[];
  prefs: Preferences;
  onChangeProvider: (provider: string) => void;
  onNewChat: () => void;
  dark: boolean;
  voiceEnabled: boolean;
  isRunning: boolean;
  thinkingSteps: string[];
  thinkingStartedAt: number | null;
  pendingImage: { dataUrl: string; name: string } | null;
  setPendingImage: (img: { dataUrl: string; name: string } | null) => void;
  onQuickPrompt: (prompt: string) => void;
  onOpenCitation: (citation: Citation) => void;
  onTicketDecision: (messageId: string, approved: boolean) => Promise<void>;
  onVoiceRecorded: (audioBase64: string, mimeType: string) => Promise<void>;
  decidingTicketId: string | null;
  transcribing: boolean;
}

/** Contexte partagé entre `App.tsx` et tous les sous-composants du fil (`UserMessage`, `AssistantMessage`, `WelcomeEmpty`). */
export const ThreadUIContext = createContext<ThreadUIContextValue | null>(null);

/**
 * Hook interne sécurisé garantissant que les sous-composants du fil sont bien rendus sous `ThreadUIContext.Provider`.
 */
function useThreadUI(): ThreadUIContextValue {
  const ctx = useContext(ThreadUIContext);
  if (!ctx) throw new Error("ThreadUIContext missing");
  return ctx;
}

/**
 * Convertit un objet `File` image (issu d'un upload, collage ou drop) en Data URL base64
 * directement transmissible dans le champ `image_base64` de `POST /api/chat/stream`.
 */
function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

/**
 * Génère jusqu'à 4 suggestions de questions d'accueil strictement filtrées selon les droits RBAC
 * de l'utilisateur connecté (manuels PDF autorisés, équipements MCP et droit de création de ticket).
 * Évite ainsi de suggérer une question qui serait refusée par le contrôle d'accès backend.
 */
function buildRolePrompts(actor: Actor): string[] {
  const docs = new Set(actor.documents);
  const prompts: string[] = [];
  if (docs.has("SIMATIC_S7_1200F")) {
    prompts.push("Quelles sont les deux tensions continues fournies par la CPU de sécurité S7-1200 ?");
    prompts.push("Quelle norme est citée pour les niveaux SIL 1 à SIL 3 de SIMATIC Safety ?");
  }
  if (docs.has("SINAMICS_G120_CU240")) {
    prompts.push("Comment réarmer un défaut sur le variateur SINAMICS G120 CU240 ?");
  }
  if (docs.has("APC_Smart_UPS")) {
    prompts.push("Quelles précautions de sécurité sont indiquées pour l'onduleur APC Smart-UPS ?");
  }
  if (actor.equipments.length > 0) {
    const eq = actor.equipments[0];
    prompts.push(`Quel est l'historique des interventions pour ${eq} ?`);
    if (actor.can_create_tickets) {
      prompts.push(`Créer un ticket pour ${eq} : anomalie détectée lors du contrôle.`);
    }
  }
  return prompts.slice(0, 4);
}

/**
 * Bulle de message utilisateur alignée à droite.
 * Utilise `useAuiState((s) => s.message.id)` pour retrouver dans `itemsById` l'éventuelle photo jointe (`imagePreview`).
 */
function UserMessage() {
  const { itemsById, dark } = useThreadUI();
  // Récupère l'ID du message courant depuis le store externe @assistant-ui/react
  const msgId = useAuiState((s) => s.message.id);
  const item = itemsById[msgId];

  return (
    <MessagePrimitive.Root className="mx-auto flex w-full max-w-3xl justify-end py-3">
      <div
        className={`max-w-[82%] sm:max-w-[78%] rounded-2xl px-4 py-2.5 text-[15px] leading-relaxed ${
          dark ? "bg-[#2f2f2f] text-[#ececec]" : "bg-[#f3f4f6] text-neutral-900"
        }`}
      >
        {item?.imagePreview && (
          <div className="mb-2 overflow-hidden rounded-xl">
            <img
              src={item.imagePreview}
              alt="Photo jointe"
              className="max-h-56 w-auto object-contain"
            />
          </div>
        )}
        <div className="whitespace-pre-wrap break-words">
          <MessagePrimitive.Content />
        </div>
      </div>
    </MessagePrimitive.Root>
  );
}

/**
 * Bloc de réponse de l'assistant IA structuré en couches pédagogiques et vérifiables :
 * 1. Volet repliable « Détails » (`Reasoning` archivé + `ToolTrace` multi-agents et latences).
 * 2. Réponse principale en Markdown/GFM (`MarkdownContent`).
 * 3. Bloc combiné MCP (`result.register.answer`) et alertes d'incertitudes (`uncertainties`).
 * 4. Carte de validation humaine HITL (`Confirmation`) en cas de brouillon de ticket.
 * 5. Tableaux structurés d'historique d'interventions et de tickets MCP ouverts.
 * 6. Badges de sources vérifiées (`Sources`) + bouton de copie (`ActionBarPrimitive.Copy`).
 */
function AssistantMessage() {
  const { itemsById, dark, onOpenCitation, onTicketDecision, decidingTicketId } = useThreadUI();
  const msgId = useAuiState((s) => s.message.id);
  const item = itemsById[msgId];
  const [copied, setCopied] = useState(false);
  const [showDetails, setShowDetails] = useState(false);

  // Extraction défensive des métadonnées métier rattachées à ce message dans `itemsById`
  const result = item?.result;
  const draft = item?.ticketDraft;
  const totalS = result?.timings?.total_s;
  const components = result?.timings?.components || [];
  const trace = result?.agent_trace || [];
  const citations = result?.citations || [];
  // Fusionne les résultats MCP directs ou combinés avec un diagnostic RAG (`result.register`)
  const history = result?.history ?? result?.register?.history;
  const tickets = result?.tickets ?? result?.register?.tickets;
  const savedSteps = item?.thinkingSteps || [];
  const hasDetails = trace.length > 0 || components.length > 0 || savedSteps.length > 0;

  return (
    <MessagePrimitive.Root className="mx-auto w-full max-w-3xl py-4">
      <div className="space-y-3">
        {/* Subtle inline Thought > trigger (like shadcn) — reveals Orchestrator trace & timings on click */}
        {hasDetails && (
          <div>
            <button
              type="button"
              onClick={() => setShowDetails((v) => !v)}
              className={`inline-flex items-center gap-1.5 text-xs font-medium transition ${
                dark ? "text-[#a1a1aa] hover:text-white" : "text-neutral-500 hover:text-neutral-950"
              }`}
            >
              <Check className="h-3.5 w-3.5 rounded-full border border-current p-0.5" />
              <span>Détails</span>
              {typeof totalS === "number" && (
                <span className="font-mono text-[11px] opacity-70">{totalS.toFixed(2)} s</span>
              )}
              {showDetails ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
            </button>

            {showDetails && (
              <div className="mt-2.5 space-y-2.5">
                {savedSteps.length > 0 && (
                  <Reasoning
                    isStreaming={false}
                    duration={totalS}
                    steps={savedSteps}
                    defaultOpen
                    dark={dark}
                  />
                )}
                {(trace.length > 0 || components.length > 0) && (
                  <ToolTrace
                    agentTrace={trace}
                    components={components}
                    totalS={totalS}
                    status={result?.status}
                    model={result?.generation?.model}
                    defaultOpen
                    dark={dark}
                  />
                )}
              </div>
            )}
          </div>
        )}

        {/* Structured Markdown + GFM Table answer */}
        <div className={item?.error ? "text-sm text-[#d4d4d4]" : dark ? "text-[#ececec]" : "text-neutral-900"}>
          <MessagePrimitive.Content
            components={{
              Text: ({ text }) =>
                item?.error ? (
                  <p className="whitespace-pre-wrap">{text}</p>
                ) : (
                  <MarkdownContent text={text} dark={dark} />
                ),
            }}
          />
        </div>

        {/* Combined MCP register summary */}
        {result?.register?.answer && (
          <div
            className={`rounded-xl border px-3.5 py-2.5 text-sm ${
              dark ? "border-[#333333] bg-[#262626] text-[#d4d4d4]" : "border-neutral-200 bg-neutral-50 text-neutral-700"
            }`}
          >
            <span className="font-mono text-xs text-[#8e8e8e]">MCP — </span>
            {result.register.answer}
          </div>
        )}

        {/* Uncertainties */}
        {result?.uncertainties && result.uncertainties.length > 0 && (
          <div
            className={`rounded-xl border px-4 py-3 text-xs ${
              dark ? "border-[#2a2a2a] bg-[#161616] text-[#d4d4d4]" : "border-neutral-200 bg-neutral-50 text-neutral-700"
            }`}
          >
            <div className="mb-1.5 font-semibold">Points d&apos;attention</div>
            <ul className="list-disc space-y-1 pl-4">
              {result.uncertainties.map((u, idx) => (
                <li key={idx} className="leading-relaxed">{u}</li>
              ))}
            </ul>
          </div>
        )}

        {/* shadcn AI Element: Human-in-the-Loop Confirmation */}
        {draft && (
          <Confirmation
            draft={draft}
            state={item.ticketResolved ? item.ticketResolved : "approval-requested"}
            busy={decidingTicketId === msgId}
            dark={dark}
            onApprove={() => onTicketDecision(msgId, true)}
            onReject={() => onTicketDecision(msgId, false)}
          />
        )}

        {/* Structured MCP History Table */}
        {history && history.length > 0 && (
          <div className={`overflow-x-auto rounded-xl border ${dark ? "border-[#333333]" : "border-neutral-200"}`}>
            <table className="w-full border-collapse text-left text-[13px]">
              <thead className={dark ? "bg-[#1a1a1a] text-[#a3a3a3]" : "bg-neutral-50 text-neutral-600"}>
                <tr className={`border-b ${dark ? "border-[#333333]" : "border-neutral-200"}`}>
                  <th className="px-3.5 py-2.5 text-xs font-semibold">Référence</th>
                  <th className="px-3.5 py-2.5 text-xs font-semibold">Date</th>
                  <th className="px-3.5 py-2.5 text-xs font-semibold">Intervention</th>
                </tr>
              </thead>
              <tbody className={`divide-y ${dark ? "divide-[#2c2c2c]" : "divide-neutral-200"}`}>
                {history.map((row, idx) => (
                  <tr key={idx} className={dark ? "hover:bg-[#262626]/60" : "hover:bg-neutral-50"}>
                    <td className="whitespace-nowrap px-3.5 py-2.5 font-mono font-medium">{row.ticket_id}</td>
                    <td className="whitespace-nowrap px-3.5 py-2.5 font-mono text-xs text-[#8e8e8e]">{row.date}</td>
                    <td className="px-3.5 py-2.5 leading-relaxed">{row.note}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {/* Structured MCP Open Tickets Table */}
        {tickets && tickets.length > 0 && (
          <div className={`overflow-x-auto rounded-xl border ${dark ? "border-[#333333]" : "border-neutral-200"}`}>
            <table className="w-full border-collapse text-left text-[13px]">
              <thead className={dark ? "bg-[#1a1a1a] text-[#a3a3a3]" : "bg-neutral-50 text-neutral-600"}>
                <tr className={`border-b ${dark ? "border-[#333333]" : "border-neutral-200"}`}>
                  <th className="px-3.5 py-2.5 text-xs font-semibold">Ticket</th>
                  <th className="px-3.5 py-2.5 text-xs font-semibold">Objet</th>
                  <th className="px-3.5 py-2.5 text-xs font-semibold">Description</th>
                </tr>
              </thead>
              <tbody className={`divide-y ${dark ? "divide-[#2c2c2c]" : "divide-neutral-200"}`}>
                {tickets.map((row, idx) => (
                  <tr key={idx} className={dark ? "hover:bg-[#262626]/60" : "hover:bg-neutral-50"}>
                    <td className="whitespace-nowrap px-3.5 py-2.5 font-mono font-medium">{row.ticket_id}</td>
                    <td className="px-3.5 py-2.5 font-medium">{row.title}</td>
                    <td className="px-3.5 py-2.5 text-[#a3a3a3] leading-relaxed">{row.description || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {/* shadcn AI Element: Collapsible Sources + Verbatim Quote */}
        <Sources
          citations={citations}
          quote={result?.support?.quote}
          dark={dark}
          onSelect={onOpenCitation}
        />

        {/* Minimal Action Bar: Copy */}
        <div className="flex items-center gap-2 pt-0.5 text-xs text-[#8e8e8e]">
          <ActionBarPrimitive.Root className="flex items-center">
            <ActionBarPrimitive.Copy
              onClick={() => {
                setCopied(true);
                window.setTimeout(() => setCopied(false), 1600);
              }}
              className={`inline-flex items-center gap-1 rounded-md px-2 py-1 transition ${
                dark ? "hover:bg-[#222222] hover:text-white" : "hover:bg-neutral-100 hover:text-neutral-900"
              }`}
            >
              {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
              {copied ? "Copié" : "Copier"}
            </ActionBarPrimitive.Copy>
          </ActionBarPrimitive.Root>
        </div>
      </div>
    </MessagePrimitive.Root>
  );
}

/**
 * Écran d'accueil affiché par `ThreadPrimitive.Empty` lorsque la conversation ne contient aucun message,
 * proposant des questions rapides adaptées au périmètre RBAC de l'opérateur.
 */
function WelcomeEmpty() {
  const { actor, dark, onQuickPrompt } = useThreadUI();
  const prompts = buildRolePrompts(actor);

  return (
    <div className="mx-auto flex max-w-2xl flex-col items-center justify-center px-2 pt-12 pb-8 text-center sm:px-4 sm:pt-20">
      <h2 className="text-xl font-semibold tracking-tight sm:text-2xl">
        Comment puis-je vous aider ?
      </h2>
      <p className="mt-2 text-xs text-[#8e8e8e] sm:text-sm">
        SIMANDOC · Manuels techniques, analyse photo, dictée vocale et tickets MCP
      </p>

      {/* shadcn AI Element: Suggestions */}
      <Suggestions items={prompts} dark={dark} onSelect={onQuickPrompt} />
    </div>
  );
}

/**
 * Composant principal du fil de discussion et du composeur multimodal SIMANDOC.
 *
 * Gère notamment :
 * - L'import d'images par bouton, collage presse-papiers (`handlePaste`) ou glisser-déposer (`handleDrop`)
 *   avec garde-fou de taille à 5 Mo.
 * - La dictée vocale via l'API navigateur `MediaRecorder` (`audio/webm` ou repli `audio/mp4` pour Safari/iOS),
 *   convertie en base64 puis transmise à `POST /api/voice`.
 * - L'affichage live du composant `Reasoning` tant que `isRunning` est vrai pendant le streaming SSE.
 *
 * @returns Arbre `ThreadPrimitive.Root` complet avec viewport, bouton de retour en bas et composeur.
 */
export function AssistantThread() {
  const {
    items,
    actor,
    providers,
    prefs,
    onChangeProvider,
    onNewChat,
    dark,
    isRunning,
    thinkingSteps,
    thinkingStartedAt,
    voiceEnabled,
    pendingImage,
    setPendingImage,
    onVoiceRecorded,
    transcribing,
  } = useThreadUI();

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  // Références de l'enregistreur vocal MediaRecorder et de ses morceaux binaires audio
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const [recording, setRecording] = useState(false);
  const [dragging, setDragging] = useState(false);

  /** Valide le type MIME image et la taille max (5 Mo) avant encodage en Data URL base64. */
  const handleFile = async (file: File | undefined) => {
    if (!file || !file.type.startsWith("image/")) return;
    if (file.size > 5 * 1024 * 1024) return;
    const dataUrl = await fileToDataUrl(file);
    setPendingImage({ dataUrl, name: file.name });
  };

  /** Déclenché lors de la sélection d'une photo via `<input type="file">`. */
  const handleFileChange = async (e: ChangeEvent<HTMLInputElement>) => {
    await handleFile(e.target.files?.[0]);
    // Réinitialise l'input pour autoriser la re-sélection ultérieure du même fichier
    e.target.value = "";
  };

  /** Permet de coller directement une capture d'écran (Ctrl+V) dans le composeur. */
  const handlePaste = async (e: ClipboardEvent) => {
    const imgItem = Array.from(e.clipboardData.items).find((i) => i.type.startsWith("image/"));
    if (imgItem) {
      const file = imgItem.getAsFile();
      if (file) await handleFile(file);
    }
  };

  /** Permet de glisser-déposer une photo d'équipement/voyant n'importe où sur le fil de discussion. */
  const handleDrop = async (e: DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) await handleFile(file);
  };

  /**
   * Démarre ou arrête l'enregistrement vocal asynchrone (`MediaRecorder`).
   * À l'arrêt, libère immédiatement la piste micro, concatène les chunks en Blob puis envoie
   * le contenu base64 brut (sans préfixe Data URL) à `onVoiceRecorded` (`POST /api/voice`).
   */
  const toggleRecording = async () => {
    if (recording && recorderRef.current) {
      recorderRef.current.stop();
      setRecording(false);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      // Sélectionne le conteneur supporté par le navigateur (`webm` sur Chrome/Firefox, `mp4` sur Safari/iOS)
      const mimeType = MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : "audio/mp4";
      const recorder = new MediaRecorder(stream, { mimeType });
      chunksRef.current = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunksRef.current.push(ev.data);
      };
      recorder.onstop = async () => {
        // Libère le microphone matériel dès la fin de la dictée (indicateur navigateur éteint)
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunksRef.current, { type: mimeType });
        const reader = new FileReader();
        reader.onload = async () => {
          const res = String(reader.result || "");
          // Retire le préfixe `data:audio/...;base64,` pour n'envoyer que la charge utile base64 au backend
          const b64 = res.includes(",") ? res.split(",")[1] : res;
          if (b64) await onVoiceRecorded(b64, mimeType);
        };
        reader.readAsDataURL(blob);
      };
      recorderRef.current = recorder;
      recorder.start();
      setRecording(true);
    } catch {
      setRecording(false);
    }
  };

  return (
    <ThreadPrimitive.Root
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
      className="relative flex min-h-0 flex-1 flex-col"
    >
      {dragging && (
        <div className="pointer-events-none absolute inset-4 z-30 flex items-center justify-center rounded-2xl border border-dashed border-[#525252] bg-black/40">
          <span className="text-sm font-medium text-white">Déposez votre image ici</span>
        </div>
      )}

      {/* Messages viewport */}
      <ThreadPrimitive.Viewport className="flex-1 overflow-y-auto px-3 pt-2 pb-6 sm:px-4">
        <ThreadPrimitive.Empty>
          <WelcomeEmpty />
        </ThreadPrimitive.Empty>

        <ThreadPrimitive.Messages
          components={{
            UserMessage,
            AssistantMessage,
          }}
        />

        {/* Live streaming shadcn Reasoning block */}
        {isRunning && (
          <div className="mx-auto w-full max-w-3xl py-4">
            <Reasoning
              isStreaming
              startedAt={thinkingStartedAt}
              steps={thinkingSteps}
              dark={dark}
            />
          </div>
        )}
      </ThreadPrimitive.Viewport>

      {/* Scroll to bottom */}
      <ThreadPrimitive.ScrollToBottom
        className={`absolute bottom-28 right-5 z-20 flex h-8 w-8 items-center justify-center rounded-full border shadow-md transition ${
          dark
            ? "border-[#383838] bg-[#2a2a2a] text-[#d4d4d4] hover:text-white"
            : "border-neutral-200 bg-white text-neutral-700 hover:text-neutral-900"
        }`}
      >
        <ArrowDown className="h-4 w-4" />
      </ThreadPrimitive.ScrollToBottom>

      {/* Clean shadcn PromptInput Composer */}
      <div className="px-3 pb-[max(1rem,env(safe-area-inset-bottom))] pt-2 sm:px-4 sm:pb-5">
        <div className="mx-auto max-w-3xl space-y-2">
          {pendingImage && (
            <div
              className={`inline-flex items-center gap-2 rounded-xl border p-1.5 pr-2.5 text-xs ${
                dark ? "border-[#3a3a3a] bg-[#2a2a2a] text-[#d4d4d4]" : "border-neutral-200 bg-neutral-100 text-neutral-700"
              }`}
            >
              <img
                src={pendingImage.dataUrl}
                alt={pendingImage.name}
                className="h-10 w-10 rounded-lg object-cover"
              />
              <span className="max-w-[180px] truncate">{pendingImage.name}</span>
              <button
                type="button"
                onClick={() => setPendingImage(null)}
                className="rounded p-0.5 text-[#8e8e8e] hover:text-white"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          <ComposerPrimitive.Root
            onPaste={handlePaste}
            className={`rounded-3xl border px-3.5 py-2.5 transition ${
              dark
                ? "border-[#3a3a3a] bg-[#2f2f2f] focus-within:border-[#525252]"
                : "border-neutral-300 bg-[#f4f4f5] focus-within:border-neutral-400"
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              onChange={handleFileChange}
              className="hidden"
            />

            <ComposerPrimitive.Input
              rows={1}
              placeholder={
                recording
                  ? "Enregistrement vocal en cours..."
                  : transcribing
                    ? "Transcription en cours..."
                    : "Message SIMANDOC..."
              }
              className={`max-h-40 min-h-[32px] w-full resize-none bg-transparent px-1 py-1 text-[15px] outline-none ${
                dark ? "text-[#ececec] placeholder-[#8e8e8e]" : "text-neutral-900 placeholder-neutral-500"
              }`}
            />

            <div className="mt-1.5 flex items-center justify-between gap-2">
              <div className="flex items-center gap-0.5">
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  title="Joindre une photo"
                  className={`flex h-8 w-8 items-center justify-center rounded-full transition ${
                    dark ? "text-[#9b9b9b] hover:bg-[#3a3a3a] hover:text-white" : "text-neutral-500 hover:bg-neutral-200 hover:text-neutral-900"
                  }`}
                >
                  <ImagePlus className="h-4 w-4" />
                </button>

                {voiceEnabled && (
                  <button
                    type="button"
                    onClick={toggleRecording}
                    disabled={isRunning || transcribing}
                    title={recording ? "Arrêter et transcrire" : "Message vocal"}
                    className={`flex h-8 w-8 items-center justify-center rounded-full transition ${
                      recording
                        ? "bg-white text-black"
                        : dark
                          ? "text-[#9b9b9b] hover:bg-[#3a3a3a] hover:text-white"
                          : "text-neutral-500 hover:bg-neutral-200 hover:text-neutral-900"
                    }`}
                  >
                    {transcribing ? (
                      <Loader2 className="h-4 w-4 animate-spin" />
                    ) : recording ? (
                      <Square className="h-3 w-3 fill-current" />
                    ) : (
                      <Mic className="h-4 w-4" />
                    )}
                  </button>
                )}

                <ModelSelector
                  providers={providers}
                  value={prefs.provider}
                  onChange={onChangeProvider}
                  dark={dark}
                />
              </div>

              <div className="flex items-center gap-1">
                <ContextMeter
                  items={items}
                  actor={actor}
                  prefs={prefs}
                  dark={dark}
                  onResetContext={onNewChat}
                />

                <ComposerPrimitive.Send
                  disabled={isRunning}
                  className={`flex h-8 w-8 items-center justify-center rounded-full transition disabled:cursor-not-allowed disabled:opacity-35 ${
                    dark
                      ? "bg-white text-black hover:bg-neutral-200"
                      : "bg-neutral-900 text-white hover:bg-neutral-700"
                  }`}
                >
                  {isRunning ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <ArrowUp className="h-4 w-4" />
                  )}
                </ComposerPrimitive.Send>
              </div>
            </div>
          </ComposerPrimitive.Root>
        </div>
      </div>
    </ThreadPrimitive.Root>
  );
}
