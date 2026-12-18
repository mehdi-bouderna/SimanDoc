/**
 * @file components/Sidebar.tsx
 * @description Barre latérale de navigation, d'historique, de paramétrage hybride RAG et de transparence RBAC.
 *
 * Position dans l'architecture :
 * - Panneau latéral fixe sur grand écran (`lg:static`) et tiroir coulissant sur mobile/tablette,
 *   piloté par `App.tsx` (états `sidebarOpen`, `conversations`, `prefs`, `dark`).
 * - Relie l'interface aux endpoints d'historique (`GET /api/conversations`, `DELETE /api/conversations/:id`),
 *   de réinitialisation (`POST /api/new-chat`), de déconnexion (`POST /api/logout`) et au registre MCP (`TicketsModal`).
 *
 * Composant parent : `App.tsx`.
 *
 * Dépendances :
 * - `lucide-react` : jeu d'icônes vectorielles cohérentes (navigation, thème, réglages RAG, suppression).
 * - `react` (`useState`) : gestion des sections repliables « Moteurs RAG » et « Périmètre ».
 * - `../types` (`Actor`, `AppConfig`, `ConversationSummary`, `Preferences`) : contrats métier.
 *
 * Principales fonctionnalités :
 * - Lancement d'un nouveau chat et ouverture de la modale « Tickets & registre MCP ».
 * - Historique persistant des conversations (sélection, mise en évidence de l'active, suppression au survol).
 * - Bascule dynamique Cloud vs Local pour chacun des trois moteurs RAG (BGE-M3, CLIP, Reranker).
 * - Visualisation transparente du périmètre RBAC (manuels PDF et équipements MCP autorisés pour le rôle connecté).
 * - Bascule mode sombre / mode clair et déconnexion de la session.
 *
 * Moment d'intervention : présent en permanence dès que l'utilisateur est authentifié.
 */

// Icônes vectorielles pour la navigation, le thème, les accordéons et la gestion des conversations
import {
  ChevronDown,
  ChevronRight,
  ClipboardList,
  LogOut,
  MessageSquare,
  Moon,
  Plus,
  SlidersHorizontal,
  Sun,
  Trash2,
  X,
} from "lucide-react";
// État local pour déplier/replier les panneaux techniques (Moteurs RAG et Périmètre RBAC)
import { useState } from "react";
// Types métier de l'utilisateur, de la configuration serveur, des conversations et des préférences
import type { Actor, AppConfig, ConversationSummary, Preferences } from "../types";

/**
 * Props de la barre latérale `Sidebar`, toutes injectées et centralisées depuis `App.tsx`.
 */
interface SidebarProps {
  /** Profil utilisateur courant et droits RBAC. */
  actor: Actor;
  /** Capacités serveur (disponibilité Cloudflare/Roboflow). */
  config: AppConfig;
  /** Préférences actives des moteurs RAG et du LLM. */
  prefs: Preferences;
  /** Liste chronologique inverse des conversations persistées. */
  conversations: ConversationSummary[];
  /** Identifiant de la conversation en cours de consultation (ou `null` pour un nouveau chat). */
  activeConversationId: string | null;
  /** Charge les messages d'une conversation existante. */
  onSelectConversation: (convId: string) => void;
  /** Supprime une conversation de la base SQLite. */
  onDeleteConversation: (convId: string) => void;
  /** Ouvre la modale `TicketsModal` (registre MCP). */
  onOpenTickets: () => void;
  /** Met à jour les préférences RAG (`bge_provider`, `clip_provider`, `reranker_provider`). */
  onChangePrefs: (next: Preferences) => void;
  /** Démarre une nouvelle conversation vierge. */
  onNewChat: () => void;
  /** Déconnecte la session courante. */
  onLogout: () => void;
  /** Mode sombre actif. */
  dark: boolean;
  /** Bascule entre mode sombre et mode clair. */
  onToggleTheme: () => void;
  /** Visibilité du tiroir latéral sur écrans mobiles (`< lg`). */
  open: boolean;
  /** Ferme le tiroir mobile après sélection d'une action. */
  onClose: () => void;
}

/**
 * Interrupteur segmenté « Cloud / Local » utilisé pour choisir le moteur d'exécution de chaque brique RAG
 * (embeddings texte BGE-M3, embeddings image CLIP, reranker sémantique).
 *
 * Justification technique :
 * - Permet de démontrer l'architecture hybride SIMANDOC : rapidité sur PC modeste via Cloudflare/Roboflow
 *   ou souveraineté totale 100 % locale sans dépendance réseau.
 * - Désactive automatiquement l'option « Cloud » si la clé API correspondante n'est pas configurée côté serveur.
 */
function SegmentedSwitch({
  label,
  value,
  cloudValue,
  cloudAvailable,
  onChange,
  dark,
}: {
  label: string;
  value: string;
  cloudValue: string;
  cloudAvailable: boolean;
  onChange: (val: string) => void;
  dark: boolean;
}) {
  const isCloud = value === cloudValue;
  return (
    <div className="flex items-center justify-between gap-2 text-xs">
      <span className={dark ? "text-[#a3a3a3]" : "text-neutral-600"}>{label}</span>
      <div
        className={`inline-flex rounded-lg p-0.5 text-[11px] ${
          dark ? "bg-[#262626]" : "bg-neutral-200/80"
        }`}
      >
        <button
          type="button"
          disabled={!cloudAvailable}
          onClick={() => onChange(cloudValue)}
          className={`rounded-md px-2 py-0.5 transition ${
            isCloud
              ? dark
                ? "bg-[#383838] text-white font-medium"
                : "bg-white text-neutral-900 font-medium shadow-2xs"
              : dark
                ? "text-[#8e8e8e] hover:text-white disabled:opacity-30"
                : "text-neutral-500 hover:text-neutral-900 disabled:opacity-30"
          }`}
        >
          Cloud
        </button>
        <button
          type="button"
          onClick={() => onChange("local")}
          className={`rounded-md px-2 py-0.5 transition ${
            !isCloud
              ? dark
                ? "bg-[#383838] text-white font-medium"
                : "bg-white text-neutral-900 font-medium shadow-2xs"
              : dark
                ? "text-[#8e8e8e] hover:text-white"
                : "text-neutral-500 hover:text-neutral-900"
          }`}
        >
          Local
        </button>
      </div>
    </div>
  );
}

/**
 * Barre latérale principale de SIMANDOC regroupant l'historique des chats, la configuration
 * Cloud/Local du pipeline RAG, l'inspection du périmètre RBAC et les contrôles de compte.
 *
 * @param props - État de session, liste des conversations, préférences RAG et callbacks parentaux.
 * @returns Tiroir responsive (mobile) / colonne latérale fixe (desktop).
 */
export function Sidebar({
  actor,
  config,
  prefs,
  conversations,
  activeConversationId,
  onSelectConversation,
  onDeleteConversation,
  onOpenTickets,
  onChangePrefs,
  onNewChat,
  onLogout,
  dark,
  onToggleTheme,
  open,
  onClose,
}: SidebarProps) {
  // Accordéon des moteurs RAG (replié par défaut pour garder une interface épurée)
  const [showSettings, setShowSettings] = useState(false);
  // Accordéon du périmètre RBAC (manuels PDF et équipements MCP autorisés)
  const [showScope, setShowScope] = useState(false);

  return (
    <>
      {/* Voile d'arrière-plan cliquable sur mobile pour refermer le tiroir */}
      {open && (
        <div
          className="fixed inset-0 z-30 bg-black/50 lg:hidden"
          onClick={onClose}
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-64 flex-col border-r transition-transform duration-150 lg:static lg:translate-x-0 ${
          open ? "translate-x-0" : "-translate-x-full"
        } ${
          dark
            ? "border-[#2e2e2e] bg-[#171717] text-[#ececec]"
            : "border-neutral-200 bg-[#f9fafb] text-neutral-900"
        }`}
      >
        {/* Top bar */}
        <div className="flex items-center justify-between px-4 py-3.5">
          <span className="text-sm font-semibold tracking-tight">SIMANDOC</span>
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={onToggleTheme}
              title={dark ? "Mode clair" : "Mode sombre"}
              className={`rounded-lg p-1.5 transition ${
                dark ? "text-[#9b9b9b] hover:bg-[#262626] hover:text-white" : "text-neutral-500 hover:bg-neutral-200/70 hover:text-neutral-900"
              }`}
            >
              {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg p-1.5 text-[#9b9b9b] hover:bg-[#262626] lg:hidden"
              aria-label="Fermer"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Primary actions: New chat + Tickets */}
        <div className="space-y-1.5 px-3 pb-3">
          <button
            type="button"
            onClick={() => {
              onNewChat();
              onClose();
            }}
            className={`flex w-full items-center gap-2 rounded-xl border px-3 py-2 text-sm font-medium transition ${
              dark
                ? "border-[#333333] bg-[#212121] text-white hover:bg-[#2a2a2a]"
                : "border-neutral-200 bg-white text-neutral-800 hover:bg-neutral-100"
            }`}
          >
            <Plus className="h-4 w-4" />
            Nouveau chat
          </button>

          <button
            type="button"
            onClick={() => {
              onOpenTickets();
              onClose();
            }}
            className={`flex w-full items-center gap-2 rounded-xl px-3 py-1.5 text-xs font-medium transition ${
              dark
                ? "text-[#b4b4b4] hover:bg-[#242424] hover:text-white"
                : "text-neutral-600 hover:bg-neutral-200/60 hover:text-neutral-900"
            }`}
          >
            <ClipboardList className="h-3.5 w-3.5" />
            Tickets &amp; registre MCP
          </button>
        </div>

        {/* Scrollable body: Chat History + Collapsible RAG/Scope */}
        <div className="flex-1 space-y-4 overflow-y-auto px-3 py-1">
          {/* Chat History list (DeepSeek style) */}
          <div>
            <div className={`mb-1.5 px-1 text-[11px] font-medium ${dark ? "text-[#737373]" : "text-neutral-500"}`}>
              Historique
            </div>
            {conversations.length === 0 ? (
              <p className="px-1 text-xs text-[#666666]">Aucune conversation enregistrée.</p>
            ) : (
              <ul className="space-y-0.5">
                {conversations.map((conv) => {
                  const active = conv.id === activeConversationId;
                  return (
                    <li key={conv.id} className="group relative flex items-center">
                      <button
                        type="button"
                        onClick={() => {
                          onSelectConversation(conv.id);
                          onClose();
                        }}
                        className={`flex w-full items-center gap-2 rounded-lg px-2.5 py-2 pr-8 text-left text-xs transition ${
                          active
                            ? dark
                              ? "bg-[#2a2a2a] text-white font-medium"
                              : "bg-neutral-200/80 text-neutral-900 font-medium"
                            : dark
                              ? "text-[#c4c4c4] hover:bg-[#222222] hover:text-white"
                              : "text-neutral-700 hover:bg-neutral-200/50"
                        }`}
                        title={conv.title}
                      >
                        <MessageSquare className="h-3.5 w-3.5 shrink-0 opacity-60" />
                        <span className="truncate">{conv.title}</span>
                      </button>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onDeleteConversation(conv.id);
                        }}
                        title="Supprimer"
                        className={`absolute right-1.5 rounded p-1 opacity-0 transition group-hover:opacity-100 ${
                          dark ? "text-[#8e8e8e] hover:bg-[#383838] hover:text-red-400" : "text-neutral-400 hover:bg-neutral-200 hover:text-red-600"
                        }`}
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>

          {/* Collapsible RAG engines */}
          <div className={`border-t pt-3 ${dark ? "border-[#262626]" : "border-neutral-200"}`}>
            <button
              type="button"
              onClick={() => setShowSettings((v) => !v)}
              className={`flex w-full items-center justify-between px-1 py-1 text-xs font-medium ${
                dark ? "text-[#9b9b9b] hover:text-white" : "text-neutral-500 hover:text-neutral-900"
              }`}
            >
              <span className="inline-flex items-center gap-1.5">
                <SlidersHorizontal className="h-3.5 w-3.5" />
                Moteurs RAG
              </span>
              {showSettings ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
            </button>

            {showSettings && (
              <div className="mt-2 space-y-2.5 px-1">
                <SegmentedSwitch
                  label="BGE-M3"
                  value={prefs.bge_provider}
                  cloudValue="cloudflare"
                  cloudAvailable={config.retrieval.cloudflare}
                  onChange={(val) => onChangePrefs({ ...prefs, bge_provider: val })}
                  dark={dark}
                />
                <SegmentedSwitch
                  label="CLIP"
                  value={prefs.clip_provider}
                  cloudValue="roboflow"
                  cloudAvailable={config.retrieval.roboflow}
                  onChange={(val) => onChangePrefs({ ...prefs, clip_provider: val })}
                  dark={dark}
                />
                <SegmentedSwitch
                  label="Reranker"
                  value={prefs.reranker_provider}
                  cloudValue="cloudflare"
                  cloudAvailable={config.retrieval.cloudflare}
                  onChange={(val) => onChangePrefs({ ...prefs, reranker_provider: val })}
                  dark={dark}
                />
              </div>
            )}
          </div>

          {/* Collapsible RBAC Scope */}
          <div>
            <button
              type="button"
              onClick={() => setShowScope((v) => !v)}
              className={`flex w-full items-center justify-between px-1 py-1 text-xs font-medium ${
                dark ? "text-[#9b9b9b] hover:text-white" : "text-neutral-500 hover:text-neutral-900"
              }`}
            >
              <span>Périmètre ({actor.documents.length} manuels)</span>
              {showScope ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
            </button>

            {showScope && (
              <div className="mt-2 space-y-2 px-1">
                <ul className="space-y-1">
                  {actor.documents.map((doc) => (
                    <li
                      key={doc}
                      className={`truncate rounded-md px-2 py-1 font-mono text-[11px] ${
                        dark ? "bg-[#212121] text-[#d4d4d4]" : "bg-neutral-100 text-neutral-700"
                      }`}
                    >
                      {doc}
                    </li>
                  ))}
                </ul>
                {actor.equipments.length > 0 && (
                  <ul className="space-y-1">
                    {actor.equipments.map((eq) => (
                      <li
                        key={eq}
                        className={`truncate rounded-md px-2 py-1 font-mono text-[11px] ${
                          dark ? "bg-[#212121] text-[#9b9b9b]" : "bg-neutral-100 text-neutral-600"
                        }`}
                      >
                        MCP: {eq}
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Footer: account & links */}
        <div
          className={`space-y-2.5 border-t px-3 py-3 ${
            dark ? "border-[#2e2e2e]" : "border-neutral-200"
          }`}
        >
          <div className="flex items-center justify-between gap-2 px-1">
            <div className="min-w-0">
              <div className="truncate text-xs font-medium">{actor.name}</div>
              <div className="truncate text-[11px] text-[#8e8e8e]">{actor.role}</div>
            </div>
            <button
              type="button"
              onClick={onLogout}
              title="Déconnexion"
              className={`shrink-0 rounded-lg p-1.5 transition ${
                dark ? "text-[#9b9b9b] hover:bg-[#262626] hover:text-white" : "text-neutral-500 hover:bg-neutral-200 hover:text-neutral-900"
              }`}
            >
              <LogOut className="h-4 w-4" />
            </button>
          </div>

          <div className="flex items-center gap-3 px-1 text-[11px] text-[#737373]">
            <a href="http://localhost:8501" target="_blank" rel="noreferrer" className="hover:underline">
              Streamlit
            </a>
            <span>·</span>
            <a href="http://localhost:8002" target="_blank" rel="noreferrer" className="hover:underline">
              WhatsApp QR
            </a>
          </div>
        </div>
      </aside>
    </>
  );
}
