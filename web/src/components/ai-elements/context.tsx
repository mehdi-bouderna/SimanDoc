/**
 * @file components/ai-elements/context.tsx
 * @description Jauge circulaire de remplissage de la fenêtre contextuelle conversationnelle (`ContextMeter`).
 *
 * Position dans l'architecture :
 * - Logé dans la barre d'actions du composeur (`AssistantThread.tsx`) à côté du bouton d'envoi.
 * - Donne une observabilité immédiate sur la mémoire glissante conservée côté backend (`scripts/web_api.py`),
 *   le volume approximatif de tokens envoyés au LLM, le nombre de manuels RBAC autorisés et les moteurs RAG actifs
 *   (Cloudflare / Roboflow / Local).
 * - Permet de purger la mémoire active en un clic (« Nouveau contexte » -> `POST /api/new-chat`).
 *
 * Composant parent : `AssistantThread` (`components/AssistantThread.tsx`).
 *
 * Dépendances :
 * - `lucide-react` (`RotateCcwIcon`) : icône de réinitialisation du contexte.
 * - `react` (`useEffect`, `useRef`, `useState`) : gestion du popover et détection de clic extérieur.
 * - `../../lib/utils` (`cn`) : classes conditionnelles clair/sombre.
 * - `../../types` (`Actor`, `ChatItem`, `Preferences`) : état de la conversation et configuration RAG.
 *
 * Moment d'intervention : visible en permanence dans le composeur, mis à jour à chaque message ajouté.
 */

// Icône de réinitialisation de la fenêtre contextuelle
import { RotateCcwIcon } from "lucide-react";
// Hooks React pour l'ouverture du popover et la fermeture au clic extérieur
import { useEffect, useRef, useState } from "react";
// Utilitaire de fusion de classes CSS Tailwind
import { cn } from "../../lib/utils";
// Types métier pour estimer le contexte et afficher le résumé RBAC/RAG
import type { Actor, ChatItem, Preferences } from "../../types";

/**
 * Props de la jauge de contexte `ContextMeter`.
 */
interface ContextMeterProps {
  /** Liste complète des messages de la conversation active. */
  items: ChatItem[];
  /** Profil utilisateur (utilisé pour afficher le nombre de manuels autorisés). */
  actor: Actor;
  /** Préférences RAG courantes (BGE-M3, CLIP, Reranker Cloud vs Local). */
  prefs: Preferences;
  /** Mode sombre ou clair. */
  dark: boolean;
  /** Callback réinitialisant le contexte conversationnel (`handleNewChat`). */
  onResetContext: () => void;
}

/**
 * Taille maximale de la fenêtre glissante de messages conservée en mémoire côté serveur
 * (alignée sur la troncature historique appliquée par l'orchestrateur dans `scripts/web_api.py`).
 */
const MAX_CONTEXT_MESSAGES = 14;

/**
 * Indicateur circulaire SVG + panneau popover détaillant la saturation de la fenêtre de contexte.
 *
 * Étapes clés :
 * 1. Calcule le taux de remplissage (`ratio` entre 0 et 1) sur les `MAX_CONTEXT_MESSAGES` derniers messages.
 * 2. Estime le nombre de tokens via l'heuristique standard (~4 caractères par token).
 * 3. Traduit `ratio` en `strokeDashoffset` sur un cercle SVG orienté à -90° (départ en haut, 12h).
 * 4. Ferme automatiquement le popover lors d'un clic hors du composant (`mousedown` global).
 *
 * @param props - Messages, acteur, préférences RAG, thème et action de réinitialisation.
 * @returns Bouton jauge circulaire + popover interactif.
 */
export function ContextMeter({ items, actor, prefs, dark, onResetContext }: ContextMeterProps) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement | null>(null);

  // Écouteur global léger pour fermer le popover dès que l'utilisateur clique ailleurs dans le document
  useEffect(() => {
    if (!open) return;
    const onDocClick = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, [open]);

  // Nombre de messages effectivement retenus dans la fenêtre glissante et pourcentage d'occupation
  const msgCount = Math.min(items.length, MAX_CONTEXT_MESSAGES);
  const ratio = Math.min(1, msgCount / MAX_CONTEXT_MESSAGES);
  // Estimation rapide du budget tokens sur la fenêtre active (~4 caractères = 1 token BPE en français/anglais)
  const estTokens = Math.round(
    items.slice(-MAX_CONTEXT_MESSAGES).reduce((acc, m) => acc + (m.text?.length || 0) / 4, 0),
  );
  const pct = Math.round(ratio * 100);

  // Géométrie de l'anneau de progression SVG : circonférence C = 2*pi*r et décalage de tracé proportionnel
  const radius = 6;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference * (1 - ratio);

  return (
    <div ref={rootRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        title={`Contexte actif : ${pct}% (${items.length} messages)`}
        className={cn(
          "inline-flex h-8 items-center gap-1.5 rounded-full px-2 text-xs transition",
          dark
            ? "text-[#a1a1aa] hover:bg-[#3a3a3a] hover:text-white"
            : "text-neutral-500 hover:bg-neutral-200 hover:text-neutral-950",
        )}
      >
        <svg className="h-4 w-4 -rotate-90" viewBox="0 0 16 16" aria-hidden="true">
          <circle
            cx="8"
            cy="8"
            r={radius}
            fill="none"
            stroke="currentColor"
            strokeOpacity="0.22"
            strokeWidth="2"
          />
          <circle
            cx="8"
            cy="8"
            r={radius}
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={dashOffset}
          />
        </svg>
        <span className="hidden font-mono text-[11px] sm:inline">{pct}%</span>
      </button>

      {open && (
        <div
          className={cn(
            "absolute bottom-10 right-0 z-40 w-64 rounded-xl border p-3.5 text-xs shadow-2xl",
            dark ? "border-[#2e2e2e] bg-[#161616] text-[#ececec]" : "border-neutral-200 bg-white text-neutral-900",
          )}
        >
          <div className="flex items-center justify-between">
            <span className="font-medium">Contexte de session</span>
            <span className="font-mono text-[11px] text-[#8e8e8e]">{pct}%</span>
          </div>

          <div className={cn("mt-2 h-1.5 w-full overflow-hidden rounded-full", dark ? "bg-[#2a2a2a]" : "bg-neutral-200")}>
            <div
              className={cn("h-full rounded-full transition-all", dark ? "bg-white" : "bg-neutral-900")}
              style={{ width: `${Math.max(4, pct)}%` }}
            />
          </div>

          <div className="mt-3 space-y-1.5 text-[11px] text-[#9b9b9b]">
            <div className="flex justify-between">
              <span>Messages en mémoire</span>
              <span className="font-mono text-current">{msgCount} / {MAX_CONTEXT_MESSAGES}</span>
            </div>
            <div className="flex justify-between">
              <span>Tokens estimés</span>
              <span className="font-mono text-current">~{estTokens}</span>
            </div>
            <div className="flex justify-between">
              <span>Manuels autorisés</span>
              <span className="font-mono text-current">{actor.documents.length}</span>
            </div>
            <div className="flex justify-between">
              <span>RAG (BGE · CLIP · Rerank)</span>
              <span className="font-mono text-current">
                {prefs.bge_provider === "cloudflare" ? "CF" : "Loc"} · {prefs.clip_provider === "roboflow" ? "RF" : "Loc"} · {prefs.reranker_provider === "cloudflare" ? "CF" : "Loc"}
              </span>
            </div>
          </div>

          {items.length > 0 && (
            <button
              type="button"
              onClick={() => {
                setOpen(false);
                onResetContext();
              }}
              className={cn(
                "mt-3 flex w-full items-center justify-center gap-1.5 rounded-lg border py-1.5 text-[11px] font-medium transition",
                dark
                  ? "border-[#303030] text-[#d4d4d4] hover:bg-[#242424] hover:text-white"
                  : "border-neutral-200 text-neutral-700 hover:bg-neutral-100",
              )}
            >
              <RotateCcwIcon className="h-3 w-3" />
              Nouveau contexte
            </button>
          )}
        </div>
      )}
    </div>
  );
}
