/**
 * @file components/ai-elements/tool.tsx
 * @description Panneau d'observabilité technique présentant la chaîne multi-agents et le profilage de latence (`ToolTrace`).
 *
 * Position dans l'architecture :
 * - Affiché à l'intérieur du volet « Détails » d'un message assistant (`AssistantMessage` dans `AssistantThread.tsx`).
 * - Exploite directement les métadonnées `agent_trace`, `timings` et `generation.model` produites par
 *   l'orchestrateur backend (`scripts/web_api.py`) afin de montrer exactement quels agents ont été mobilisés
 *   et combien de temps chaque étape (embeddings, Qdrant, reranking, MCP, LLM) a consommé.
 *
 * Composant parent : `AssistantMessage` (`components/AssistantThread.tsx`).
 *
 * Dépendances :
 * - `lucide-react` (`CheckCircle2Icon`, `ChevronDownIcon`, `ClockIcon`, `WrenchIcon`, `XCircleIcon`) : icônes de statut et latence.
 * - `react` (`useState`, `ReactNode`) : accordéon repliable.
 * - `../../lib/utils` (`cn`) : classes conditionnelles clair/sombre.
 * - `../../types` (`AgentStep`, `TimingComponent`) : types des traces et composants chronométrés.
 *
 * Moment d'intervention : révélé lorsque l'utilisateur (ou le jury) clique sur « Détails » au-dessus d'une réponse.
 */

// Icônes d'exécution d'outils, de succès/échec, d'horloge et de chevron d'accordéon
import {
  CheckCircle2Icon,
  ChevronDownIcon,
  ClockIcon,
  WrenchIcon,
  XCircleIcon,
} from "lucide-react";
// Hook d'état pour plier/déplier la carte de télémétrie
import { useState, type ReactNode } from "react";
// Utilitaire de composition de classes Tailwind
import { cn } from "../../lib/utils";
// Types décrivant les étapes multi-agents et la décomposition des temps d'exécution
import type { AgentStep, TimingComponent } from "../../types";

/**
 * Props du composant de télémétrie d'exécution `ToolTrace`.
 */
interface ToolTraceProps {
  /** Séquence ordonnée des agents invoqués (ex. `Orchestrator -> RAGAgent -> Verifier`). */
  agentTrace?: AgentStep[];
  /** Décomposition des durées par composant technique du pipeline. */
  components?: TimingComponent[];
  /** Latence totale de bout en bout en secondes. */
  totalS?: number;
  /** Statut final renvoyé par le backend (`ok`, `denied`, `error`, `mcp_error`). */
  status?: string;
  /** Nom effectif du modèle LLM ayant produit la réponse (affiché en monospace). */
  model?: string;
  /** Ouvre automatiquement le panneau détaillé lors du montage. */
  defaultOpen?: boolean;
  /** Thème sombre ou clair. */
  dark: boolean;
  /** Contenu complémentaire optionnel rendu sous les barres de latence. */
  children?: ReactNode;
}

/**
 * Carte repliable résumant la trace multi-agents, le statut, le modèle utilisé et les barres
 * proportionnelles de latence de chaque composant du pipeline IA.
 *
 * Justification technique :
 * - Le calcul du dénominateur `denom` utilise `totalS` lorsqu'il est fourni, ou se rabat sur
 *   le maximum des composants (avec plancher `0.001` s) afin d'éviter toute division par zéro.
 *
 * @param props - Trace d'agents, mesures de latence, statut, modèle et thème.
 * @returns Carte de télémétrie ou `null` si aucune donnée de trace n'est disponible.
 */
export function ToolTrace({
  agentTrace = [],
  components = [],
  totalS,
  status,
  model,
  defaultOpen = false,
  dark,
  children,
}: ToolTraceProps) {
  const [open, setOpen] = useState(defaultOpen);

  // Détermine si le badge de statut doit signaler un échec ou un refus RBAC
  const isError = status === "error" || status === "mcp_error" || status === "denied";
  // Formate la chaîne d'agents exécutés en un chemin lisible séparé par des flèches
  const label =
    agentTrace.length > 0
      ? agentTrace.map((s) => s.agent).join(" → ")
      : "Exécution SIMANDOC";

  if (components.length === 0 && agentTrace.length === 0 && !children) {
    return null;
  }

  return (
    <div
      className={cn(
        "overflow-hidden rounded-xl border text-xs",
        dark ? "border-[#303030] bg-[#1a1a1a]" : "border-neutral-200 bg-neutral-50/70",
      )}
    >
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className={cn(
          "flex w-full items-center justify-between gap-2 px-3.5 py-2 text-left transition",
          dark ? "hover:bg-[#222222]" : "hover:bg-neutral-100/80",
        )}
      >
        <div className="flex min-w-0 items-center gap-2">
          <WrenchIcon className="h-3.5 w-3.5 shrink-0 text-[#8e8e8e]" />
          <span className={cn("truncate font-medium", dark ? "text-[#d4d4d4]" : "text-neutral-800")}>
            {label}
          </span>
          {isError ? (
            <span
              className={cn(
                "inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-medium",
                dark ? "bg-[#2c2c2c] text-[#d4d4d4]" : "bg-neutral-200 text-neutral-700",
              )}
            >
              <XCircleIcon className="h-3 w-3" /> {status === "denied" ? "Refusé" : "Erreur"}
            </span>
          ) : (
            <span
              className={cn(
                "inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-medium",
                dark ? "bg-[#2c2c2c] text-[#d4d4d4]" : "bg-neutral-200 text-neutral-700",
              )}
            >
              <CheckCircle2Icon className="h-3 w-3" /> Terminé
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-2.5 text-[#8e8e8e]">
          {model && <span className="hidden font-mono text-[11px] sm:inline">{model}</span>}
          {typeof totalS === "number" && (
            <span className="inline-flex items-center gap-1 font-mono text-[11px]">
              <ClockIcon className="h-3 w-3" />
              {totalS.toFixed(2)} s
            </span>
          )}
          <ChevronDownIcon
            className={cn("h-3.5 w-3.5 transition-transform duration-150", open && "rotate-180")}
          />
        </div>
      </button>

      {open && (
        <div
          className={cn(
            "space-y-2 border-t px-3.5 py-3",
            dark ? "border-[#2a2a2a]" : "border-neutral-200",
          )}
        >
          {components.length > 0 && (
            <div className="space-y-2">
              {components.map((c, idx) => {
                // Calcule la part relative de chaque étape dans le temps total (bornée à 100 % et mini 2 % pour la visibilité)
                const denom =
                  totalS && totalS > 0
                    ? totalS
                    : Math.max(...components.map((x) => x.duration_s), 0.001);
                const pct = Math.min(100, Math.round((c.duration_s / denom) * 100));
                return (
                  <div key={idx} className="space-y-1">
                    <div className="flex items-center justify-between gap-3 text-[11px]">
                      <span className={dark ? "text-[#c4c4c4]" : "text-neutral-700"}>{c.component}</span>
                      <span className="shrink-0 font-mono text-[#8e8e8e]">
                        {c.duration_s.toFixed(3)} s ({pct}%)
                      </span>
                    </div>
                    <div className={cn("h-1 w-full overflow-hidden rounded-full", dark ? "bg-[#2a2a2a]" : "bg-neutral-200")}>
                      <div
                        className={cn("h-full rounded-full", dark ? "bg-[#d4d4d4]" : "bg-neutral-800")}
                        style={{ width: `${Math.max(2, pct)}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
          {children}
        </div>
      )}
    </div>
  );
}
