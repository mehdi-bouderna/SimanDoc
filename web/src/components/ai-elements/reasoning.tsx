/**
 * @file components/ai-elements/reasoning.tsx
 * @description Panneau repliable affichant en temps réel (puis en relecture) les étapes de raisonnement de l'orchestrateur IA.
 *
 * Position dans l'architecture :
 * - Connecté au flux Server-Sent Events (`POST /api/chat/stream` dans `api.ts`) via les états
 *   `isRunning`, `thinkingSteps` et `thinkingStartedAt` gérés par `App.tsx`.
 * - S'utilise dans deux modes complémentaires au sein d'`AssistantThread.tsx` :
 *   1. Mode streaming live (`isStreaming={true}`) : ouvert automatiquement avec chronomètre temps réel
 *      et point pulsant sur la dernière étape reçue du backend.
 *   2. Mode archivé (`isStreaming={false}`) : affiché sous le bouton « Détails » d'un message terminé
 *      avec la durée totale mesurée côté serveur.
 *
 * Composants parents : `AssistantThread` (streaming actif) et `AssistantMessage` (relecture dans « Détails »).
 *
 * Dépendances :
 * - `lucide-react` (`CheckCircle2Icon`, `CheckIcon`, `ChevronRightIcon`, `Loader2Icon`) : états visuels des jalons.
 * - `react` (`useEffect`, `useState`, `ReactNode`) : chronomètre live 100 ms et ouverture/fermeture.
 * - `../../lib/utils` (`cn`) : classes conditionnelles clair/sombre et effet shimmer (`ai-shimmer`).
 *
 * Moment d'intervention : dès qu'une question est soumise jusqu'à réception de la réponse finale, puis à la demande.
 */

// Icônes d'état : spinner en cours, coche terminée, chevron d'accordéon
import { CheckCircle2Icon, CheckIcon, ChevronRightIcon, Loader2Icon } from "lucide-react";
// Hooks React pour le chronomètre temps réel et la gestion de l'état repliable
import { useEffect, useState, type ReactNode } from "react";
// Utilitaire de fusion de classes CSS
import { cn } from "../../lib/utils";

/**
 * Props du composant de visualisation du raisonnement `Reasoning`.
 */
interface ReasoningProps {
  /** `true` pendant la réception active du flux SSE, `false` pour un message déjà terminé. */
  isStreaming?: boolean;
  /** Durée totale finale en secondes (provenant de `result.timings.total_s` en mode archivé). */
  duration?: number | null;
  /** Timestamp `Date.now()` de démarrage de la requête (utilisé pour le chronomètre live). */
  startedAt?: number | null;
  /** Force l'état initial ouvert/fermé (ex. `defaultOpen` dans le panneau Détails). */
  defaultOpen?: boolean;
  /** Liste ordonnée des libellés d'étapes reçus via les événements SSE `{"type": "step"}`. */
  steps?: string[];
  /** Palette sombre ou claire. */
  dark: boolean;
  /** Contenu additionnel optionnel rendu à la fin de la liste des étapes. */
  children?: ReactNode;
}

/**
 * Affiche la progression transparente du pipeline multi-agents (routage, recherche vectorielle,
 * reranking, vérification RBAC, génération LLM) pour réduire la latence perçue et rendre l'IA explicable.
 *
 * @param props - État de streaming, chronométrage, liste d'étapes et thème.
 * @returns Accordéon animé avec chronomètre et liste d'étapes cochées/en cours.
 */
export function Reasoning({
  isStreaming = false,
  duration,
  startedAt,
  defaultOpen,
  steps = [],
  dark,
  children,
}: ReasoningProps) {
  const [open, setOpen] = useState(defaultOpen ?? isStreaming);
  // Compteur de secondes écoulées rafraîchi toutes les 100 ms pendant le streaming SSE
  const [liveSeconds, setLiveSeconds] = useState(0);

  // Auto-ouverture pendant la réflexion live, puis repli par défaut à la fin si `defaultOpen` n'est pas imposé
  useEffect(() => {
    if (isStreaming) {
      setOpen(true);
    } else if (defaultOpen === undefined) {
      setOpen(false);
    }
  }, [isStreaming, defaultOpen]);

  // Chronomètre haute réactivité (10 Hz) synchronisé sur `startedAt` et nettoyé automatiquement à la fin du flux
  useEffect(() => {
    if (!isStreaming || !startedAt) return;
    setLiveSeconds((Date.now() - startedAt) / 1000);
    const id = window.setInterval(() => {
      setLiveSeconds((Date.now() - startedAt) / 1000);
    }, 100);
    return () => window.clearInterval(id);
  }, [isStreaming, startedAt]);

  const displaySeconds = isStreaming ? liveSeconds : duration;
  const title = isStreaming
    ? "Réflexion..."
    : typeof displaySeconds === "number"
      ? `Réflexion · ${displaySeconds.toFixed(2)} s`
      : "Réflexion";

  return (
    <div>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className={cn(
          "inline-flex items-center gap-1.5 text-xs font-medium transition",
          dark ? "text-[#a1a1aa] hover:text-white" : "text-neutral-500 hover:text-neutral-950",
        )}
      >
        {isStreaming ? (
          <Loader2Icon className="h-3.5 w-3.5 animate-spin" />
        ) : (
          <CheckCircle2Icon className="h-3.5 w-3.5" />
        )}
        <span className={cn(isStreaming && dark && "ai-shimmer text-[#a1a1aa]")}>{title}</span>
        {isStreaming && typeof displaySeconds === "number" && (
          <span className="font-mono text-[11px] opacity-70">{displaySeconds.toFixed(1)} s</span>
        )}
        <ChevronRightIcon
          className={cn("h-3.5 w-3.5 transition-transform duration-150", open && "rotate-90")}
        />
      </button>

      {open && (
        <div
          className={cn(
            "mt-2 space-y-1.5 border-l pl-3.5 py-0.5 text-xs",
            dark ? "border-[#2a2a2a] text-[#a1a1aa]" : "border-neutral-200 text-neutral-600",
          )}
        >
          {steps.map((step, idx) => {
            // Pendant le streaming, seule la dernière étape reçue est considérée en cours d'exécution
            const active = isStreaming && idx === steps.length - 1;
            return (
              <div
                key={`${idx}-${step}`}
                className={cn(
                  "flex items-center gap-2",
                  active && (dark ? "text-white font-medium" : "text-neutral-950 font-medium"),
                )}
              >
                {active ? (
                  <span className="flex h-3.5 w-3.5 shrink-0 items-center justify-center">
                    <span className={cn("h-1.5 w-1.5 rounded-full animate-pulse", dark ? "bg-white" : "bg-neutral-900")} />
                  </span>
                ) : (
                  <CheckIcon className="h-3 w-3 shrink-0 opacity-60" />
                )}
                <span className="leading-relaxed">{step}</span>
              </div>
            );
          })}
          {children}
        </div>
      )}
    </div>
  );
}
