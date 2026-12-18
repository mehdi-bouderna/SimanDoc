/**
 * @file components/ai-elements/suggestion.tsx
 * @description Composant UI « AI Element » affichant des suggestions de questions contextuelles cliquables.
 *
 * Position dans l'architecture :
 * - Inspiré des briques shadcn/ui AI Elements pour l'interface SIMANDOC (Étape 7).
 * - Affiché sur l'écran d'accueil vide (`WelcomeEmpty` dans `AssistantThread.tsx`) avec des questions
 *   générées dynamiquement selon le périmètre RBAC de l'utilisateur connecté (manuels et équipements autorisés).
 * - Un clic déclenche directement `onQuickPrompt` -> `dispatchQuestion` -> `POST /api/chat/stream`.
 *
 * Composant parent : `WelcomeEmpty` (`components/AssistantThread.tsx`).
 *
 * Dépendances :
 * - `../../lib/utils` (`cn`) : fusion conditionnelle des classes Tailwind clair/sombre.
 *
 * Moment d'intervention : à l'ouverture d'une nouvelle conversation sans message.
 */

// Utilitaire de concaténation conditionnelle des classes Tailwind
import { cn } from "../../lib/utils";

/**
 * Props du composant de pilules de suggestions `Suggestions`.
 */
interface SuggestionsProps {
  /** Liste des questions pré-formulées autorisées pour le rôle courant. */
  items: string[];
  /** Active la palette sombre ou claire. */
  dark: boolean;
  /** Callback exécuté au clic pour envoyer immédiatement la question sélectionnée. */
  onSelect: (suggestion: string) => void;
}

/**
 * Affiche une grille centrée de boutons pilules permettant de démarrer rapidement un diagnostic
 * ou une requête MCP sans avoir à saisir manuellement la première question.
 *
 * @param props - Liste de suggestions, thème actif et gestionnaire de sélection.
 * @returns Liste de boutons interactifs ou `null` si aucune suggestion n'est disponible.
 */
export function Suggestions({ items, dark, onSelect }: SuggestionsProps) {
  if (items.length === 0) return null;

  return (
    <div className="mt-6 flex w-full flex-wrap justify-center gap-2 sm:mt-8">
      {items.map((prompt) => (
        <button
          key={prompt}
          type="button"
          onClick={() => onSelect(prompt)}
          className={cn(
            "max-w-full rounded-full border px-3.5 py-2 text-left text-xs transition sm:text-[13px]",
            dark
              ? "border-[#333333] bg-[#262626]/70 text-[#d4d4d4] hover:border-[#555555] hover:bg-[#2c2c2c] hover:text-white"
              : "border-neutral-200 bg-neutral-50 text-neutral-700 hover:border-neutral-400 hover:bg-white hover:text-neutral-950",
          )}
        >
          <span className="line-clamp-1">{prompt}</span>
        </button>
      ))}
    </div>
  );
}
