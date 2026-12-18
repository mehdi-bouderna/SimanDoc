/**
 * @file components/ai-elements/model-selector.tsx
 * @description Menu déroulant de sélection dynamique du modèle LLM (Cloud vs Local / Fine-tuné).
 *
 * Position dans l'architecture :
 * - Intégré directement dans le composeur de messages (`AssistantThread.tsx`) pour permettre à
 *   l'utilisateur (ou au jury de soutenance) de basculer à la volée entre les modèles Cloud
 *   (Groq Qwen, Azure GPT-4.1-mini, GPT-OSS) et les modèles locaux Ollama (incluant le modèle
 *   fine-tuné MaintiDoc FT).
 * - La valeur choisie met à jour `prefs.provider` dans `App.tsx`, qui est envoyé au backend
 *   `scripts/web_api.py` à chaque appel `POST /api/chat/stream`.
 *
 * Composant parent : `AssistantThread` (`components/AssistantThread.tsx`).
 *
 * Dépendances :
 * - `lucide-react` (`CheckIcon`, `ChevronDownIcon`) : indicateur de sélection et flèche de menu.
 * - `react` (`useEffect`, `useRef`, `useState`) : gestion de l'ouverture et fermeture au clic extérieur.
 * - `../../lib/utils` (`cn`) : classes conditionnelles clair/sombre.
 * - `../../types` (`ProviderOption`) : métadonnées de disponibilité et d'hébergement (`cloud`/`local`).
 *
 * Moment d'intervention : accessible en permanence dans le composeur avant d'envoyer une question.
 */

// Icônes de confirmation de sélection et de chevron pivotant
import { CheckIcon, ChevronDownIcon } from "lucide-react";
// Hooks React pour l'état du menu déroulant et la détection de clic hors-zone
import { useEffect, useRef, useState } from "react";
// Utilitaire de composition de classes CSS
import { cn } from "../../lib/utils";
// Type décrivant un fournisseur LLM déclaré par `/api/login` et `/api/me`
import type { ProviderOption } from "../../types";

/**
 * Props du sélecteur de modèles `ModelSelector`.
 */
interface ModelSelectorProps {
  /** Catalogue des fournisseurs LLM renvoyé par le backend avec leur état `available`. */
  providers: ProviderOption[];
  /** Identifiant du fournisseur actuellement sélectionné (`prefs.provider`). */
  value: string;
  /** Callback mettant à jour le fournisseur choisi dans l'état global `App.tsx`. */
  onChange: (id: string) => void;
  /** Palette sombre ou claire. */
  dark: boolean;
}

/**
 * Libellés courts affichés sur le bouton pilule du composeur pour garder l'interface compacte
 * sur mobile et bureau tout en conservant le nom complet dans la liste déroulante.
 */
const SHORT_NAMES: Record<string, string> = {
  groq_qwen: "Qwen3.8-27B",
  azure: "GPT-4.1-mini",
  groq: "GPT-OSS 20B",
  ollama: "Qwen3.5 Local",
  ollama_finetuned: "MaintiDoc FT",
};

/**
 * Sélecteur pop-up de modèle IA distinguant visuellement l'exécution `Cloud` et `Local`.
 *
 * Étapes clés :
 * 1. Résout le libellé compact du modèle actif depuis `SHORT_NAMES` (ou `current.label` en secours).
 * 2. Ouvre le menu vers le haut (`bottom-10`) car le composant est ancré en bas de l'écran dans le composeur.
 * 3. Désactive automatiquement tout fournisseur indisponible (`!p.available`, ex. clé API absente ou Ollama arrêté).
 *
 * @param props - Liste des modèles, sélection courante, callback de changement et thème.
 * @returns Bouton déclencheur et menu déroulant des modèles disponibles.
 */
export function ModelSelector({ providers, value, onChange, dark }: ModelSelectorProps) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement | null>(null);

  // Ferme automatiquement le menu lorsqu'un clic survient en dehors du conteneur `rootRef`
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

  const current = providers.find((p) => p.id === value);
  const shortLabel = SHORT_NAMES[value] || current?.label || value;

  return (
    <div ref={rootRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className={cn(
          "inline-flex h-8 items-center gap-1.5 rounded-full px-2.5 text-xs font-medium transition",
          dark
            ? "text-[#c4c4c4] hover:bg-[#3a3a3a] hover:text-white"
            : "text-neutral-600 hover:bg-neutral-200 hover:text-neutral-950",
        )}
      >
        <span className="max-w-[120px] truncate">{shortLabel}</span>
        <ChevronDownIcon className={cn("h-3.5 w-3.5 opacity-70 transition-transform", open && "rotate-180")} />
      </button>

      {open && (
        <div
          className={cn(
            "absolute bottom-10 left-0 z-40 w-72 overflow-hidden rounded-xl border p-1 shadow-2xl",
            dark ? "border-[#2e2e2e] bg-[#161616] text-[#ececec]" : "border-neutral-200 bg-white text-neutral-900",
          )}
        >
          <div className="px-2.5 py-1.5 text-[11px] font-medium text-[#8e8e8e]">Modèle</div>
          {providers.map((p) => {
            const selected = p.id === value;
            return (
              <button
                key={p.id}
                type="button"
                disabled={!p.available}
                onClick={() => {
                  onChange(p.id);
                  setOpen(false);
                }}
                className={cn(
                  "flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-left text-xs transition disabled:cursor-not-allowed disabled:opacity-35",
                  selected
                    ? dark
                      ? "bg-[#262626] text-white font-medium"
                      : "bg-neutral-100 text-neutral-950 font-medium"
                    : dark
                      ? "text-[#c4c4c4] hover:bg-[#202020] hover:text-white"
                      : "text-neutral-700 hover:bg-neutral-50 hover:text-neutral-950",
                )}
              >
                <div className="min-w-0">
                  <div className="truncate">{p.label}</div>
                </div>
                <div className="flex shrink-0 items-center gap-1.5">
                  <span
                    className={cn(
                      "rounded px-1.5 py-0.5 font-mono text-[10px]",
                      dark ? "bg-[#2a2a2a] text-[#a1a1aa]" : "bg-neutral-100 text-neutral-500",
                    )}
                  >
                    {p.cloud ? "Cloud" : "Local"}
                  </span>
                  {selected && <CheckIcon className="h-3.5 w-3.5" />}
                </div>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
