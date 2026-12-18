/**
 * @file components/ai-elements/sources.tsx
 * @description Bloc repliable présentant les sources documentaires vérifiées (citations RAG) et l'extrait verbatim.
 *
 * Position dans l'architecture :
 * - Rendu sous chaque réponse de l'assistant (`AssistantMessage` dans `AssistantThread.tsx`) lorsque
 *   le pipeline RAG a extrait des preuves depuis les manuels techniques autorisés par le RBAC.
 * - Chaque badge `[i] <document_id> p.<page>` appelle `onSelect(cit)`, ce qui ouvre `EvidenceModal`
 *   avec le rendu visuel de la page PDF/figure protégé par jeton de session (`?sid=...`).
 *
 * Composant parent : `AssistantMessage` (`components/AssistantThread.tsx`).
 *
 * Dépendances :
 * - `lucide-react` (`BookOpenIcon`, `ChevronDownIcon`, `FileTextIcon`) : icônes documentaires et d'accordéon.
 * - `react` (`useState`) : état ouvert/fermé de la section des sources.
 * - `../../lib/utils` (`cn`) : fusion conditionnelle des classes CSS.
 * - `../../types` (`Citation`) : structure d'une citation renvoyée par `scripts/web_api.py`.
 *
 * Moment d'intervention : affiché sous toute réponse contenant au moins une citation documentaire.
 */

// Icônes de bibliothèque documentaire, chevron repliable et fichier PDF
import { BookOpenIcon, ChevronDownIcon, FileTextIcon } from "lucide-react";
// État local pour déplier/replier la liste des sources vérifiées
import { useState } from "react";
// Utilitaire de concaténation de classes Tailwind
import { cn } from "../../lib/utils";
// Type d'une preuve documentaire (identifiant manuel, page, extrait, URL image protégée)
import type { Citation } from "../../types";

/**
 * Props du composant d'affichage des citations `Sources`.
 */
interface SourcesProps {
  /** Liste des citations vérifiées déjà filtrées côté serveur selon le périmètre RBAC de l'acteur. */
  citations: Citation[];
  /** Extrait verbatim principal (`result.support.quote`) mis en exergue pour justifier la réponse. */
  quote?: string | null;
  /** Thème sombre ou clair. */
  dark: boolean;
  /** Callback déclenché au clic sur une citation pour ouvrir la preuve dans `EvidenceModal`. */
  onSelect: (citation: Citation) => void;
}

/**
 * Section accordéon (ouverte par défaut) exposant la citation verbatim et les puces cliquables
 * vers les pages PDF/figures d'origine.
 *
 * Justification technique :
 * - Ouvre directement la preuve visuelle via `EvidenceModal` (qui passe le `sessionId` à `scripts/web_api.py`),
 *   assurant une double garantie : vérifiabilité humaine immédiate + respect strict du contrôle d'accès RBAC.
 *
 * @param props - Citations, extrait verbatim optionnel, thème et callback d'ouverture de preuve.
 * @returns Accordéon des sources ou `null` s'il n'y a aucune citation.
 */
export function Sources({ citations, quote, dark, onSelect }: SourcesProps) {
  // Ouvert par défaut pour mettre en valeur la traçabilité documentaire dès réception de la réponse
  const [open, setOpen] = useState(true);
  if (citations.length === 0) return null;

  return (
    <div className="pt-1">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className={cn(
          "inline-flex items-center gap-1.5 text-xs font-medium transition",
          dark ? "text-[#9b9b9b] hover:text-white" : "text-neutral-500 hover:text-neutral-900",
        )}
      >
        <BookOpenIcon className="h-3.5 w-3.5" />
        <span>
          {citations.length === 1
            ? "1 source vérifiée"
            : `${citations.length} sources vérifiées`}
        </span>
        <ChevronDownIcon
          className={cn("h-3.5 w-3.5 transition-transform duration-150", open && "rotate-180")}
        />
      </button>

      {open && (
        <div className="mt-2 space-y-2">
          {/* Extrait verbatim issu du manuel pour vérification rapide sans même ouvrir la modale */}
          {quote && (
            <blockquote
              className={cn(
                "border-l-2 pl-3 text-xs italic leading-relaxed",
                dark ? "border-[#525252] text-[#a3a3a3]" : "border-neutral-400 text-neutral-600",
              )}
            >
              « {quote} »
            </blockquote>
          )}

          {/* Badges numérotés cliquables ouvrant la page PDF ou figure originale dans EvidenceModal */}
          <div className="flex flex-wrap gap-1.5">
            {citations.map((cit, idx) => (
              <button
                key={cit.id}
                type="button"
                onClick={() => onSelect(cit)}
                className={cn(
                  "group inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-left font-mono text-xs transition",
                  dark
                    ? "border-[#333333] bg-[#1a1a1a] text-[#d4d4d4] hover:border-[#666666] hover:bg-[#242424] hover:text-white"
                    : "border-neutral-200 bg-neutral-50 text-neutral-700 hover:border-neutral-400 hover:bg-white hover:text-neutral-950",
                )}
              >
                <FileTextIcon className="h-3.5 w-3.5 shrink-0 text-[#8e8e8e] group-hover:text-current" />
                <span className="font-semibold">[{idx + 1}]</span>
                <span className="max-w-[180px] truncate">{cit.document_id}</span>
                <span className="rounded bg-black/20 px-1.5 py-0.5 text-[10px] text-[#9b9b9b]">
                  p.{cit.page}
                </span>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
