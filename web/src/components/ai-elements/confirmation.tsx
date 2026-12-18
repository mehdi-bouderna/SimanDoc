/**
 * @file components/ai-elements/confirmation.tsx
 * @description Carte de validation humaine Human-in-the-Loop (HITL) pour la création de tickets MCP.
 *
 * Position dans l'architecture :
 * - Brique critique de sécurité de l'interface web SIMANDOC (Étape 7) : lorsqu'un utilisateur
 *   demande l'ouverture d'un ticket de maintenance, le backend (`scripts/web_api.py`) interrompt
 *   l'exécution avant toute écriture dans le registre MCP et renvoie un `ticket_draft`.
 * - Ce composant affiche le brouillon structuré (`equipment_id`, `title`, `description`) et exige
 *   un clic explicite sur « Approuver » ou « Refuser », qui déclenche `POST /api/ticket/decision`.
 *
 * Composant parent : `AssistantMessage` (`components/AssistantThread.tsx`).
 *
 * Dépendances :
 * - `lucide-react` (`CheckIcon`, `Loader2Icon`, `WrenchIcon`, `XIcon`) : icônes d'état et de maintenance.
 * - `../../lib/utils` (`cn`) : composition de classes CSS adaptatives clair/sombre.
 * - `../../types` (`TicketDraft`) : contrat de données du brouillon de ticket.
 *
 * Principales fonctionnalités :
 * - Évite la répétition visuelle lorsque `description` est identique à `title`.
 * - Gère trois états explicites : en attente (`approval-requested`), approuvé (`approved`), refusé (`refused`).
 * - Verrouille les boutons pendant l'appel réseau (`busy`) pour prévenir toute double soumission.
 *
 * Moment d'intervention : dès qu'une réponse du chat retourne `type === "ticket_draft"`.
 */

// Icônes vectorielles pour l'action de maintenance, le spinner de validation et les badges de décision
import { CheckIcon, Loader2Icon, WrenchIcon, XIcon } from "lucide-react";
// Utilitaire de composition conditionnelle de classes Tailwind
import { cn } from "../../lib/utils";
// Structure du brouillon de ticket proposé par l'agent MCP avant écriture
import type { TicketDraft } from "../../types";

/**
 * Props du composant de validation humaine `Confirmation`.
 */
interface ConfirmationProps {
  /** Brouillon de ticket généré par le pipeline IA avant persistance MCP. */
  draft: TicketDraft;
  /** État courant du workflow HITL (en attente de décision ou déjà tranché). */
  state: "approval-requested" | "approved" | "refused";
  /** Indique qu'une requête `POST /api/ticket/decision` est en cours pour ce message. */
  busy?: boolean;
  /** Thème sombre (`true`) ou clair (`false`). */
  dark: boolean;
  /** Callback exécuté lorsque l'opérateur approuve l'écriture effective du ticket MCP. */
  onApprove: () => void;
  /** Callback exécuté lorsque l'opérateur refuse et annule la création du ticket. */
  onReject: () => void;
}

/**
 * Affiche la demande d'approbation humaine (HITL) intégrée directement dans le fil de conversation.
 *
 * Justification technique :
 * - Matérialise le principe de gouvernance IA « aucune action d'écriture sans validation humaine »
 *   exigé en environnement industriel (GMAO / registre de maintenance MCP).
 * - Une fois la décision prise, les boutons sont remplacés par un badge figé (« Approuvé » ou « Refusé »)
 *   qui reste fidèlement restauré lors du rechargement de l'historique SQLite.
 *
 * @param props - Brouillon de ticket, état HITL, indicateur d'activité réseau et callbacks de décision.
 * @returns Carte interactive de confirmation ou badge récapitulatif figé.
 */
export function Confirmation({
  draft,
  state,
  busy = false,
  dark,
  onApprove,
  onReject,
}: ConfirmationProps) {
  // Déduplique le titre et la description pour éviter un affichage redondant quand l'agent génère les deux à l'identique
  const subtitle =
    draft.description && draft.description !== draft.title && draft.description !== `${draft.title}.`
      ? `${draft.title} — ${draft.description}`
      : draft.title;

  return (
    <div
      className={cn(
        "flex flex-col gap-3 rounded-2xl border px-4 py-3.5 sm:flex-row sm:items-center sm:justify-between",
        dark ? "border-[#2a2a2a] bg-[#141414]" : "border-neutral-200 bg-white",
      )}
    >
      <div className="flex min-w-0 items-start gap-3">
        <WrenchIcon
          className={cn("mt-0.5 h-4 w-4 shrink-0", dark ? "text-[#a1a1aa]" : "text-neutral-500")}
        />
        <div className="min-w-0 space-y-0.5">
          <div className={cn("text-sm font-semibold leading-snug", dark ? "text-white" : "text-neutral-950")}>
            Créer le ticket {draft.equipment_id} ?
          </div>
          <p className={cn("text-xs leading-relaxed", dark ? "text-[#a1a1aa]" : "text-neutral-600")}>
            {subtitle}
          </p>
        </div>
      </div>

      {/* Transition d'état HITL : boutons d'action tant qu'aucune décision n'est prise, sinon badge figé */}
      {state === "approval-requested" ? (
        <div className="flex shrink-0 items-center justify-end gap-2">
          <button
            type="button"
            disabled={busy}
            onClick={onReject}
            className={cn(
              "rounded-full border px-4 py-1.5 text-xs font-medium transition disabled:opacity-50",
              dark
                ? "border-[#333333] bg-transparent text-white hover:bg-[#222222]"
                : "border-neutral-300 bg-white text-neutral-900 hover:bg-neutral-100",
            )}
          >
            Refuser
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={onApprove}
            className={cn(
              "inline-flex items-center gap-1.5 rounded-full px-4 py-1.5 text-xs font-medium transition disabled:opacity-50",
              dark
                ? "bg-white text-black hover:bg-neutral-200"
                : "bg-neutral-950 text-white hover:bg-neutral-800",
            )}
          >
            {busy && <Loader2Icon className="h-3.5 w-3.5 animate-spin" />}
            Approuver
          </button>
        </div>
      ) : (
        <div
          className={cn(
            "inline-flex shrink-0 items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium",
            dark
              ? "border-[#2e2e2e] bg-[#1e1e1e] text-[#d4d4d4]"
              : "border-neutral-200 bg-neutral-100 text-neutral-700",
          )}
        >
          {state === "approved" ? (
            <>
              <CheckIcon className="h-3.5 w-3.5" />
              Approuvé
            </>
          ) : (
            <>
              <XIcon className="h-3.5 w-3.5" />
              Refusé
            </>
          )}
        </div>
      )}
    </div>
  );
}
