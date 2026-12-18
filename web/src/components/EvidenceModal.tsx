/**
 * @file components/EvidenceModal.tsx
 * @description Modale de vérification visuelle des preuves documentaires (pages PDF et figures extraites).
 *
 * Position dans l'architecture :
 * - Garantit la traçabilité anti-hallucination du pipeline RAG SIMANDOC (Étape 7) : chaque citation
 *   cliquée dans le chat (`Sources`) ou pendant l'appel vidéo (`VideoCallModal`) ouvre l'image source
 *   exacte du manuel constructeur ainsi que l'extrait textuel indexé.
 * - S'appuie sur `citationImageUrl` (`api.ts`) pour authentifier le chargement de l'image auprès de
 *   `scripts/web_api.py` (qui re-vérifie le périmètre RBAC avant de renvoyer le rendu PNG).
 *
 * Composant parent : `App.tsx` (alimenté par l'état `activeCitation`, déclenché par `AssistantThread` ou `VideoCallModal`).
 *
 * Dépendances :
 * - `lucide-react` (`X`) : icône de fermeture de la modale.
 * - `../types` (`Citation`) : structure de la citation sélectionnée.
 * - `../api` (`citationImageUrl`) : construction de l'URL authentifiée avec le paramètre `?sid=`.
 *
 * Moment d'intervention : dès que l'opérateur clique sur un badge de source vérifiée (`[1] SIMATIC_S7_1200F p.42`).
 */

// Icône de fermeture de la fenêtre modale
import { X } from "lucide-react";
// Type décrivant les métadonnées d'une citation (document, page, extrait, URL image)
import type { Citation } from "../types";
// Helper ajoutant le jeton de session (`?sid=...`) pour le contrôle d'accès RBAC sur les images PDF
import { citationImageUrl } from "../api";

/**
 * Props de la modale d'inspection de preuve documentaire `EvidenceModal`.
 */
interface EvidenceModalProps {
  /** Citation active à afficher, ou `null` lorsque la modale est fermée. */
  citation: Citation | null;
  /** Identifiant de session transmis au serveur pour vérifier le droit d'accès RBAC au manuel. */
  sessionId: string;
  /** Callback de fermeture (clic sur l'arrière-plan ou le bouton X). */
  onClose: () => void;
}

/**
 * Fenêtre modale plein écran affichant la page/figure PDF d'origine et son extrait indexé.
 *
 * Justification technique :
 * - Le `z-[60]` place cette modale au-dessus de `VideoCallModal` (`z-50`), permettant ainsi
 *   de consulter une preuve technique pendant un appel vidéo sans raccrocher.
 * - Le clic sur le fond semi-transparent ferme la modale, tandis que `e.stopPropagation()` sur
 *   le panneau interne empêche une fermeture accidentelle lors de la sélection de texte.
 *
 * @param props - Citation sélectionnée, session courante et gestionnaire de fermeture.
 * @returns Rendu modal ou `null` si aucune citation n'est active.
 */
export function EvidenceModal({ citation, sessionId, onClose }: EvidenceModalProps) {
  if (!citation) return null;

  // Ajoute le jeton `sid` en query string car la balise <img> ne peut pas porter d'en-tête Bearer
  const imgSrc = citationImageUrl(citation.image_url, sessionId);

  return (
    <div
      className="fixed inset-0 z-[60] flex items-center justify-center bg-black/75 p-4"
      onClick={onClose}
    >
      <div
        className="flex max-h-[90vh] w-full max-w-4xl flex-col overflow-hidden rounded-2xl border border-[#333333] bg-[#1a1a1a] text-[#ececec] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-[#2e2e2e] px-5 py-3">
          <div className="flex items-center gap-2.5 min-w-0 font-mono text-xs">
            <span className="truncate font-medium text-white">{citation.document_id}</span>
            <span className="text-[#8e8e8e]">Page {citation.page}</span>
            <span className="hidden text-[#737373] sm:inline">({citation.element_id})</span>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-[#9b9b9b] hover:bg-[#2a2a2a] hover:text-white"
            aria-label="Fermer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto p-5">
          <div className="flex justify-center rounded-xl bg-[#111111] p-3">
            <img
              src={imgSrc}
              alt={`${citation.document_id} page ${citation.page}`}
              className="max-h-[64vh] rounded object-contain"
            />
          </div>

          {citation.excerpt && (
            <div className="rounded-xl border border-[#2e2e2e] bg-[#212121] p-4">
              <div className="mb-1.5 text-[11px] font-medium text-[#9b9b9b]">Extrait indexé</div>
              <p className="whitespace-pre-wrap text-xs leading-relaxed text-[#d4d4d4]">
                {citation.excerpt}
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
