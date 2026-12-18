/**
 * @file components/TicketsModal.tsx
 * @description Modale de consultation directe du registre de maintenance MCP (tickets ouverts et historique d'interventions).
 *
 * Position dans l'architecture :
 * - Ouverte depuis la barre latérale (`Sidebar` -> bouton « Tickets & registre MCP ») via l'état `ticketsOpen` dans `App.tsx`.
 * - Interroge directement `GET /api/tickets` dans `scripts/web_api.py` (via `fetchTickets` dans `api.ts`),
 *   qui lui-même communique avec le serveur MCP et applique le filtrage RBAC selon les équipements autorisés de l'utilisateur.
 * - Permet de vérifier instantanément (notamment en soutenance) qu'un ticket approuvé en HITL dans le chat
 *   ou en appel vidéo a bien été persisté dans le registre MCP.
 *
 * Composant parent : `App.tsx`.
 *
 * Dépendances :
 * - `lucide-react` (`Loader2`, `RefreshCw`, `X`) : icônes de chargement, rafraîchissement manuel et fermeture.
 * - `react` (`useCallback`, `useEffect`, `useState`) : gestion des onglets, du chargement et des erreurs.
 * - `../api` (`fetchTickets`) : appel REST authentifié vers `GET /api/tickets`.
 * - `../types` (`HistoryRow`, `TicketRow`) : structure des lignes du registre MCP.
 *
 * Moment d'intervention : à la demande depuis la barre latérale pour consulter ou actualiser l'état du registre MCP.
 */

// Icônes de chargement, rafraîchissement manuel et fermeture de la fenêtre
import { Loader2, RefreshCw, X } from "lucide-react";
// Hooks React pour le cycle de chargement et la commutation d'onglets
import { useCallback, useEffect, useState } from "react";
// Client HTTP authentifié vers `GET /api/tickets` (`scripts/web_api.py`)
import { fetchTickets } from "../api";
// Types décrivant les enregistrements d'interventions et de tickets MCP
import type { HistoryRow, TicketRow } from "../types";

/**
 * Props de la modale du registre MCP `TicketsModal`.
 */
interface TicketsModalProps {
  /** Jeton de session Bearer transmis pour appliquer le filtrage RBAC côté serveur. */
  sessionId: string;
  /** Thème sombre ou clair. */
  dark: boolean;
  /** Callback de fermeture de la modale. */
  onClose: () => void;
}

/**
 * Fenêtre modale à deux onglets (« Tickets ouverts » / « Interventions ») synchronisée avec le serveur MCP.
 *
 * Étapes clés :
 * 1. Au montage, appelle `load()` qui interroge `GET /api/tickets`.
 * 2. Respecte le drapeau RBAC `can_read` renvoyé par le backend (affiche un refus propre si le rôle n'a pas accès en lecture).
 * 3. Expose un bouton « Actualiser » permettant de recharger les données après création d'un ticket HITL.
 *
 * @param props - Session active, thème et gestionnaire de fermeture.
 * @returns Modale interactive listant les tickets ouverts et l'historique de maintenance.
 */
export function TicketsModal({ sessionId, dark, onClose }: TicketsModalProps) {
  // Onglet actif : tickets ouverts ou historique des interventions passées
  const [tab, setTab] = useState<"tickets" | "history">("tickets");
  const [loading, setLoading] = useState(true);
  // Contrôle d'accès RBAC en lecture retourné par le backend
  const [canRead, setCanRead] = useState(true);
  const [tickets, setTickets] = useState<TicketRow[]>([]);
  const [history, setHistory] = useState<HistoryRow[]>([]);
  const [error, setError] = useState<string | null>(null);

  /**
   * Charge (ou recharge manuellement) les tickets et l'historique autorisés depuis `GET /api/tickets`.
   */
  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchTickets(sessionId);
      setCanRead(data.can_read);
      setTickets(data.tickets);
      setHistory(data.history);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Impossible de charger les tickets.");
    } finally {
      setLoading(false);
    }
  }, [sessionId]);

  // Chargement initial dès l'ouverture de la modale
  useEffect(() => {
    load();
  }, [load]);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
      onClick={onClose}
    >
      <div
        className={`flex max-h-[85vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl border shadow-2xl ${
          dark
            ? "border-[#333333] bg-[#1a1a1a] text-[#ececec]"
            : "border-neutral-200 bg-white text-neutral-900"
        }`}
        onClick={(e) => e.stopPropagation()}
      >
        {/* En-tête : titre, sélecteur d'onglets avec compteurs et actions (actualiser / fermer) */}
        <div
          className={`flex flex-wrap items-center justify-between gap-2 border-b px-4 py-3 sm:px-5 sm:py-3.5 ${
            dark ? "border-[#2e2e2e]" : "border-neutral-200"
          }`}
        >
          <div className="flex flex-wrap items-center gap-2 sm:gap-4">
            <h2 className="text-sm font-semibold">Registre MCP</h2>
            <div className={`inline-flex rounded-lg p-0.5 text-xs ${dark ? "bg-[#262626]" : "bg-neutral-100"}`}>
              <button
                type="button"
                onClick={() => setTab("tickets")}
                className={`rounded-md px-3 py-1 transition ${
                  tab === "tickets"
                    ? dark
                      ? "bg-[#383838] text-white font-medium"
                      : "bg-white text-neutral-900 font-medium shadow-2xs"
                    : "text-[#8e8e8e]"
                }`}
              >
                Tickets ouverts ({tickets.length})
              </button>
              <button
                type="button"
                onClick={() => setTab("history")}
                className={`rounded-md px-3 py-1 transition ${
                  tab === "history"
                    ? dark
                      ? "bg-[#383838] text-white font-medium"
                      : "bg-white text-neutral-900 font-medium shadow-2xs"
                    : "text-[#8e8e8e]"
                }`}
              >
                Interventions ({history.length})
              </button>
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={load}
              disabled={loading}
              title="Actualiser"
              className={`rounded-lg p-1.5 transition ${
                dark ? "text-[#9b9b9b] hover:bg-[#2a2a2a] hover:text-white" : "text-neutral-500 hover:bg-neutral-100"
              }`}
            >
              <RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} />
            </button>
            <button
              type="button"
              onClick={onClose}
              className={`rounded-lg p-1.5 transition ${
                dark ? "text-[#9b9b9b] hover:bg-[#2a2a2a] hover:text-white" : "text-neutral-500 hover:bg-neutral-100"
              }`}
              aria-label="Fermer"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Corps scrollable : gère les 4 états (chargement, erreur, refus RBAC, tableaux MCP) */}
        <div className="flex-1 overflow-y-auto p-5">
          {loading ? (
            <div className="flex items-center justify-center gap-2 py-12 text-xs text-[#8e8e8e]">
              <Loader2 className="h-4 w-4 animate-spin" />
              Chargement du registre MCP...
            </div>
          ) : error ? (
            <div className="rounded-xl border border-red-500/30 bg-red-500/10 p-4 text-xs text-red-300">
              {error}
            </div>
          ) : !canRead ? (
            <div className="py-10 text-center text-xs text-[#8e8e8e]">
              Votre rôle ne dispose pas d&apos;accès en lecture au registre MCP.
            </div>
          ) : tab === "tickets" ? (
            tickets.length === 0 ? (
              <div className="py-10 text-center text-xs text-[#8e8e8e]">
                Aucun ticket ouvert pour vos équipements autorisés.
              </div>
            ) : (
              <div className={`overflow-x-auto rounded-xl border ${dark ? "border-[#303030]" : "border-neutral-200"}`}>
                <table className="w-full border-collapse text-left text-[13px]">
                  <thead className={dark ? "bg-[#222222] text-[#a3a3a3]" : "bg-neutral-50 text-neutral-600"}>
                    <tr className={`border-b ${dark ? "border-[#303030]" : "border-neutral-200"}`}>
                      <th className="px-3.5 py-2.5 text-xs font-semibold">Équipement</th>
                      <th className="px-3.5 py-2.5 text-xs font-semibold">Ticket</th>
                      <th className="px-3.5 py-2.5 text-xs font-semibold">Objet</th>
                      <th className="px-3.5 py-2.5 text-xs font-semibold">Description</th>
                    </tr>
                  </thead>
                  <tbody className={`divide-y ${dark ? "divide-[#2c2c2c]" : "divide-neutral-200"}`}>
                    {tickets.map((row, idx) => (
                      <tr key={idx}>
                        <td className="whitespace-nowrap px-3.5 py-2.5 font-mono text-xs">{row.equipment_id}</td>
                        <td className="whitespace-nowrap px-3.5 py-2.5 font-mono text-xs text-[#9b9b9b]">{row.ticket_id}</td>
                        <td className="px-3.5 py-2.5 font-medium">{row.title}</td>
                        <td className="px-3.5 py-2.5 text-[#9b9b9b]">{row.description || "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )
          ) : history.length === 0 ? (
            <div className="py-10 text-center text-xs text-[#8e8e8e]">
              Aucune intervention enregistrée pour vos équipements autorisés.
            </div>
          ) : (
            <div className={`overflow-x-auto rounded-xl border ${dark ? "border-[#303030]" : "border-neutral-200"}`}>
              <table className="w-full border-collapse text-left text-[13px]">
                <thead className={dark ? "bg-[#222222] text-[#a3a3a3]" : "bg-neutral-50 text-neutral-600"}>
                  <tr className={`border-b ${dark ? "border-[#303030]" : "border-neutral-200"}`}>
                    <th className="px-3.5 py-2.5 text-xs font-semibold">Équipement</th>
                    <th className="px-3.5 py-2.5 text-xs font-semibold">Référence</th>
                    <th className="px-3.5 py-2.5 text-xs font-semibold">Date</th>
                    <th className="px-3.5 py-2.5 text-xs font-semibold">Intervention</th>
                  </tr>
                </thead>
                <tbody className={`divide-y ${dark ? "divide-[#2c2c2c]" : "divide-neutral-200"}`}>
                  {history.map((row, idx) => (
                    <tr key={idx}>
                      <td className="whitespace-nowrap px-3.5 py-2.5 font-mono text-xs">{row.equipment_id}</td>
                      <td className="whitespace-nowrap px-3.5 py-2.5 font-mono text-xs">{row.ticket_id}</td>
                      <td className="whitespace-nowrap px-3.5 py-2.5 font-mono text-xs text-[#8e8e8e]">{row.date}</td>
                      <td className="px-3.5 py-2.5">{row.note}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
