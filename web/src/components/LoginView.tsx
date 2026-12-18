/**
 * @file components/LoginView.tsx
 * @description Écran d'authentification par clé d'accès RBAC de l'interface web SIMANDOC (Étape 7).
 *
 * Position dans l'architecture :
 * - Affiché par `App.tsx` tant qu'aucune session valide n'est active (`!sessionId || !actor || !config`).
 * - Soumet la clé d'accès saisie au callback `onLogin`, qui appelle `POST /api/login` dans `scripts/web_api.py`
 *   pour déterminer le rôle métier de l'opérateur et ses droits sur les manuels PDF / équipements MCP.
 *
 * Composant parent : `App.tsx`.
 *
 * Dépendances :
 * - `react` (`useState`, `FormEvent`) : gestion contrôlée du champ mot de passe et du masquage.
 * - `lucide-react` (`Eye`, `EyeOff`, `Loader2`) : icônes de visibilité de clé et d'indicateur de chargement.
 *
 * Principales fonctionnalités :
 * - Champ masqué par défaut avec bascule afficher/masquer pour saisir la clé MaintiDoc.
 * - Affichage clair des erreurs d'authentification renvoyées par le backend.
 * - Liens rapides vers les interfaces complémentaires du projet (Streamlit et passerelle WhatsApp QR).
 *
 * Moment d'intervention : premier écran rencontré avant authentification ou après expiration/déconnexion.
 */

// Hooks React pour l'état local du formulaire et le typage de l'événement de soumission
import { useState, type FormEvent } from "react";
// Icônes vectorielles minimalistes (bascule visibilité clé et spinner de chargement)
import { Eye, EyeOff, Loader2 } from "lucide-react";

/**
 * Props attendues par la vue de connexion `LoginView`.
 */
interface LoginViewProps {
  /** Callback asynchrone déclenchant `POST /api/login` dans `App.tsx`. */
  onLogin: (key: string) => Promise<void>;
  /** Message d'erreur éventuel (clé invalide, serveur injoignable). */
  error: string | null;
  /** Indique qu'une tentative d'authentification est en cours (désactive le bouton). */
  loading: boolean;
}

/**
 * Formulaire de connexion SIMANDOC par clé d'accès personnelle.
 *
 * @param props - Gestionnaire de connexion, état de chargement et message d'erreur.
 * @returns Écran centré contenant le formulaire et les liens vers les autres canaux (Streamlit, WhatsApp).
 */
export function LoginView({ onLogin, error, loading }: LoginViewProps) {
  // Valeur saisie dans le champ clé d'accès
  const [key, setKey] = useState("");
  // Permet de révéler temporairement la clé saisie (type="text" vs type="password")
  const [showKey, setShowKey] = useState(false);

  /**
   * Intercepte la soumission HTML native, nettoie les espaces superflus et délègue la connexion à `App.tsx`.
   */
  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!key.trim() || loading) return;
    await onLogin(key.trim());
  };

  return (
    <div className="flex min-h-screen items-center justify-center bg-[#212121] px-4 text-[#ececec]">
      <div className="w-full max-w-sm">
        <div className="mb-8 text-center">
          <h1 className="text-2xl font-semibold tracking-tight text-white">SIMANDOC</h1>
          <p className="mt-1.5 text-sm text-[#9b9b9b]">
            Assistant documentaire de maintenance industrielle
          </p>
        </div>

        <form
          onSubmit={handleSubmit}
          className="space-y-4 rounded-2xl border border-[#333333] bg-[#1a1a1a] p-6"
        >
          <div>
            <label htmlFor="maintidoc-key" className="mb-1.5 block text-xs font-medium text-[#b4b4b4]">
              Clé d&apos;accès MaintiDoc
            </label>
            <div className="relative">
              <input
                id="maintidoc-key"
                type={showKey ? "text" : "password"}
                value={key}
                onChange={(e) => setKey(e.target.value)}
                placeholder="Saisissez votre code d'accès"
                autoFocus
                autoComplete="current-password"
                className="w-full rounded-xl border border-[#3a3a3a] bg-[#262626] py-2.5 pl-3.5 pr-10 text-sm text-white placeholder-[#737373] outline-none transition focus:border-[#4d6bfe]"
              />
              <button
                type="button"
                onClick={() => setShowKey((v) => !v)}
                className="absolute right-2.5 top-1/2 -translate-y-1/2 p-1 text-[#8e8e8e] hover:text-white"
                aria-label={showKey ? "Masquer" : "Afficher"}
              >
                {showKey ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
              </button>
            </div>
          </div>

          {error && (
            <div className="rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-300">
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={loading || !key.trim()}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-white px-4 py-2.5 text-sm font-medium text-black transition hover:bg-neutral-200 disabled:cursor-not-allowed disabled:opacity-45"
          >
            {loading && <Loader2 className="h-4 w-4 animate-spin" />}
            {loading ? "Connexion..." : "Se connecter"}
          </button>
        </form>

        <div className="mt-5 flex items-center justify-center gap-4 text-xs text-[#737373]">
          <a href="http://localhost:8501" target="_blank" rel="noreferrer" className="hover:text-[#b4b4b4]">
            Interface Streamlit
          </a>
          <span>·</span>
          <a href="http://localhost:8002" target="_blank" rel="noreferrer" className="hover:text-[#b4b4b4]">
            WhatsApp QR
          </a>
        </div>
      </div>
    </div>
  );
}
