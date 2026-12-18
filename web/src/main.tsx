/**
 * @file main.tsx
 * @description Point d'entrée principal de l'application web React SIMANDOC (Étape 7).
 *
 * Position dans l'architecture :
 * - Chargé directement par Vite depuis `web/index.html` dans la balise `<div id="root">`.
 * - Initialise le rendu React 18+ (`createRoot`) et monte le composant racine `App`
 *   qui orchestre ensuite l'authentification, le chat IA (via `scripts/web_api.py`)
 *   et l'appel vidéo temps réel (via `scripts/live_call.py`).
 *
 * Dépendances :
 * - `react` (`StrictMode`) : active des vérifications supplémentaires en développement
 *   (détection d'effets de bord impurs, double montage de contrôle).
 * - `react-dom/client` (`createRoot`) : API concurrente de React pour le rendu DOM.
 * - `./index.css` : feuille de style globale (Tailwind CSS + animations personnalisées).
 * - `./App` : composant racine applicatif.
 *
 * Moment d'intervention : exécuté une seule fois au chargement initial de la page dans le navigateur.
 */

// StrictMode : enveloppe de diagnostic React (sans impact en production)
import { StrictMode } from "react";
// createRoot : moteur de rendu concurrent React 18/19 attaché au DOM
import { createRoot } from "react-dom/client";
// Styles globaux Tailwind CSS et utilitaires d'interface SIMANDOC
import "./index.css";
// Composant racine qui gère la session, le layout et les modales
import App from "./App";

// Montage de l'arbre React dans l'élément HTML `#root` (l'opérateur `!` garantit sa présence à TypeScript)
createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
