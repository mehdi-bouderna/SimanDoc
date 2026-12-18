/**
 * @file lib/utils.ts
 * @description Utilitaire léger de composition conditionnelle de classes CSS Tailwind.
 *
 * Position dans l'architecture :
 * - Module utilitaire partagé par tous les composants `ai-elements/*` (inspirés de shadcn/ui)
 *   de l'interface web SIMANDOC (Étape 7).
 * - Permet d'écrire des styles lisibles et adaptatifs (mode sombre / mode clair, états actifs/désactivés)
 *   sans dépendance lourde supplémentaire.
 *
 * Composants appelants :
 * - `Confirmation`, `ContextMeter`, `ModelSelector`, `Reasoning`, `Sources`, `Suggestions`, `ToolTrace`.
 *
 * Moment d'intervention : appelé à chaque rendu des composants UI nécessitant des classes dynamiques.
 */

/**
 * Concatène une liste variable de classes CSS en ignorant les valeurs falsy
 * (`false`, `null`, `undefined`, chaîne vide).
 *
 * Alternative minimaliste à `clsx` adaptée aux besoins de SIMANDOC : aucune surcharge
 * de bundle et comportement déterministe sur les expressions conditionnelles JSX.
 *
 * @param classes - Liste de chaînes de classes CSS ou d'expressions booléennes conditionnelles.
 * @returns Chaîne unique de classes séparées par des espaces, prête pour l'attribut `className`.
 */
export function cn(...classes: Array<string | false | null | undefined>): string {
  // Filtre toute valeur falsy puis assemble les classes valides avec un espace
  return classes.filter(Boolean).join(" ");
}
