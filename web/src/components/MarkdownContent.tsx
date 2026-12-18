/**
 * @file components/MarkdownContent.tsx
 * @description Moteur de rendu Markdown enrichi (CommonMark + GitHub Flavored Markdown) pour les réponses de l'assistant.
 *
 * Position dans l'architecture :
 * - Utilisé par `AssistantMessage` (`components/AssistantThread.tsx`) pour mettre en forme les réponses
 *   techniques générées par les LLM via `scripts/web_api.py` (procédures de sécurité, tableaux de paramètres
 *   automates/variateurs, listes d'étapes, blocs de code/registres).
 * - Applique une normalisation préalable (`normalizeMarkdown`) afin de corriger les petits écarts
 *   typographiques fréquents des LLM (puces Unicode `•` en ligne, numérotation `1)` au lieu de `1.`).
 *
 * Composant parent : `AssistantMessage` (`components/AssistantThread.tsx`).
 *
 * Dépendances :
 * - `react-markdown` : transforme le Markdown en arbre React sécurisé (sans `dangerouslySetInnerHTML`, protège contre XSS).
 * - `remark-gfm` : plugin ajoutant le support des tableaux GFM, listes de tâches et barré.
 *
 * Moment d'intervention : à chaque rendu d'un message texte non-erreur de l'assistant.
 */

// Rendu Markdown déclaratif en composants React sécurisés contre les injections XSS
import ReactMarkdown from "react-markdown";
// Plugin Remark activant la syntaxe GitHub Flavored Markdown (notamment les tableaux techniques)
import remarkGfm from "remark-gfm";

/**
 * Props du composant de rendu Markdown `MarkdownContent`.
 */
interface MarkdownContentProps {
  /** Réponse brute au format Markdown issue du LLM. */
  text: string;
  /** Thème sombre (`true`) ou clair (`false`) pilotant les contrastes de typographie et de tableaux. */
  dark: boolean;
}

/**
 * Normalise les artefacts de mise en forme courants produits par les LLM (puces Unicode `•`,
 * séparateurs inline ` • `, listes `1)`) en syntaxe CommonMark/GFM propre tout en préservant
 * intactes les lignes de tableaux (`| ... |`) et les blocs de code.
 *
 * Justification technique :
 * - Les modèles multilingues (Qwen, GPT, modèles fine-tunés) mélangent parfois les puces Unicode
 *   et le Markdown standard ; ce prétraitement garantit un rendu homogène des procédures de maintenance.
 *
 * @param raw - Texte brut produit par le modèle.
 * @returns Chaîne Markdown normalisée prête pour `ReactMarkdown`.
 */
function normalizeMarkdown(raw: string): string {
  // Uniformise les fins de ligne Windows (CRLF) en LF
  let out = raw.replace(/\r\n/g, "\n");
  // Convertit les lignes commençant par une puce Unicode `•` en puce Markdown standard `- `
  out = out.replace(/^[ \t]*•[ \t]+/gm, "- ");
  // Éclate les séparateurs inline ` • ` en lignes de liste distinctes, sauf dans les tableaux Markdown (`|`)
  out = out
    .split("\n")
    .map((line) => {
      if (line.trim().startsWith("|")) return line;
      if (line.includes(" • ")) {
        const parts = line.split(/\s+•\s+/);
        return parts[0] + "\n" + parts.slice(1).map((p) => `- ${p}`).join("\n");
      }
      return line;
    })
    .join("\n");
  // Normalise les listes numérotées de type `1) ` en `1. ` reconnu par CommonMark
  out = out.replace(/^([ \t]*\d+)\)[ \t]+/gm, "$1. ");
  return out;
}

/**
 * Rend une réponse technique Markdown avec des composants stylés Tailwind (titres, tableaux responsives
 * défilables horizontalement, citations et distinction code inline vs bloc `<pre><code>`).
 *
 * @param props - Texte source et thème actif.
 * @returns Arbre React stylisé représentant la réponse de l'assistant.
 */
export function MarkdownContent({ text, dark }: MarkdownContentProps) {
  const source = normalizeMarkdown(text);

  return (
    <div className="simandoc-md space-y-2.5 text-[15px] leading-7">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          h1: ({ children }) => (
            <h1 className={`mt-4 mb-2 text-lg font-semibold tracking-tight ${dark ? "text-white" : "text-neutral-950"}`}>
              {children}
            </h1>
          ),
          h2: ({ children }) => (
            <h2 className={`mt-4 mb-1.5 text-base font-semibold tracking-tight ${dark ? "text-white" : "text-neutral-950"}`}>
              {children}
            </h2>
          ),
          h3: ({ children }) => (
            <h3 className={`mt-3 mb-1 text-[15px] font-semibold ${dark ? "text-[#f3f3f3]" : "text-neutral-900"}`}>
              {children}
            </h3>
          ),
          p: ({ children }) => <p className="leading-7">{children}</p>,
          ul: ({ children }) => (
            <ul className="my-2 list-disc space-y-1.5 pl-5 marker:text-[#8e8e8e]">{children}</ul>
          ),
          ol: ({ children }) => (
            <ol className="my-2 list-decimal space-y-1.5 pl-5 marker:font-medium marker:text-[#9b9b9b]">
              {children}
            </ol>
          ),
          li: ({ children }) => <li className="pl-1 leading-7">{children}</li>,
          strong: ({ children }) => (
            <strong className={`font-semibold ${dark ? "text-white" : "text-neutral-950"}`}>{children}</strong>
          ),
          blockquote: ({ children }) => (
            <blockquote
              className={`my-2.5 border-l-2 pl-3.5 text-sm italic ${
                dark ? "border-[#525252] text-[#b4b4b4]" : "border-neutral-400 text-neutral-600"
              }`}
            >
              {children}
            </blockquote>
          ),
          hr: () => <hr className={`my-4 ${dark ? "border-[#333333]" : "border-neutral-200"}`} />,
          table: ({ children }) => (
            <div
              className={`my-3 overflow-x-auto rounded-xl border ${
                dark ? "border-[#333333]" : "border-neutral-200"
              }`}
            >
              <table className="w-full border-collapse text-left text-[13.5px]">{children}</table>
            </div>
          ),
          thead: ({ children }) => (
            <thead className={dark ? "bg-[#1a1a1a] text-[#d4d4d4]" : "bg-neutral-50 text-neutral-700"}>
              {children}
            </thead>
          ),
          tbody: ({ children }) => (
            <tbody className={`divide-y ${dark ? "divide-[#2c2c2c]" : "divide-neutral-200"}`}>{children}</tbody>
          ),
          tr: ({ children }) => (
            <tr className={dark ? "hover:bg-[#262626]/60" : "hover:bg-neutral-50/80"}>{children}</tr>
          ),
          th: ({ children }) => (
            <th
              className={`border-b px-3.5 py-2.5 text-xs font-semibold tracking-wide ${
                dark ? "border-[#333333]" : "border-neutral-200"
              }`}
            >
              {children}
            </th>
          ),
          td: ({ children }) => (
            <td className="px-3.5 py-2.5 align-top leading-relaxed">{children}</td>
          ),
          code: ({ className, children }) => {
            // ReactMarkdown ajoute une classe `language-*` uniquement sur les blocs de code clôturés (```)
            const isBlock = Boolean(className);
            if (isBlock) {
              return <code className="font-mono text-xs">{children}</code>;
            }
            return (
              <code
                className={`rounded-md px-1.5 py-0.5 font-mono text-[13px] ${
                  dark ? "bg-[#2e2e2e] text-[#f3f3f3]" : "bg-neutral-100 text-neutral-900"
                }`}
              >
                {children}
              </code>
            );
          },
          pre: ({ children }) => (
            <pre
              className={`my-3 overflow-x-auto rounded-xl border p-3.5 font-mono text-xs leading-6 ${
                dark ? "border-[#333333] bg-[#161616] text-[#e5e5e5]" : "border-neutral-200 bg-neutral-50 text-neutral-800"
              }`}
            >
              {children}
            </pre>
          ),
        }}
      >
        {source}
      </ReactMarkdown>
    </div>
  );
}
