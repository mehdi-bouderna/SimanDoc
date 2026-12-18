"""Résolution, contrôle d'accès, vérification d'intégrité SHA-256 et lecture sûre des citations documentaires.

Rôle dans MaintiDoc/SIMANDOC :
    Garantit la traçabilité exacte et la sécurité des sources (statut : actif cœur). Vérifie
    qu'une citation renvoyée par le pipeline RAG correspond réellement à un élément extrait du
    corpus autorisé pour l'utilisateur courant, que le fichier cible ne sort pas du dossier
    autorisé (anti path-traversal) et que son empreinte SHA-256 n'a pas été altérée sur disque.

Position dans l'architecture et la feuille de route :
    - Étape 1 & 3 : relie les réponses documentaires aux manifestes JSON extraits (`texts.json`,
      `tables.json`, `ocr.json`, `images.json`) et aux manuels PDF / figures extraites.
    - Étape 4 & 5 : fournit aussi une lecture déterministe rapide des tableaux de LED CPU
      (`lookup_led_color`) et un repli lexical (`exact_evidence`) lorsque le LLM est indisponible.

Fichiers appelants :
    - `scripts/agent_graph.py` (`lookup_led_color`)
    - `scripts/rag_worker.py` (`DATA`, `citation_image`, `exact_evidence`)
    - `scripts/app_streamlit.py`, `scripts/web_api.py`, `scripts/telegram_bot.py`,
      `scripts/whatsapp_bot.py` (`citation_allowed`, `citation_image`, `citation_pdf`)
    - `tests/test_policy.py`

Dépendances :
    - Interne : `maintidoc.security` (`DOCUMENTS`, `FAMILIES`, `audit`, `document_allowed`).
    - Bibliothèque standard : `hashlib` (`file_digest` SHA-256 en streaming sans saturer la RAM),
      `json`, `re`, `pathlib.Path` (`resolve()` + `is_relative_to()` anti path-traversal).

Principales fonctionnalités :
    - Lecture déterministe sans hallucination d'une couleur de LED dans une colonne de tableau CPU.
    - Sélection lexicale de secours par chevauchement d'unigrammes et de bigrammes techniques.
    - Contrôle RBAC + confinement de chemin + vérification SHA-256 avant toute ouverture d'image
      ou de manuel PDF.

Moment d'intervention dans le cycle de vie :
    1) Avant l'appel au worker RAG (raccourci déterministe `lookup_led_color`).
    2) Pendant la synthèse RAG (résolution des images de figures et repli `exact_evidence`).
    3) Lorsqu'un utilisateur clique sur une citation dans l'interface pour afficher un PDF ou une figure.
"""
# Vérification d'intégrité cryptographique SHA-256 des fichiers PDF et images extraits (`file_digest`).
import hashlib
# Lecture des manifestes structurés produits par `scripts/read_pdf.py` (`data/processed/*.json`).
import json
# Extraction de motifs techniques (questions LED/CPU et tokenisation lexicale).
import re
# Résolution canonique des chemins (`resolve`, `is_relative_to`) pour bloquer toute traversée de répertoire.
from pathlib import Path

from maintidoc.security import DOCUMENTS, FAMILIES, audit, document_allowed

# Racine du dépôt MaintiDoc (remonte `src/maintidoc/citations.py` -> racine projet).
ROOT = Path(__file__).resolve().parents[2]
# Répertoire des données (manuels PDF sources et artefacts extraits `processed/`).
DATA = ROOT / "data"


def lookup_led_color(question, actor, documents):
    """Lit de manière 100 % déterministe la couleur d'une LED dans la colonne exacte d'une CPU.

    Objectif :
        Éviter toute confusion de colonne par un petit LLM sur les tableaux denses de diagnostic
        SIMATIC (ex. « De quelle couleur est la LED ERROR de la CPU 1516-3 PN/DP ? »). Si une
        correspondance unique et vérifiée existe, répond immédiatement sans charger le worker RAG.

    Paramètres :
        question (str) : question posée par le technicien.
        actor (Actor) : utilisateur authentifié (vérification RBAC sur chaque tableau).
        documents (Iterable[str]) : liste des manuels autorisés pour cet utilisateur.

    Retour :
        dict | None : réponse complète `{status, answer, citations, uncertainties}` si exactement
        une couleur non ambiguë est trouvée et validée par `citation_pdf`, sinon `None` (laisse
        alors la main au pipeline RAG complet).

    Appelants :
        `scripts/agent_graph.py` (nœud `check_scope` / court-circuit déterministe).
    """
    # Normalise la casse et les espaces multiples pour accepter les variantes de formulation.
    request = re.fullmatch(
        r"\s*(?:bonjour[s]?,\s*)?de quelle couleur est la led ([\w/-]+)"
        r" de la (cpu \d{4}-\d+ [\w/]+)(?: dans le manuel [\w -]+)?\s*\??\s*",
        " ".join(question.casefold().split()),
    )
    if not request:
        return None
    led, cpu = request.groups()
    # Motif strict sur la cellule : exige une LED monochrome explicitement libellée dans la colonne cible.
    cell_pattern = re.compile(
        rf"led {re.escape(led)} \(led à une couleur\s*:\s*"
        r"(rouge|verte|jaune|orange|bleue|blanche)\)",
        re.IGNORECASE,
    )
    matches = {}
    tables_path = DATA / "processed" / "tables.json"
    if not tables_path.is_file():
        return None
    for table in json.loads(tables_path.read_text(encoding="utf-8")):
        doc = table["document_id"]
        # Double vérification ACL : le manuel doit être dans la liste autorisée ET son groupe conforme à la politique.
        if doc not in documents or not table.get("access_group") or not document_allowed(
            actor, doc, table["access_group"]
        ):
            continue
        for index, header in enumerate(table.get("headers", [])):
            # Ne lit que la colonne correspondant exactement au modèle de CPU demandé (évite les transpositions).
            if " ".join(header.casefold().split()) != cpu:
                continue
            for row in table.get("rows", []):
                cell = cell_pattern.fullmatch(" ".join(row[index].split())) if index < len(row) else None
                if cell:
                    matches[cell[1].lower()] = {
                        "document_id": doc, "page": int(table["page_number"]),
                        "element_id": table["element_id"],
                    }
    # Refuse de conclure en cas d'ambiguïté (0 ou >= 2 couleurs différentes) ; vérifie l'intégrité du PDF avant retour.
    if len(matches) == 1:
        color, citation = next(iter(matches.items()))
        if citation_pdf(actor, citation):
            return {"status": "answered", "answer": f"La LED {led.upper()} est {color}.",
                    "citations": [citation], "uncertainties": []}
    return None


def exact_evidence(question, records):
    """Sélectionne l'extrait autorisé ayant le plus fort chevauchement lexical avec la question.

    Objectif :
        Fournir un mécanisme de repli fiable et explicable lorsque la génération LLM échoue ou
        dépasse son budget, en choisissant le meilleur passage déjà filtré par RBAC.

    Algorithme de scoring :
        - Extrait les termes techniques de longueur >= 3 hors mots vides courants (`ignored`).
        - Exige au moins 3 termes communs (`matches >= 3`) pour éviter les faux positifs.
        - Score = `nb_mots_communs + 2 * nb_bigrammes_contigus_communs`, avec un tie-breaker
          privilégiant la modalité `table` (souvent plus structurée en maintenance industrielle).

    Paramètres :
        question (str) : question de l'utilisateur.
        records (list[dict]) : passages candidats déjà autorisés et récupérés par le RAG.

    Retour :
        dict | None : meilleur enregistrement candidat, ou `None` si aucun n'atteint le seuil.

    Appelants :
        `scripts/rag_worker.py`, `tests/test_policy.py`.
    """
    words = re.findall(r"\w+", question.casefold())
    ignored = {"quelle", "quel", "quelles", "dans", "manuel", "pour", "avec", "couleur"}
    terms = {word for word in words if len(word) >= 3 and word not in ignored}
    # Bigrammes ordonnés : récompense les expressions techniques exactes (ex. "code defaut", "voyant error").
    phrases = {(a, b) for a, b in zip(words, words[1:]) if a in terms and b in terms}
    best = None
    best_score = (0, False)
    for row in records:
        content = re.findall(r"\w+", row["text"].casefold())
        matches = len(terms.intersection(content))
        if matches < 3:
            continue
        # Tuple comparable : (score lexical pondéré, priorité aux tableaux en cas d'égalité).
        score = (matches + 2 * len(phrases.intersection(zip(content, content[1:]))),
                 row.get("modality") == "table")
        if score > best_score:
            best, best_score = row, score
    return best


def citation_allowed(actor, citation):
    """Contrôle et audite le droit d'un acteur à afficher une citation de manuel.

    Paramètres :
        actor (Actor) : utilisateur courant.
        citation (dict) : citation contenant au minimum `document_id`.

    Retour :
        bool : `True` si le document est accessible à l'acteur, `False` sinon (événement audité).
    """
    allowed = document_allowed(actor, citation["document_id"])
    audit("citation_display", actor, "allowed" if allowed else "denied")
    return allowed


def citation_image(actor, citation, *, expected_hash=None):
    """Résout le chemin disque d'une figure citée après contrôles RBAC, confinement et SHA-256.

    Étapes de sécurité :
        1. Re-vérification RBAC via `citation_allowed`.
        2. Correspondance exacte dans `data/processed/images.json` sur `(document_id, element_id
           ou element_id + '_ocr', page_number, access_group)` et optionnellement `expected_hash`.
        3. Anti path-traversal : `resolve()` + `is_relative_to(data/processed/images)` bloque toute
           tentative d'évasion (`../`, lien symbolique externe).
        4. Vérification d'intégrité SHA-256 du fichier image sur disque avant ouverture.

    Paramètres :
        actor (Actor) : utilisateur authentifié.
        citation (dict) : dictionnaire `{document_id, page, element_id}`.
        expected_hash (str | None) : empreinte SHA-256 attendue (optionnel).

    Retour :
        Path | None : chemin absolu vérifié vers l'image, ou `None` si refusé/introuvable/altéré.

    Appelants :
        `scripts/rag_worker.py`, `scripts/app_streamlit.py`, `scripts/web_api.py`,
        `scripts/telegram_bot.py`, `scripts/whatsapp_bot.py`.
    """
    doc = citation["document_id"]
    if not citation_allowed(actor, citation):
        return None
    images = json.loads((DATA / "processed" / "images.json").read_text(encoding="utf-8"))
    for row in images:
        # Un extrait OCR (`<id>_ocr`) pointe vers la même figure source `<id>`.
        if row["document_id"] == doc and citation["element_id"] in {
            row["element_id"], row["element_id"] + "_ocr",
        } and (
            int(row["page_number"]) == citation["page"]
            and row.get("access_group") == FAMILIES[DOCUMENTS[doc]]
            and (expected_hash is None or row.get("image_sha256") == expected_hash)
        ):
            path = (ROOT / row["image_path"]).resolve()
            # Confinement strict dans le dossier des figures extraites + contrôle SHA-256.
            if path.is_relative_to((DATA / "processed" / "images").resolve()) and matches_hash(
                path, row.get("image_sha256"),
            ):
                audit("image_open", actor)
                return path
    return None


def matches_hash(path, expected):
    """Vérifie en streaming que l'empreinte SHA-256 d'un fichier sur disque égale `expected`.

    Justification technique :
        `hashlib.file_digest` (Python 3.11+) lit le fichier par blocs en C sans charger un gros
        manuel PDF entier en mémoire, et détecte toute substitution ou corruption du fichier.
    """
    if not expected:
        return False
    try:
        with path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest() == expected
    except OSError:
        return False


def citation_pdf(actor, citation):
    """Ouvre uniquement le manuel PDF vérifié contenant un élément réellement extrait à la page citée.

    Étapes de sécurité :
        1. Re-vérification RBAC (`citation_allowed`).
        2. Confinement anti path-traversal : `(data/manuals/<doc>.pdf).resolve()` doit rester
           strictement sous `data/manuals/` (bloque un `document_id` forgé tel que `../../secret`).
        3. Vérifie que le triplet `(document_id, element_id, page_number)` existe bien dans l'un
           des manifestes de confiance (`texts.json`, `tables.json`, `ocr.json`, `images.json`)
           avec un `access_group` cohérent avec la politique serveur.
        4. Vérifie l'empreinte `document_sha256` du PDF sur disque (garantit que le PDF ouvert
           est exactement la version indexée, jamais un fichier remplacé).

    Paramètres :
        actor (Actor) : utilisateur authentifié.
        citation (dict) : citation `{document_id, page, element_id}`.

    Retour :
        Path | None : chemin absolu vers le PDF validé, ou `None` si un contrôle échoue.

    Appelants :
        `lookup_led_color()`, `scripts/app_streamlit.py`, `scripts/web_api.py`,
        `scripts/telegram_bot.py`, `scripts/whatsapp_bot.py`, `tests/test_policy.py`.
    """
    if not citation_allowed(actor, citation):
        return None
    doc = citation["document_id"]
    manuals = (DATA / "manuals").resolve()
    path = (manuals / f"{doc}.pdf").resolve()
    # Protection anti path-traversal avant toute lecture fichier.
    if not path.is_relative_to(manuals):
        return None
    for filename in ("texts.json", "tables.json", "ocr.json", "images.json"):
        manifest = DATA / "processed" / filename
        if not manifest.is_file():
            continue
        for record in json.loads(manifest.read_text(encoding="utf-8")):
            if (record["document_id"] == doc and record["element_id"] == citation["element_id"]
                    and int(record["page_number"]) == citation["page"]
                    and record.get("access_group") == FAMILIES[DOCUMENTS[doc]]):
                # Contrôle cryptographique : refuse d'ouvrir le PDF si son SHA-256 diffère du manifeste.
                if matches_hash(path, record.get("document_sha256")):
                    audit("document_open", actor)
                    return path
                return None
    return None
