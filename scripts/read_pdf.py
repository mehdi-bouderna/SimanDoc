"""Extraction multimodale offline des manuels PDF approuvés (texte, tableaux, figures et OCR).

Statut du fichier : Ingestion offline (exécuté hors-ligne lors de la préparation ou de la mise à
jour du corpus ; jamais appelé pendant l'inférence utilisateur).

Position dans l'architecture globale MaintiDoc :
    Étape 1 — Acquisition & prétraitement documentaire offline.
    Ce script constitue la porte d'entrée du pipeline de données : il transforme les manuels PDF
    industriels bruts placés dans ``data/manuals/`` en quatre artefacts JSON structurés dans
    ``data/processed/`` (``texts.json``, ``tables.json``, ``images.json``, ``ocr.json``) ainsi
    qu'en fichiers images extraits dans ``data/processed/images/``.

Appelants :
    Exécution directe en ligne de commande par l'administrateur du corpus (avant ``index_text.py``
    et ``index_images.py``).

Dépendances principales :
    - ``pymupdf`` (alias historique ``fitz``) : moteur C/Python MuPDF pour le parsing PDF,
      l'extraction de texte ordonnée, la détection de tableaux et l'extraction d'images brutes.
    - Tesseract OCR (optionnel, piloté nativement via PyMuPDF) : reconnaissance optique de
      caractères (``fra+eng``) pour les pages scannées ou le texte contenu dans les schémas.
    - ``maintidoc.security`` (``DOCUMENTS``, ``FAMILIES``) : liste blanche des manuels autorisés
      et correspondance avec leurs familles d'équipements et groupes d'accès RBAC.

Fonctionnalités implémentées :
    1. Filtrage par liste blanche des PDF autorisés et calcul de l'empreinte SHA-256 de provenance.
    2. Extraction et nettoyage du texte natif par page (ordre de lecture spatial ``sort=True``).
    3. OCR Tesseract optionnel sur les pages peu textuelles (``< 80`` caractères) ou les figures.
    4. Détection et linéarisation des tableaux structurés (en-têtes + lignes de données).
    5. Extraction dédupliquée des schémas techniques (filtrage des petites icônes) + SHA-256.
"""
# Bibliothèque standard : parsing des arguments CLI (--ocr, --max-pages, etc.)
import argparse
# Bibliothèque standard : empreintes cryptographiques SHA-256 pour la provenance et l'intégrité
import hashlib
# Bibliothèque standard : sérialisation des corpus extraits en JSON UTF-8 lisible
import json
# Bibliothèque standard : lecture des variables d'environnement (TESSDATA_PREFIX, ProgramFiles)
import os
# Bibliothèque standard : nettoyage par expressions régulières et validation stricte des codes OCR
import re
# Bibliothèque standard : manipulation portable (Windows/Linux) des chemins de fichiers
from pathlib import Path

# PyMuPDF (bind C de MuPDF, anciennement importé sous le nom `fitz`) :
# lecture rapide des PDF, extraction de texte trié, détection de tableaux et extraction d'images.
import pymupdf

# Référentiels de sécurité internes :
# - DOCUMENTS : associe chaque identifiant de manuel approuvé à sa famille d'équipement
# - FAMILIES  : associe chaque famille d'équipement à son groupe d'accès RBAC
from maintidoc.security import DOCUMENTS, FAMILIES

# Racine du dépôt MaintiDoc (scripts/read_pdf.py -> parent[0]=scripts -> parent[1]=racine)
ROOT = Path(__file__).resolve().parents[1]
# Seuil minimal de caractères utiles : en dessous de 80 caractères, une page est jugée
# probablement scannée (image pleine page) ou purement graphique, donc éligible à l'OCR.
MIN_TEXT_CHARS = 80  # Short pages are candidates for OCR.
# Seuils dimensionnels (en pixels) pour ignorer les icônes d'avertissement répétitives,
# puces graphiques et bandeaux décoratifs qui pollueraient l'index visuel CLIP.
MIN_IMG_WIDTH = 150  # Filter small icons and decorative banners.
MIN_IMG_HEIGHT = 100


def clean_page_text(raw_text: str) -> str:
    """Normalise le texte brut extrait d'une page PDF.

    Objectif :
        Réduire le bruit typographique issu de la mise en page PDF (espaces multiples,
        tabulations, lignes vides) sans altérer le contenu technique ni les sauts de ligne
        porteurs de structure.

    Paramètres :
        raw_text (str) : texte brut retourné par ``page.get_text("text", sort=True)``.

    Retour :
        str : texte nettoyé où chaque ligne non vide a ses espaces consécutifs compressés en un
        seul espace.

    Appelants :
        Boucle principale d'extraction (texte natif, OCR de page et OCR de figure).

    Justification technique :
        Un texte propre réduit la consommation de tokens lors de l'embedding BGE-M3 et de la
        synthèse LLM, tout en facilitant la vérification verbatim des citations (``evidence_quote``).
    """
    # Remplace chaque séquence d'espaces/tabulations par un unique espace et supprime les bords
    lines = [re.sub(r"\s+", " ", line).strip() for line in raw_text.splitlines()]
    # Élimine les lignes devenues entièrement vides
    lines = [line for line in lines if line]
    return "\n".join(lines)


def clean_table_rows(raw_rows: list[list]) -> list[list[str]]:
    """Nettoie les cellules brutes extraites d'un tableau PDF par PyMuPDF.

    Objectif :
        Convertir les cellules fusionnées ou vides (``None``) en chaînes propres et écarter
        les lignes entièrement vides produites par les bordures décoratives des tableaux.

    Paramètres :
        raw_rows (list[list]) : matrice de cellules renvoyée par ``table.extract()``.

    Retour :
        list[list[str]] : matrice de chaînes normalisées contenant uniquement les lignes
        possédant au moins une cellule non vide.

    Appelants :
        Étape 2 (extraction des tableaux structurés) dans la boucle principale.
    """
    cleaned = []
    for row in raw_rows:
        if not row:
            continue
        # Remplace None par "" puis compresse les retours à la ligne/espaces internes à la cellule
        clean_row = [re.sub(r"\s+", " ", str(cell or "")).strip() for cell in row]
        # Ne conserve la ligne que si au moins une cellule porte de l'information
        if any(clean_row):
            cleaned.append(clean_row)
    return cleaned


# --- Découverte sécurisée des manuels PDF à ingérer ---
# Seuls les PDF dont le nom sans extension (stem) est explicitement déclaré dans DOCUMENTS
# sont retenus (principe de liste blanche : un PDF déposé par erreur ne sera jamais indexé).
manuals_dir = ROOT / "data" / "manuals"
pdf_files = sorted(path for path in manuals_dir.glob("*.pdf") if path.stem in DOCUMENTS)

if not pdf_files:
    raise FileNotFoundError(f"Aucun manuel déclaré dans DOCUMENTS trouvé dans {manuals_dir}.")

output_dir = ROOT / "data" / "processed"
images_dir = output_dir / "images"

# --- Interface CLI de paramétrage de l'extraction offline ---
parser = argparse.ArgumentParser()
parser.add_argument("--ocr", action="store_true", help="Active Tesseract pour les pages sans texte.")
parser.add_argument("--ocr-figures", action="store_true", help="Indexe le texte visible dans les figures.")
parser.add_argument("--ocr-language", default="fra+eng")
parser.add_argument("--tessdata", type=Path, help="Dossier contenant les fichiers .traineddata.")
parser.add_argument("--max-pages", type=int, default=0, help="Limite par PDF (0 : toutes les pages).")
args = parser.parse_args()
if args.max_pages < 0:
    parser.error("--max-pages doit être positif ou nul.")

# --- Validation et localisation de l'environnement Tesseract OCR (si activé) ---
tessdata = None
if args.ocr or args.ocr_figures:
    # Sécurité : impose un format strict de codes de langues (ex: "fra+eng") afin d'éviter
    # toute traversée de chemin (path traversal) lors de la vérification des fichiers .traineddata.
    if not re.fullmatch(r"[a-zA-Z0-9_]+(?:\+[a-zA-Z0-9_]+)*", args.ocr_language):
        parser.error("--ocr-language attend des codes comme fra+eng.")
    configured = args.tessdata or os.environ.get("TESSDATA_PREFIX")
    # Détection automatique du répertoire d'installation par défaut de Tesseract sous Windows
    if not configured and os.name == "nt":
        default_path = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tesseract-OCR" / "tessdata"
        if default_path.is_dir():
            configured = default_path
    try:
        # PyMuPDF valide et résout le dossier tessdata attendu par le moteur C Tesseract
        tessdata = Path(pymupdf.get_tessdata(str(configured) if configured else None))
    except RuntimeError:
        parser.error("Dossier tessdata introuvable. Installez Tesseract et ses langues, "
                     "puis indiquez le dossier avec --tessdata.")
    # Vérifie que chaque fichier de modèle linguistique (<lang>.traineddata) est bien présent
    missing = [name for name in args.ocr_language.split("+")
               if not (tessdata / f"{name}.traineddata").is_file()]
    if missing:
        parser.error(f"Langues OCR manquantes dans {tessdata}: {', '.join(missing)}.")

# Création du dossier d'images (crée aussi data/processed/ si absent)
images_dir.mkdir(parents=True, exist_ok=True)
# Accumulateurs multi-manuels des 4 modalités extraites
pages_data = []
ocr_data = []
tables_data = []
images_data = []

print(f"Found {len(pdf_files)} manual(s) in {manuals_dir}:\n")

# --- Boucle principale d'extraction document par document ---
for pdf_path in pdf_files:
    doc_id = pdf_path.stem
    family = DOCUMENTS[doc_id]
    # Empreinte SHA-256 calculée en streaming (hashlib.file_digest) sur le PDF binaire :
    # elle sert de sceau de provenance et permet au RAG (rag_worker.py) de détecter et rejeter
    # tout vecteur Qdrant issu d'une ancienne version du manuel.
    with pdf_path.open("rb") as source:
        pdf_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    # Métadonnées communes propagées à chaque page, tableau, figure et bloc OCR :
    # elles portent les attributs RBAC (equipment_family, access_group) nécessaires au filtrage.
    document_metadata = {
        "document_id": doc_id,
        "source_file": pdf_path.name,
        "document_sha256": pdf_sha256,
        "equipment_family": family,
        "access_group": FAMILIES[family],
    }

    kept_pages = 0
    kept_tables = 0
    kept_schemas = 0
    # Ensemble des identifiants internes PDF (xref) déjà extraits pour ce document :
    # évite d'extraire 50 fois un logo ou un schéma répété en en-tête/pied de page.
    seen_xrefs = set()

    with pymupdf.open(pdf_path) as doc:
        total_pages = len(doc)
        limit = min(total_pages, args.max_pages) if args.max_pages else total_pages
        print(f"Processing [{doc_id}] ({limit}/{total_pages} pages) | Family: {family}")

        for page_num in range(1, limit + 1):
            page = doc[page_num - 1]
            # Extraction du texte natif avec sort=True : trie les blocs du haut vers le bas
            # puis de gauche à droite pour respecter l'ordre naturel de lecture.
            raw_text = page.get_text("text", sort=True).strip()
            clean_content = clean_page_text(raw_text)
            page_metadata = {**document_metadata, "page_number": page_num}

            # 1. Conservation du texte de page s'il contient suffisamment d'information utile
            # Segmentation par page : chaque page substantielle forme un élément atomique
            # identifié de façon déterministe ({doc_id}_p{page_num:03d}_text) pour la traçabilité.
            # 1. Keep page text if it has substantive content
            if len(clean_content) >= MIN_TEXT_CHARS:
                kept_pages += 1
                pages_data.append({
                    **page_metadata,
                    "element_id": f"{doc_id}_p{page_num:03d}_text",
                    "modality": "text",
                    "text": clean_content,
                })

            # 1bis. Repli OCR Tesseract sur les pages quasi vides (pages scannées ou schémas
            # pleine page) lorsque l'option --ocr est activée (résolution 150 DPI, compromis
            # précision/vitesse pour la documentation technique).
            if args.ocr and len(clean_content) < MIN_TEXT_CHARS:
                text_page = page.get_textpage_ocr(
                    language=args.ocr_language, dpi=150, full=True, tessdata=str(tessdata)
                )
                scanned = clean_page_text(page.get_text("text", textpage=text_page, sort=True))
                if scanned:
                    ocr_data.append({
                        **page_metadata,
                        "element_id": f"{doc_id}_p{page_num:03d}_ocr",
                        "modality": "ocr",
                        "text": scanned,
                    })

            # 2. Extraction des tableaux structurés (ex. : tableaux d'état des LEDs, codes défauts)
            # La détection géométrique de PyMuPDF repère les grilles et alignements tabulaires ;
            # on encapsule dans un try/except car certaines pages vectorielles complexes peuvent échouer.
            # 2. Extract structured tables
            try:
                detected_tables = page.find_tables().tables
            except Exception:
                detected_tables = []

            for table_idx, table in enumerate(detected_tables, start=1):
                clean_rows = clean_table_rows(table.extract())
                # Un tableau valide doit comporter au moins une ligne d'en-tête et une ligne de données
                if len(clean_rows) < 2:  # Require at least header + 1 data row
                    continue

                kept_tables += 1
                # Linéarisation au format "col1 | col2 | col3" : préserve la structure de colonnes
                # pour l'embedding BGE-M3 et la lecture par le LLM, tout en conservant `headers`
                # et `rows` séparés pour le lookup déterministe (ex. : lookup_led_color).
                table_text = "\n".join(" | ".join(row) for row in clean_rows)
                tables_data.append({
                    **page_metadata,
                    "element_id": f"{doc_id}_p{page_num:03d}_tab{table_idx:02d}",
                    "modality": "table",
                    "headers": clean_rows[0],
                    "rows": clean_rows[1:],
                    "text": table_text,
                })

            # 3. Extraction des schémas techniques embarqués (filtrage des petites icônes répétées)
            # 3. Extract technical schemas (filtering out tiny repeated warning icons)
            for img_idx, img_info in enumerate(page.get_images(full=True), start=1):
                # xref : numéro d'objet unique de l'image dans la table des références croisées du PDF
                xref = img_info[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)

                payload = doc.extract_image(xref)
                if not payload:
                    continue

                width = payload.get("width", 0)
                height = payload.get("height", 0)
                # Filtre les pictogrammes (danger, attention, logos) inférieurs à 150x100 px
                if width < MIN_IMG_WIDTH or height < MIN_IMG_HEIGHT:
                    continue

                kept_schemas += 1
                img_bytes = payload["image"]
                ext = payload.get("ext", "png")
                figure_id = f"{doc_id}_p{page_num:03d}_fig{img_idx:02d}"
                img_path = images_dir / f"{figure_id}.{ext}"
                img_path.write_bytes(img_bytes)

                # Enregistrement des métadonnées de la figure avec chemin relatif POSIX et
                # empreinte SHA-256 propre à l'image (vérifiée avant encodage CLIP et avant
                # affichage dans l'interface pour garantir l'intégrité du fichier sur disque).
                images_data.append({
                    **page_metadata,
                    "element_id": figure_id,
                    "figure_id": figure_id,
                    "modality": "schema",
                    "width": width,
                    "height": height,
                    "image_path": img_path.relative_to(ROOT).as_posix(),
                    "image_sha256": hashlib.sha256(img_bytes).hexdigest(),
                    "xref": xref,
                })
                # 3bis. OCR optionnel sur le texte inscrit dans les schémas (légendes, repères).
                # Plafond à 16 mégapixels (width * height <= 16_000_000) pour éviter une explosion
                # mémoire/CPU (protection contre les « decompression bombs » / images géantes).
                if args.ocr_figures and width * height <= 16_000_000:
                    pixels = pymupdf.Pixmap(img_bytes)
                    if pixels.colorspace is None:
                        continue
                    # Supprime le canal alpha (transparence) non géré par pdfocr_tobytes
                    if pixels.alpha:
                        pixels = pymupdf.Pixmap(pixels, 0)
                    # Convertit en espace colorimétrique RGB 3 canaux (ex. : CMJN ou niveaux de gris)
                    if pixels.colorspace.n != 3:
                        pixels = pymupdf.Pixmap(pymupdf.csRGB, pixels)
                    # Crée un mini-PDF d'une page contenant la couche texte OCR générée par Tesseract
                    with pymupdf.open("pdf", pixels.pdfocr_tobytes(
                        language=args.ocr_language, tessdata=str(tessdata)
                    )) as scanned:
                        description = clean_page_text(scanned[0].get_text())
                    if description:
                        ocr_data.append({
                            **images_data[-1], "element_id": f"{figure_id}_ocr",
                            "modality": "ocr", "text": description,
                        })

    print(f"   -> Extracted: {kept_pages} text pages | {kept_tables} tables | {kept_schemas} diagrams\n")

# --- Sauvegarde des artefacts JSON combinés multi-manuels ---
# Ces fichiers servent à la fois d'entrée pour l'indexation vectorielle (Étape 2) et de source
# de vérité de texte/version au runtime dans rag_worker.py.
# Save combined multi-manual JSON outputs
(output_dir / "texts.json").write_text(
    json.dumps(pages_data, ensure_ascii=False, indent=2), encoding="utf-8"
)
(output_dir / "tables.json").write_text(
    json.dumps(tables_data, ensure_ascii=False, indent=2), encoding="utf-8"
)
(output_dir / "images.json").write_text(
    json.dumps(images_data, ensure_ascii=False, indent=2), encoding="utf-8"
)

# Remplace systématiquement ocr.json (même vide si l'OCR était désactivé) afin qu'aucune ancienne
# donnée OCR issue d'une exécution précédente ne reste indexée par erreur.
# Always replace OCR records, even when OCR was disabled for this extraction.
(output_dir / "ocr.json").write_text(
    json.dumps(ocr_data, ensure_ascii=False, indent=2), encoding="utf-8"
)

print(f"Total Corpus Saved to {output_dir}:")
print(f" - texts.json  : {len(pages_data)} text pages")
print(f" - tables.json : {len(tables_data)} tables")
print(f" - images.json : {len(images_data)} technical diagrams")
print(f" - ocr.json    : {len(ocr_data)} OCR elements")
