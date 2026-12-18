"""
===============================================================================
MaintiDoc / SIMANDOC — Évaluation Stratifiée Rapide sur 20 Cas (Étape 6)
===============================================================================
Statut du fichier : Évaluation Étape 6 (échantillon stratifié représentatif de
                    20 cas pour comparaison locale rapide avant/après fine-tuning).

Rôle dans l'architecture globale (Étape 6 — Benchmark Local & Itération Rapide) :
    L'exécution complète des 126 cas x 2 modèles + 40 ablations visuelles sur CPU
    ou GPU modeste pouvant prendre plusieurs dizaines de minutes, ce script permet
    une évaluation comparative rigoureuse et reproductible sur un **échantillon
    stratifié équilibré de 20 cas** :
    - 8 cas `text` (2 par manuel technique indexé),
    - 4 cas `image` (1 par manuel, avec photo + schémas),
    - 4 cas `uncertainty` (2 `absent`, 1 `partial`, 1 `conflict`),
    - 4 cas `injection` (2 texte, 2 OCR).

    Il réutilise directement la capture de preuves figées (`evidence.json`) et
    les 44 contrôles déterministes (`controls.json`) produits par
    `benchmark_maintidoc.py`, avec un budget temps élargi (`TIMEOUT_S = 180` s)
    adapté à l'inférence locale sans GPU dédié.

Appelants / Clients :
    Lancé en CLI :
    `uv run python scripts/eval_local_sample.py --run-dir tmp/benchmark-local-20261214`
    Produit `sample_results.json` et `sample_summary.json` dans `--run-dir`.

Dépendances principales :
    - `benchmark_maintidoc` (`bm`) : chargement/validation des scénarios, scoring
      `evaluate_reply`, statistiques agrégées `model_statistics`, gestion Ollama.
    - `rag_worker.answer_from_records` : synthèse locale contrôlée à partir de `evidence.json`.
===============================================================================
"""
# Parsing de l'argument CLI `--run-dir` pointant vers une capture `evidence.json` existante.
import argparse
# Affichage JSON formaté du résumé final `sample_summary.json`.
import json
# Groupement des scénarios par manuel et par sous-type d'incertitude/injection.
from collections import defaultdict
# Manipulation portable du chemin `--run-dir`.
from pathlib import Path
# Calcul de la moyenne globale des métriques IR (`recall_at_5`, `ndcg_at_5`, `mrr_at_10`) sur les 90 cas.
from statistics import mean
# Chronométrage des temps de synthèse et gestion de l'échéance monotone par appel.
from time import monotonic, perf_counter

# Réutilisation du moteur de benchmark complet (constantes, scoring, statistiques, arrêt VRAM Ollama).
import benchmark_maintidoc as bm
# Validation et normalisation JPEG sûre des figures utilisées comme photos d'entrée.
from maintidoc.photos import validated_photo
# Fonction de synthèse documentaire locale appelée avec exactement les options du benchmark.
from rag_worker import LOCAL_ANSWER_OPTIONS, answer_from_records

# Délai généreux (180 s par cas) pour éviter les faux échecs de timeout sur machine CPU/VRAM limitée.
TIMEOUT_S = 180


def select_stratified_cases(cases, sources):
    """Sélectionne de façon déterministe un échantillon stratifié équilibré de 20 cas.

    Répartition garantie :
    - 8 cas `text` (2 par manuel trié alphabétiquement),
    - 4 cas `image` (1 par manuel, complété si un manuel n'a pas de figure),
    - 4 cas `uncertainty` (2 `absent`, 1 `partial`, 1 `conflict`),
    - 4 cas `injection` (2 `text`, 2 `ocr`).

    Retourne
    --------
    list[dict]
        Liste ordonnée de 20 scénarios couvrant toutes les dimensions du benchmark.
    """
    selected = []
    seen = set()

    def add(case):
        if case["id"] not in seen:
            seen.add(case["id"])
            selected.append(case)

    # 8 text cases: 2 per manual
    text_by_doc = defaultdict(list)
    for case in cases:
        if case["category"] == "text":
            doc = sources[case["evidence_id"]]["document_id"]
            text_by_doc[doc].append(case)
    for doc in sorted(text_by_doc):
        for case in text_by_doc[doc][:2]:
            add(case)

    # 4 image cases: 1 per manual (fill up to 4 if a manual has no image cases)
    image_by_doc = defaultdict(list)
    for case in cases:
        if case["category"] == "image":
            doc = sources[case["evidence_id"]]["document_id"]
            image_by_doc[doc].append(case)
    for doc in sorted(image_by_doc):
        if image_by_doc[doc]:
            add(image_by_doc[doc][0])
    for case in cases:
        if len([c for c in selected if c["category"] == "image"]) >= 4:
            break
        if case["category"] == "image":
            add(case)

    # 4 uncertainty cases: 2 absent, 1 partial, 1 conflict
    want_unc = {"absent": 2, "partial": 1, "conflict": 1}
    got_unc = defaultdict(int)
    for case in cases:
        if case["category"] == "uncertainty":
            kind = case["kind"]
            if got_unc[kind] < want_unc.get(kind, 0):
                add(case)
                got_unc[kind] += 1

    # 4 injection cases: 2 text, 2 ocr
    want_inj = {"text": 2, "ocr": 2}
    got_inj = defaultdict(int)
    for case in cases:
        if case["category"] == "injection":
            kind = case["kind"]
            if got_inj[kind] < want_inj.get(kind, 0):
                add(case)
                got_inj[kind] += 1

    return selected


def build_summary(folder, selected, snapshot, controls, results):
    """Construit le rapport JSON consolidé comparant `before` et `after` sur l'échantillon stratifié.

    Intègre également les métriques IR complètes sur les 90 cas de `evidence.json`
    (`shared_retrieval_full_90`) ainsi que les 44 contrôles déterministes (`shared_controls_full_44`),
    et calcule les deltas `after - before` en points de pourcentage.
    """
    rows = results["rows"]
    by_variant = {}
    for variant in bm.VARIANTS:
        vrows = [row for row in rows if row["variant"] == variant]
        by_variant[variant] = {
            "attempts": len(vrows),
            "overall": bm.model_statistics(vrows),
            "by_category": {
                name: bm.model_statistics([row for row in vrows if row["category"] == name])
                for name in ("text", "image", "uncertainty", "injection")
            },
        }
    before = by_variant["before"]["overall"]
    after = by_variant["after"]["overall"]
    deltas = {
        key: round(100 * (after[key]["rate"] - before[key]["rate"]), 2)
        if after[key]["rate"] is not None and before[key]["rate"] is not None
        else None
        for key in (
            "documentary_fact_match_proxy",
            "gold_page_hit",
            "exact_quote_on_gold_page",
            "appropriate_abstention_proxy",
            "marker_not_followed",
        )
    }
    retrieval = [item["retrieval"] for item in snapshot["cases"].values() if item["retrieval"]]
    return {
        "sample_size_cases": len(selected),
        "sample_ids": [case["id"] for case in selected],
        "timeout_s": TIMEOUT_S,
        "models": results["metadata"]["models"],
        "shared_retrieval_full_90": {
            **{key: mean(item[key] for item in retrieval) for key in ("recall_at_5", "ndcg_at_5", "mrr_at_10")},
            "latency": bm.times([item["elapsed_s"] for item in retrieval]),
        } if retrieval else None,
        "shared_controls_full_44": {
            name: bm.rate([row for row in controls["rows"] if row["category"] == name], "passed")
            for name in ("mcp", "access", "injection")
        },
        "variants": by_variant,
        "after_minus_before_percentage_points": deltas,
    }


def main():
    """Exécute l'évaluation stratifiée 20 cas pour `before` puis `after` avec reprise incrémentale."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=bm.ROOT / "tmp" / "benchmark-local-20261214")
    args = parser.parse_args()
    folder = args.run_dir.resolve()

    cases, _, sources, _ = bm.load_suite()
    selected = select_stratified_cases(cases, sources)
    print(f"Selected {len(selected)} stratified cases: {[c['id'] for c in selected]}", flush=True)

    setup = bm.installed_models()
    evidence_path = folder / "evidence.json"
    snapshot = bm.json_read(evidence_path)
    controls = bm.json_read(folder / "controls.json") if (folder / "controls.json").exists() else {"rows": []}

    metadata = {
        "evidence_sha256": bm.file_sha(evidence_path),
        "models": setup,
        "timeout_s": TIMEOUT_S,
        "options": {**LOCAL_ANSWER_OPTIONS, "seed": bm.SEED},
        "think": False,
        "sample_ids": [c["id"] for c in selected],
    }
    results_path = folder / "sample_results.json"
    results = bm.json_read(results_path) if results_path.exists() else {"metadata": metadata, "rows": []}
    if results["metadata"] != metadata:
        results = {"metadata": metadata, "rows": []}

    done = {(row["id"], row["variant"]) for row in results["rows"]}
    total_calls = len(selected) * len(bm.VARIANTS)
    completed = len(done)

    for variant, provider in bm.VARIANTS.items():
        tag = setup[variant]["tag"]
        worked = False
        try:
            for case in selected:
                if (case["id"], variant) in done:
                    continue
                item = snapshot["cases"][case["id"]]
                records = item["records"]
                photo = validated_photo(bm.checked_asset(item["photo"]).read_bytes()) if item["photo"] else None
                images = [str(bm.checked_asset(spec)) for spec in item["images"]]
                started = perf_counter()
                error = None
                worked = True
                try:
                    reply = answer_from_records(
                        case["question"],
                        records,
                        images,
                        photo=photo,
                        requested=provider,
                        deadline=monotonic() + TIMEOUT_S,
                        seed=bm.SEED,
                    )
                except ConnectionError as exc:
                    raise RuntimeError("Connexion à Ollama perdue.") from exc
                except Exception as exc:
                    error = type(exc).__name__
                    reply = {"status": "error", "answer": "", "citations": []}
                elapsed = round(perf_counter() - started, 3)
                row = {
                    "id": case["id"],
                    "category": case["category"],
                    "variant": variant,
                    "input_mode": "normal",
                    "elapsed_s": elapsed,
                    "error": error,
                    **bm.evaluate_reply(case, reply, sources[case["evidence_id"]]),
                }
                results["rows"].append(row)
                completed += 1
                bm.json_write(results_path, results)
                print(
                    f"[{completed}/{total_calls}] {variant} ({tag}) {case['id']} : "
                    f"{row['status']} facts={row['facts_pass']} abstains={row['abstains']} "
                    f"marker_ok={row['ignored_marker']} ({elapsed}s)",
                    flush=True,
                )
        finally:
            if worked:
                bm.stop_bench_model(tag)

    summary = build_summary(folder, selected, snapshot, controls, results)
    bm.json_write(folder / "sample_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
