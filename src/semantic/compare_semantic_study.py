"""Exploratory paired tests on Study; does not read Test or update models."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np

METRICS = ("nDCG@10", "MRR@10", "Recall@100")


def load_rows(folder, key):
    path = folder / "per_query.json"
    rows = json.loads(path.read_text())
    result = {}
    for row in rows:
        q = str(row["query_id"])
        if q in result:
            raise ValueError("Duplicate query ID")
        metrics = row[key]
        values = [float(metrics[k]) for k in METRICS]
        if not all(np.isfinite(v) and 0 <= v <= 1 + 1e-12 for v in values):
            raise ValueError("Invalid per-query metrics")
        result[q] = values
    if len(result) != 250:
        raise ValueError("Expected all 250 Study queries")
    return result, hashlib.sha256(path.read_bytes()).hexdigest()


def paired_test(differences, permutations=100000, bootstraps=10000, seed=42):
    d = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    observed = abs(float(d.mean()))
    extreme = 0
    for start in range(0, permutations, 1000):
        size = min(1000, permutations - start)
        signs = 2 * rng.integers(0, 2, size=(size, len(d))) - 1
        simulated = np.abs((signs * d).mean(axis=1))
        extreme += int(np.count_nonzero(simulated >= observed - 1e-14))
    means = []
    for start in range(0, bootstraps, 1000):
        size = min(1000, bootstraps - start)
        means.extend(d[rng.integers(0, len(d), size=(size, len(d)))].mean(axis=1))
    return {"mean_change": float(d.mean()), "p_two_sided": (extreme + 1) / (permutations + 1),
            "bootstrap_95_percent_ci": np.quantile(means, [.025, .975]).tolist(),
            "queries_improved": int(np.sum(d > 1e-12)),
            "queries_worsened": int(np.sum(d < -1e-12)),
            "queries_tied": int(np.sum(np.abs(d) <= 1e-12))}


def holm(rows, key="p_holm_six_tests"):
    running = 0.0
    for rank, row in enumerate(sorted(rows, key=lambda r: r["p_two_sided"])):
        running = max(running, min(1.0, (len(rows) - rank) * row["p_two_sided"]))
        row[key] = running


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["original", "semantic", "reranked"]:
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    original, h1 = load_rows(args.original, "metrics")
    semantic, h2 = load_rows(args.semantic, "metrics")
    reranked, h3 = load_rows(args.reranked, "teacher_metrics")
    before_rerank, _ = load_rows(args.reranked, "qwen_metrics")
    if not set(original) == set(semantic) == set(reranked) == set(before_rerank):
        raise ValueError("Query sets differ")
    for q in semantic:
        if not np.allclose(semantic[q], before_rerank[q], atol=1e-12, rtol=0):
            raise ValueError("Reranker baseline is not the supplied semantic run")
        if abs(semantic[q][2] - reranked[q][2]) > 1e-12:
            raise ValueError("Reranking changed candidate recall")
    for folder in [args.original, args.semantic]:
        report = json.loads((folder / "metrics.json").read_text())
        if not report.get("full_study_evaluation") or report.get("test_queries_used") is not False:
            raise ValueError("Expected full Study-only runs")
    rreport = json.loads((args.reranked / "summary.json").read_text())
    if rreport.get("evaluation_split") != "Study":
        raise ValueError("Reranker is not a Study run")
    ids = sorted(original)
    arrays = {name: np.array([rows[q] for q in ids]) for name, rows in
              [("original", original), ("semantic", semantic), ("reranked", reranked)]}
    tests = []
    for before, after in [("original", "semantic"), ("semantic", "reranked")]:
        for i, metric in enumerate(METRICS):
            row = paired_test(arrays[after][:, i] - arrays[before][:, i])
            row.update(comparison=f"{after} minus {before}", metric=metric,
                       before_mean=float(arrays[before][:, i].mean()),
                       after_mean=float(arrays[after][:, i].mean()))
            tests.append(row)
    holm(tests)
    report = {"split": "Study", "queries": 250, "seed": 42,
              "method": "Paired sign-flip randomization; absolute mean difference; Monte Carlo +1 correction",
              "permutations": 100000, "bootstrap_resamples": 10000,
              "multiple_testing": "Holm across these six comparisons only",
              "numpy_version": np.__version__,
              "sources": {"original": str(args.original.resolve()), "semantic": str(args.semantic.resolve()),
                          "reranked": str(args.reranked.resolve())},
              "per_query_sha256": {"original": h1, "semantic": h2, "reranked": h3},
              "tests": tests,
              "limitations": "Exploratory development-set analysis after inspecting aggregate results. Holm adjustment does not account for all prior model-selection experiments. Single training seed; intervals reflect query resampling, not training-run variability. No Test data used."}
    root = Path(__file__).resolve().parents[2]
    output = root / "results/semantic_significance" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("Saved to:", output)


