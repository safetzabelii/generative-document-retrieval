"""Portable entry point; review, BM25, preparation and scoring use stdlib only."""
import argparse
import collections
import json
import math
import os
import sqlite3
import sys
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


COMMANDS = {
    "analysis": ("analysis.final_analysis", "Rebuild tables, paired tests and examples"),
    "checks": ("analysis.checks", "Check candidate overlap and oracle ranking"),
    "significance": ("semantic.compare_semantic_study", "Compare Study retrieval and reranking"),
    "prepare": ("data.prepare_server_data", "Build original training examples"),
    "build-semantic": ("semantic.build_semantic_ids", "Build or reuse semantic IDs"),
    "train-semantic": ("qwen.train_qwen", "Train Qwen on semantic IDs"),
    "evaluate-semantic": ("qwen.evaluate_qwen", "Score semantic Qwen on Study, Test or Train"),
    "rerank": ("distillation.rerank", "Rerank Qwen candidates with MiniLM"),
    "train-qwen": ("qwen.train_qwen", "Train original IDs or continue training"),
    "evaluate-qwen": ("qwen.evaluate_qwen", "Score original Qwen on Study or Train"),
    "generate-test": ("qwen.evaluate_qwen", "Generate original Qwen Test rankings without qrels"),
    "diagnose-qwen": ("diagnostics.diagnose_qwen_documents", "Measure document ID memorization"),
    "train-t5": ("t5.train_cuda_retriever", "Train T5"),
    "evaluate-t5": ("t5.evaluate_generative", "Evaluate T5 on Study"),
    "index-t5": ("t5.train_indexing_emphasis", "Continue T5 with more document examples"),
    "distill-qwen": ("distillation.train_qwen_distillation_pilot", "Run an original-ID pilot arm"),
    "prepare-pairs": ("semantic.prepare_semantic_distillation", "Audit semantic teacher pairs"),
    "distill-semantic": ("semantic.train_semantic_distillation", "Run a semantic-ID pilot arm"),
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def score_run(run, topics, qrels):
    queries = read_json(topics)
    ids = [str(q["query_id"]) for q in queries]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Topics must contain unique query IDs and cannot be empty.")
    judgments = {}
    for line in Path(qrels).read_text().splitlines():
        if not line.strip():
            continue
        q, _, doc, grade = line.split()
        grade = int(grade)
        if grade < 0:
            raise ValueError("Negative judgments are not supported.")
        group = judgments.setdefault(q, {})
        group[doc] = max(grade, group.get(doc, grade))
    if set(ids) != set(judgments):
        raise ValueError("Qrels query IDs must exactly match topics. Use matching paper qrels.")
    ranked = collections.defaultdict(dict)
    seen = collections.defaultdict(set)
    for line in Path(run).read_text().splitlines():
        if not line.strip():
            continue
        q, _, doc, rank, score, _ = line.split()
        rank = int(rank)
        if q not in judgments or rank < 1 or not math.isfinite(float(score)):
            raise ValueError("Invalid query, rank or score in run.")
        if rank in ranked[q] or doc in seen[q]:
            raise ValueError("Duplicate rank or document in run.")
        ranked[q][rank] = doc
        seen[q].add(doc)
    per_query = []
    for q in ids:
        ranks = ranked[q]
        if sorted(ranks) != list(range(1, len(ranks) + 1)):
            raise ValueError(f"Non-contiguous ranks for {q}")
        docs = [ranks[i] for i in sorted(ranks)]
        gold = judgments[q]
        relevant = {d for d, g in gold.items() if g >= 1}
        dcg = lambda gs: sum(g / math.log2(i + 2) for i, g in enumerate(gs))
        ideal = dcg(sorted(gold.values(), reverse=True)[:10])
        per_query.append({
            "query_id": q,
            "nDCG@10": dcg([gold.get(d, 0) for d in docs[:10]]) / ideal if ideal else 0.0,
            "MRR@10": next((1 / i for i, d in enumerate(docs[:10], 1) if d in relevant), 0.0),
            "Recall@100": len(set(docs[:100]) & relevant) / len(relevant) if relevant else 0.0,
        })
    return {
        "queries": len(ids),
        "queries_without_results": sum(not ranked[q] for q in ids),
        "queries_without_positive_judgments": sum(not any(g > 0 for g in judgments[q].values()) for q in ids),
        "metrics": {k: sum(r[k] for r in per_query) / len(ids) for k in ("nDCG@10", "MRR@10", "Recall@100")},
        "ndcg_gain": "linear", "binary_relevance_threshold": 1,
        "unjudged_documents": "treated as nonrelevant",
        "duplicate_judgments": "maximum grade",
        "no_positive_judgments": "included with zero metrics",
        "per_query": per_query,
    }


def environment(args):
    env = os.environ.copy()
    storage = Path(args.storage).expanduser().resolve()
    env.update(IR_DATA_DIR=str(Path(args.data).expanduser().resolve()),
               IR_PROJECT_STORAGE=str(storage))
    env.setdefault("IR_PROCESSED_DIR", str(storage / "processed"))
    env.setdefault("IR_CHECKPOINT_DIR", str(storage / "checkpoints"))
    env.setdefault("HF_HOME", str(storage / "huggingface"))
    return env


def launch(command, options, env):
    os.environ.update(env)
    if command in ("analysis", "checks"):
        options = ["--data", env["IR_DATA_DIR"], *options]
    elif command == "significance" and not options:
        study = ROOT / "results/study"
        options = ["--original", str(study / "qwen_selected"),
                   "--semantic", str(study / "semantic_selected"),
                   "--reranked", str(study / "semantic_reranked")]
    if command == "prepare" and options:
        if options in (["--help"], ["-h"]):
            print("Usage: ./run.sh [--data DIR] [--storage DIR] prepare")
            return
        raise SystemExit("prepare takes no extra arguments")
    if command == "prepare" or (command.startswith("train-") and not {"-h", "--help"}.intersection(options)):
        for key in ("IR_PROCESSED_DIR", "IR_CHECKPOINT_DIR", "HF_HOME"):
            Path(env[key]).mkdir(parents=True, exist_ok=True)
    sys.argv = ["./run.sh " + command, *options]
    module = import_module("src." + COMMANDS[command][0])
    if command in ("train-semantic", "train-qwen"):
        return module.main(semantic=command == "train-semantic")
    if command in ("evaluate-semantic", "evaluate-qwen", "generate-test"):
        return module.main(semantic=command == "evaluate-semantic", generation_only=command == "generate-test")
    return module.main()


def main():
    parser = argparse.ArgumentParser(
        prog="./run.sh", description="Inspect saved runs or reproduce the paper experiments.",
        epilog="Use ./run.sh COMMAND --help for options. Run ./run.sh tests for CPU tests.",
    )
    parser.add_argument("--data", default=os.environ.get("IR_DATA_DIR", str(ROOT / "data/raw")))
    parser.add_argument("--storage", default=os.environ.get("IR_PROJECT_STORAGE", str(ROOT / "artifacts")))
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    check = sub.add_parser("check", help="Check course files, paths and optional CUDA environment")
    check.add_argument("--gpu", action="store_true")
    sub.add_parser("reproduce", help="Run all three paper analyses on CPU")
    sub.add_parser("review", help="Print saved results; no GPU or dataset required")
    bm = sub.add_parser("bm25", help="Build or run the existing BM25 implementation")
    bm.add_argument("--fields", choices=["abstract", "full"], default="full")
    bm.add_argument("--split", choices=["Study", "Test"], default="Study")
    bm.add_argument("--rebuild", action="store_true")
    for name, (_, description) in COMMANDS.items():
        sub.add_parser(name, add_help=False, allow_abbrev=False, help=description)
    sc = sub.add_parser("score", help="Score saved TREC rankings using matching topics and qrels")
    sc.add_argument("--run", type=Path, required=True)
    sc.add_argument("--topics", type=Path, required=True)
    sc.add_argument("--qrels", type=Path, required=True)
    sc.add_argument("--output", type=Path, required=True)
    args, options = parser.parse_known_args()
    env = environment(args)
    if args.command in COMMANDS:
        try:
            return launch(args.command, options, env)
        except ModuleNotFoundError as error:
            if error.name in {"torch", "transformers", "sklearn", "numpy"}:
                setup = "./install.sh" if error.name == "numpy" else "./install.sh --cuda"
                raise SystemExit(f"Missing {error.name}. Run {setup} first.") from error
            raise
    if options:
        parser.error("Unexpected arguments: " + " ".join(options))
    if args.command == "reproduce":
        for command in ("analysis", "significance", "checks"):
            print(f"Running {command}...", flush=True)
            launch(command, [], env)
        return
    if args.command == "review":
        for split in ("study", "test"):
            print(f"\n{split.title()}   |   saved paper results")
            print(f"{'System':36} {'nDCG@10':>10} {'MRR@10':>10} {'Recall@100':>12}")
            for folder in sorted((ROOT / "results" / split).iterdir()):
                if not folder.is_dir():
                    continue
                paths = list(folder.glob("*metrics.json")) or list(folder.glob("summary.json"))
                if paths:
                    report = read_json(paths[0])
                    metrics = report.get("metrics") or report["teacher_metrics"]
                    print(f"{folder.name:36} {metrics['nDCG@10']:10.4f} "
                          f"{metrics['MRR@10']:10.4f} {metrics['Recall@100']:12.4f}")
        return
    if args.command == "check":
        for key in ["IR_DATA_DIR", "IR_PROCESSED_DIR", "IR_CHECKPOINT_DIR", "HF_HOME"]:
            print(f"{key}: {env[key]}")
        raw = Path(env["IR_DATA_DIR"])
        required = ["Train.json", "Study.json", "Test.json", "Train_paper_qrel.tsv", "Study_paper_qrel.tsv", "JSON Files"]
        missing = [name for name in required if not (raw / name).exists()]
        for name in required:
            print(("MISSING " if name in missing else "OK ") + name)
        with sqlite3.connect(":memory:") as con:
            con.execute("CREATE VIRTUAL TABLE probe USING fts5(text)")
        print("SQLite FTS5: OK")
        if not (raw / "Test_paper_qrels.tsv").is_file():
            print("Test scoring and analysis require Test_paper_qrels.tsv.")
        if args.gpu:
            import torch
            import transformers
            print("PyTorch:", torch.__version__, "Transformers:", transformers.__version__)
            if not torch.cuda.is_available():
                raise SystemExit("Neural scripts require an NVIDIA CUDA GPU. BM25/review/scoring work on CPU.")
            print("GPU:", torch.cuda.get_device_name(0))
        if missing:
            raise SystemExit("Set --data to the course data directory.")
        return
    if args.command == "score":
        report = score_run(args.run, args.topics, args.qrels)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(json.dumps(report["metrics"], indent=2))
        return
    if args.command == "bm25":
        name = "bm25_full_text" if args.fields == "full" else "bm25_baseline"
        from src.baselines import bm25
        raw = Path(env["IR_DATA_DIR"])
        index_dir = Path(env["IR_PROJECT_STORAGE"]) / "indexes"
        index_dir.mkdir(parents=True, exist_ok=True)
        database = index_dir / (name + ".sqlite")
        if args.rebuild or not database.exists():
            bm25.build_index(raw, database, args.fields == "full")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        out = ROOT / "results" / f"{name}_{args.split.lower()}" / stamp
        out.mkdir(parents=True, exist_ok=False)
        topics = raw / f"{args.split}.json"
        queries = read_json(topics)
        ids = [str(q["query_id"]) for q in queries]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("Empty or duplicate query IDs")
        with sqlite3.connect(database) as con, (out / "run.tsv").open("w") as f:
            for number, q in enumerate(queries, 1):
                for rank, (doc, _, score) in enumerate(bm25.search(con, q["query"], limit=100), 1):
                    f.write(f"{q['query_id']}\tQ0\t{doc}\t{rank}\t{-score:.12g}\t{name}\n")
                if number % 25 == 0:
                    print(f"Ranked {number}/{len(queries)} queries", flush=True)
        report = {"system": name, "split": args.split, "queries": len(queries), "effectiveness_evaluated": False}
        if args.split == "Study":
            report.update(score_run(out / "run.tsv", topics, raw / "Study_paper_qrel.tsv"))
            report["effectiveness_evaluated"] = True
        (out / "summary.json").write_text(json.dumps(report, indent=2))
        print("Results:", out)
        if "metrics" in report:
            print(json.dumps(report["metrics"], indent=2))
        return
