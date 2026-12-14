import argparse
import hashlib
import json
import math
import os
import random
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


from src.qwen.evaluate_qwen import read_qrels, calculate_metrics, average_metrics

TEACHER = "cross-encoder/ms-marco-MiniLM-L6-v2"
SEED = 42
BATCH_SIZE = 16
MAX_PAIR_TOKENS = 512


def save_json(path, value):
    path.write_text(
        json.dumps(value, indent=2), encoding="utf-8"
    )


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--split", choices=["Train", "Study", "Test"], default="Study")
    parser.add_argument("--qrels", type=Path, help="Required for Test")
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    split = args.split
    if bool(args.qrels) != (split == "Test"):
        parser.error("--qrels is required exclusively for Test.")
    sample_size = 2000 if split == "Train" else 250

    for name in ("IR_DATA_DIR", "HF_HOME"):
        if not os.environ.get(name):
            raise SystemExit("Use ./run.sh with the corresponding command.")

    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable.")

    torch.set_num_threads(4)
    torch.manual_seed(SEED)

    data = Path(os.environ["IR_DATA_DIR"])
    candidate_dir = args.candidates.resolve()
    run_path = candidate_dir / "run.tsv"

    candidate_report = json.loads(
        (candidate_dir / "metrics.json").read_text()
    )
    if candidate_report.get("identifier_scheme") not in (None, "hierarchical_kmeans_v1"):
        raise ValueError("Unknown candidate identifier scheme.")
    semantic = candidate_report.get("identifier_scheme") == "hierarchical_kmeans_v1"
    if split == "Test" and not semantic:
        raise ValueError("Expected semantic Test candidates.")
    provenance = {}
    if semantic:
        if not candidate_report.get("mapping_sha256"):
            raise ValueError("Missing semantic mapping provenance.")
        provenance = {key: candidate_report[key] for key in ("identifier_scheme", "mapping_sha256")}
    if candidate_report.get("test_queries_used") is not (split == "Test"):
        raise ValueError("Candidate Test flag disagrees with split.")
    if candidate_report.get("evaluation_split", "Study") != split:
        raise ValueError("Candidate split mismatch.")
    if not candidate_report.get(f"full_{split.lower()}_evaluation"):
        raise ValueError(f"Use the complete {split} candidate run.")
    if candidate_report.get("queries_evaluated") != sample_size:
        raise ValueError(f"Expected {sample_size} {split} queries.")

    topics = data / f"{split}.json"
    judgments = args.qrels or data / f"{split}_paper_qrel.tsv"
    queries = json.loads(topics.read_text())
    query_map = {str(row["query_id"]): row["query"] for row in queries}
    if len(query_map) != len(queries) or len(queries) != sample_size:
        raise ValueError(f"Expected {sample_size} unique {split} queries.")
    qrels = read_qrels(judgments)
    if split == "Test":
        if set(qrels) != set(query_map) or candidate_report.get("test_qrels_sha256") != sha256(judgments):
            raise ValueError("Test qrels mismatch.")
        if candidate_report.get("test_topics_sha256") != sha256(topics):
            raise ValueError("Test topics mismatch.")
    selected_ids = sorted(query_map)
    # Preserve the recorded order for each reranking experiment.
    if semantic or split != "Train":
        selected_ids = random.Random(SEED).sample(selected_ids, sample_size)
    selected_set = set(selected_ids)
    candidates = defaultdict(list)

    with run_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 6:
                raise ValueError(f"Invalid run row: {line_number}")

            query_id, _, paper_id, rank, score, _ = fields
            if query_id not in selected_set:
                raise ValueError(f"Unexpected query ID: {query_id}")

            score = float(score)
            if not math.isfinite(score):
                raise ValueError("Non-finite candidate score.")

            candidates[query_id].append({
                "paper_id": paper_id,
                "qwen_rank": int(rank),
                "qwen_score": score,
            })

    for query_id in selected_ids:
        rows = sorted(
            candidates[query_id], key=lambda row: row["qwen_rank"]
        )
        if len(rows) != 100:
            raise ValueError(f"Expected 100 candidates for {query_id}")
        if [row["qwen_rank"] for row in rows] != list(range(1, 101)):
            raise ValueError(f"Invalid candidate ranks for {query_id}")
        if len({row["paper_id"] for row in rows}) != 100:
            raise ValueError(f"Duplicate candidate IDs for {query_id}")
        if not any(grade >= 1 for grade in qrels.get(query_id, {}).values()):
            raise ValueError(f"Missing positive qrels for {query_id}")
        candidates[query_id] = rows

    recomputed = average_metrics([
        {"metrics": calculate_metrics([r["paper_id"] for r in candidates[q]], qrels[q])}
        for q in selected_ids
    ])
    for metric, value in recomputed.items():
        if not math.isclose(value, candidate_report["metrics"][metric], abs_tol=1e-10, rel_tol=0):
            raise ValueError(f"Candidate metrics do not match saved report: {metric}")

    needed_ids = {
        row["paper_id"]
        for rows in candidates.values()
        for row in rows
    }
    collection = data / "JSON Files"
    if not collection.is_dir():
        raise ValueError(f"Collection directory not found: {collection}")

    if any(not re.fullmatch(r"[0-9]{4}\.[0-9]{4,5}(?:v[0-9]+)?", p) for p in needed_ids):
        raise ValueError("Candidate run must contain arXiv IDs, not semantic IDs.")
    print(f"Verified all {sample_size} queries and original candidate metrics: {recomputed}", flush=True)
    print(f"Loading {len(needed_ids):,} candidate papers...", flush=True)
    paper_text = {}
    corpus_digest = hashlib.sha256()

    for number, paper_id in enumerate(sorted(needed_ids), start=1):
        path = collection / f"{paper_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Candidate paper file missing: {path}")

        paper = json.loads(path.read_text(encoding="utf-8"))
        if str(paper.get("paper_id")) != paper_id:
            raise ValueError(f"Paper ID mismatch in {path.name}")

        title = paper.get("title", "")
        abstract = paper.get("abstract", "")
        if not isinstance(title, str) or not isinstance(abstract, str):
            raise ValueError(f"Unexpected text format for {paper_id}")

        text = title.strip() + "\n" + abstract.strip()
        if not text.strip():
            raise ValueError(f"Empty title and abstract for {paper_id}")

        paper_text[paper_id] = text
        corpus_digest.update(
            json.dumps([paper_id, text], ensure_ascii=False).encode("utf-8")
        )
        corpus_digest.update(b"\n")

        if number % 1000 == 0:
            print(f"Loaded {number:,} papers", flush=True)

    project = Path(__file__).resolve().parents[2]
    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    suffix = "train_scores" if split == "Train" else split.lower()
    experiment = ("teacher_semantic_" if semantic else "teacher_") + suffix
    results = project / "results" / experiment / run_id
    results.mkdir(parents=True, exist_ok=False)

    settings = {
        "teacher": TEACHER,
        **provenance,
        "candidate_directory": str(candidate_dir),
        "student_checkpoint": candidate_report["checkpoint"],
        "candidate_run_sha256": sha256(run_path),
        f"{split.lower()}_queries_sha256": sha256(topics),
        f"{split.lower()}_qrels_sha256": sha256(judgments),
        "candidate_title_abstract_sha256": corpus_digest.hexdigest(),
        "seed": SEED,
        "query_ids": selected_ids,
        "queries": sample_size,
        "candidates_per_query": 100,
        "paper_fields": ["title", "abstract"],
        "maximum_pair_tokens": MAX_PAIR_TOKENS,
        "truncation": "longest_first",
        "batch_size": BATCH_SIZE,
        "dtype": "float32",
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "study_used": split == "Study",
        "test_used": split == "Test",
        "qrels_used_as_teacher_input": False,
    }
    save_json(results / "config.json", settings)

    print(f"Loading teacher: {TEACHER}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(TEACHER)
    model = AutoModelForSequenceClassification.from_pretrained(
        TEACHER, dtype=torch.float32
    ).to("cuda")
    model.eval()

    if model.config.num_labels != 1:
        raise ValueError("Expected one relevance logit per pair.")

    comparisons = []

    with (
        (results / "teacher_scores.jsonl").open(
            "w", encoding="utf-8"
        ) as score_file,
        (results / "teacher_run.tsv").open(
            "w", encoding="utf-8"
        ) as run_file,
    ):
        for number, query_id in enumerate(selected_ids, start=1):
            question = query_map[query_id]
            rows = candidates[query_id]
            scores = []

            for start in range(0, len(rows), BATCH_SIZE):
                batch_rows = rows[start:start + BATCH_SIZE]
                features = tokenizer(
                    [question] * len(batch_rows),
                    [paper_text[row["paper_id"]] for row in batch_rows],
                    padding=True,
                    truncation="longest_first",
                    max_length=MAX_PAIR_TOKENS,
                    return_tensors="pt",
                ).to("cuda")

                with torch.inference_mode():
                    logits = model(**features).logits.reshape(-1)

                if not torch.isfinite(logits).all():
                    raise RuntimeError("Non-finite teacher score.")
                scores.extend(logits.cpu().tolist())

            scored = [
                {**row, "teacher_score": score}
                for row, score in zip(rows, scores)
            ]
            ranked = sorted(
                scored,
                key=lambda row: (-row["teacher_score"], row["paper_id"]),
            )
            teacher_ranks = {
                row["paper_id"]: rank
                for rank, row in enumerate(ranked, start=1)
            }

            for row in scored:
                score_file.write(json.dumps({
                    "query_id": query_id,
                    **row,
                    "teacher_rank": teacher_ranks[row["paper_id"]],
                }) + "\n")

            for rank, row in enumerate(ranked, start=1):
                run_file.write(
                    f"{query_id}\tQ0\t{row['paper_id']}\t{rank}\t"
                    f"{row['teacher_score']:.9f}\tminilm_teacher\n"
                )

            qwen_ids = [row["paper_id"] for row in rows]
            teacher_ids = [row["paper_id"] for row in ranked]
            qwen_metrics = calculate_metrics(qwen_ids, qrels[query_id])
            teacher_metrics = calculate_metrics(teacher_ids, qrels[query_id])

            if not math.isclose(
                qwen_metrics["Recall@100"],
                teacher_metrics["Recall@100"],
                abs_tol=1e-12,
            ):
                raise RuntimeError("Reranking changed candidate recall.")

            comparisons.append({
                "query_id": query_id,
                "query": question,
                "qwen_metrics": qwen_metrics,
                "teacher_metrics": teacher_metrics,
                "ndcg_change": (
                    teacher_metrics["nDCG@10"] - qwen_metrics["nDCG@10"]
                ),
                "qwen_top_10": qwen_ids[:10],
                "teacher_top_10": teacher_ids[:10],
            })

            save_json(results / "per_query.json", comparisons)
            score_file.flush()
            run_file.flush()

            if number % 10 == 0:
                print(
                    f"Reranked {number}/{sample_size} queries",
                    flush=True,
                )

    final_qwen = average_metrics([{"metrics": row["qwen_metrics"]} for row in comparisons])
    for metric, value in final_qwen.items():
        if not math.isclose(value, recomputed[metric], abs_tol=1e-12, rel_tol=0):
            raise RuntimeError("Original ranking metrics changed during reranking.")
    summary = {
        "teacher": TEACHER,
        **provenance,
        "evaluation_split": split,
        "queries": len(comparisons),
        "candidates_per_query": 100,
        "qwen_metrics": average_metrics([
            {"metrics": row["qwen_metrics"]} for row in comparisons
        ]),
        "teacher_metrics": average_metrics([
            {"metrics": row["teacher_metrics"]} for row in comparisons
        ]),
        "queries_with_higher_teacher_ndcg": sum(
            row["ndcg_change"] > 1e-12 for row in comparisons
        ),
        "queries_with_lower_teacher_ndcg": sum(
            row["ndcg_change"] < -1e-12 for row in comparisons
        ),
        "queries_with_equal_ndcg": sum(
            abs(row["ndcg_change"]) <= 1e-12 for row in comparisons
        ),
        "model_parameters_changed": False,
        "candidate_run_sha256": settings["candidate_run_sha256"],
        "test_queries_used": split == "Test",
        "test_queries_used_for_training": False,
        "method": "Qwen retrieval followed by cross-encoder reranking; no distillation",
        "results_directory": str(results),
        "limitations": (
            f"{split} reranking only. No model training performed. "
            "Teacher pretrained on MS MARCO, not the course collection. "
            "Teacher sees title and abstract with a different token budget "
            "from Qwen. Unjudged papers are treated as nonrelevant. "
            "Qwen and teacher scores are not directly comparable. "
            "No claim that this teacher is stronger than Qwen."
        ),
    }
    if split == "Test":
        summary["evaluation_context"] = "Semantic pipeline selected on Study after earlier-model Test inspection."
    save_json(results / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved to: {results}", flush=True)


