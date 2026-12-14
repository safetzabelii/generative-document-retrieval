import argparse
import csv
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path


TOP_K = 100


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_qrels(path):
    judgments = {}

    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue

            columns = line.split()
            if len(columns) != 4:
                raise ValueError(
                    f"Invalid judgment at {path}:{line_number}"
                )

            query_id, _, paper_id, grade = columns
            grade = int(grade)

            current = judgments.setdefault(query_id, {})

            # Match our documented maximum-grade duplicate policy.
            current[paper_id] = max(
                grade, current.get(paper_id, grade)
            )

    return judgments


def calculate_metrics(ranked_ids, judgments):
    relevant = {
        paper_id
        for paper_id, grade in judgments.items()
        if grade > 0
    }

    reciprocal_rank = next(
        (
            1 / rank
            for rank, paper_id in enumerate(ranked_ids[:10], 1)
            if paper_id in relevant
        ),
        0.0,
    )

    recall = (
        len(set(ranked_ids[:100]) & relevant) / len(relevant)
        if relevant
        else 0.0
    )

    def dcg(grades):
        return sum(
            grade / math.log2(rank + 1)
            for rank, grade in enumerate(grades, 1)
        )

    actual = dcg([
        judgments.get(paper_id, 0)
        for paper_id in ranked_ids[:10]
    ])
    ideal = dcg(
        sorted(judgments.values(), reverse=True)[:10]
    )

    return {
        "nDCG@10": actual / ideal if ideal else 0.0,
        "MRR@10": reciprocal_rank,
        "Recall@100": recall,
    }


def average_metrics(rows):
    if not rows:
        return None

    return {
        metric: sum(row[metric] for row in rows) / len(rows)
        for metric in ("nDCG@10", "MRR@10", "Recall@100")
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of queries for a pipeline test.",
    )
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive.")

    for name in ("IR_DATA_DIR", "HF_HOME"):
        if not os.environ.get(name):
            raise SystemExit(
                f"Missing {name}. Use ./run.sh with the corresponding command."
            )

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable.")

    checkpoint = args.checkpoint.resolve()
    if not (checkpoint / "checkpoint_complete.json").exists():
        raise ValueError(
            "This checkpoint has no completion marker. "
            "Choose a completed checkpoint from ./run.sh train-t5 or ./run.sh index-t5."
        )

    config = read_json(checkpoint / "experiment_config.json")
    max_input_length = config["max_input_length"]

    paper_ids = read_json(checkpoint / "paper_ids.json")
    valid_ids = set(paper_ids)

    if len(valid_ids) != len(paper_ids):
        raise ValueError("Duplicate IDs in checkpoint paper_ids.json.")

    if len(valid_ids) < TOP_K:
        raise ValueError("Collection is smaller than requested TOP_K.")

    raw = Path(os.environ["IR_DATA_DIR"])
    queries = read_json(raw / "Study.json")
    qrels = load_qrels(raw / "Study_paper_qrel.tsv")
    train_qrels = load_qrels(raw / "Train_paper_qrel.tsv")

    query_ids = [str(query["query_id"]) for query in queries]

    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Duplicate Study query IDs.")

    if set(query_ids) != set(qrels):
        raise ValueError("Study queries and qrels do not match.")

    judged_ids = {
        paper_id
        for judgments in qrels.values()
        for paper_id in judgments
    }

    if judged_ids - valid_ids:
        raise ValueError("Some Study judgments refer to unknown papers.")

    # Used only to group evaluation results by supervision coverage.
    supervised_papers = {
        paper_id
        for judgments in train_qrels.values()
        for paper_id, grade in judgments.items()
        if grade > 0
    }

    total_study_queries = len(queries)
    if args.limit is not None:
        queries = queries[:args.limit]

    project = Path(__file__).resolve().parents[2]
    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    output_dir = (
        project / "results" / "generative_study"
        / f"{checkpoint.name}_{run_id}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    torch.set_num_threads(4)
    torch.manual_seed(42)

    print(f"Checkpoint: {checkpoint}", flush=True)
    print(f"Candidate papers: {len(valid_ids):,}", flush=True)
    print(f"Study queries: {len(queries)}", flush=True)
    print(f"Beam width: {TOP_K}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint,
        use_fast=True,
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        checkpoint,
    ).to(device="cuda", dtype=torch.float32)
    model.eval()

    start_token = model.config.decoder_start_token_id
    eos_token = tokenizer.eos_token_id

    if start_token is None or eos_token is None:
        raise ValueError("Missing decoder start or EOS token.")

    # Build allowed token continuations from every valid paper ID.
    # This contains IDs only, not relevance judgments.
    allowed = {}
    sequence_to_id = {}
    max_new_tokens = 0

    for paper_id in sorted(valid_ids):
        target_tokens = tokenizer(
            paper_id,
            add_special_tokens=False,
        )["input_ids"]

        sequence = tuple(
            [start_token] + target_tokens + [eos_token]
        )

        if sequence in sequence_to_id:
            raise ValueError(
                "Different paper IDs have identical token sequences."
            )

        sequence_to_id[sequence] = paper_id
        max_new_tokens = max(
            max_new_tokens, len(sequence) - 1
        )

        for position in range(1, len(sequence)):
            prefix = sequence[:position]
            allowed.setdefault(prefix, set()).add(
                sequence[position]
            )

        allowed.setdefault(sequence, set()).add(eos_token)

    allowed = {
        prefix: sorted(tokens)
        for prefix, tokens in allowed.items()
    }

    def allowed_tokens(batch_id, generated):
        prefix = tuple(generated.tolist())
        tokens = allowed.get(prefix)

        if tokens is None:
            raise RuntimeError("Decoder encountered an invalid ID prefix.")

        return tokens

    def decode_paper_id(sequence):
        tokens = sequence.tolist()

        if eos_token not in tokens[1:]:
            raise RuntimeError("Generated ID did not terminate.")

        end = tokens.index(eos_token, 1)
        key = tuple(tokens[:end + 1])
        paper_id = sequence_to_id.get(key)

        if paper_id is None:
            raise RuntimeError("Generated an unknown document ID.")

        return paper_id

    per_query = []
    torch.cuda.reset_peak_memory_stats()
    run_path = output_dir / "run.tsv"

    print("\nRetrieving...", flush=True)

    with run_path.open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle, delimiter="\t")

        with torch.inference_mode():
            for number, query in enumerate(queries, 1):
                query_id = str(query["query_id"])
                query_text = "retrieve: " + query["query"].strip()

                torch.cuda.synchronize()
                started = time.perf_counter()

                inputs = tokenizer(
                    query_text,
                    truncation=True,
                    max_length=max_input_length,
                    return_tensors="pt",
                ).to("cuda")

                generated = model.generate(
                    **inputs,
                    do_sample=False,
                    num_beams=TOP_K,
                    num_return_sequences=TOP_K,
                    max_new_tokens=max_new_tokens,
                    prefix_allowed_tokens_fn=allowed_tokens,
                    length_penalty=0.0,
                    early_stopping=True,
                    use_cache=True,
                    renormalize_logits=False,
                    return_dict_in_generate=True,
                    output_scores=True,
                )

                scores = generated.sequences_scores.detach().cpu().tolist()
                ranked = [
                    (decode_paper_id(sequence), score)
                    for sequence, score in zip(
                        generated.sequences, scores
                    )
                ]

                if any(not math.isfinite(score) for _, score in ranked):
                    raise RuntimeError("Non-finite generation score.")

                ranked.sort(key=lambda item: (-item[1], item[0]))
                ranked_ids = [paper_id for paper_id, _ in ranked]

                if len(ranked_ids) != TOP_K:
                    raise RuntimeError("Did not retrieve 100 results.")

                if len(set(ranked_ids)) != len(ranked_ids):
                    raise RuntimeError("Duplicate IDs in ranked results.")

                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started

                for rank, (paper_id, score) in enumerate(ranked, 1):
                    writer.writerow([
                        query_id,
                        "Q0",
                        paper_id,
                        rank,
                        score,
                        "t5_small_constrained",
                    ])

                metrics = calculate_metrics(
                    ranked_ids, qrels[query_id]
                )

                relevant = {
                    paper_id
                    for paper_id, grade in qrels[query_id].items()
                    if grade > 0
                }

                if not relevant:
                    coverage = "no_positive_judgments"
                elif relevant <= supervised_papers:
                    coverage = "all_relevant_papers_supervised"
                elif relevant & supervised_papers:
                    coverage = "some_relevant_papers_supervised"
                else:
                    coverage = "no_relevant_papers_supervised"

                per_query.append({
                    "query_id": query_id,
                    "difficulty": query.get("label"),
                    "training_coverage_group": coverage,
                    "retrieval_seconds": elapsed,
                    **metrics,
                })

                print(
                    f"{number}/{len(queries)} | "
                    f"query={query_id} | "
                    f"nDCG@10={metrics['nDCG@10']:.4f} | "
                    f"time={elapsed:.2f}s",
                    flush=True,
                )
                handle.flush()

                # Preserve completed per-query metrics if interrupted.
                write_json(
                    output_dir / "per_query.json",
                    per_query,
                )
                del generated, inputs

    groups = {}
    for row in per_query:
        groups.setdefault(
            row["training_coverage_group"], []
        ).append(row)

    report = {
        "checkpoint": str(checkpoint),
        "collection_papers": len(valid_ids),
        "queries_evaluated": len(per_query),
        "full_study_evaluation": (
            len(per_query) == total_study_queries
        ),
        "metrics": average_metrics(per_query),
        "by_training_coverage": {
            name: {
                "queries": len(rows),
                "metrics": average_metrics(rows),
            }
            for name, rows in groups.items()
        },
        "mean_retrieval_seconds": (
            sum(row["retrieval_seconds"] for row in per_query)
            / len(per_query)
        ),
        "peak_allocated_gpu_gib": (
            torch.cuda.max_memory_allocated() / 1024**3
        ),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "max_input_tokens": max_input_length,
        "beam_width": TOP_K,
        "results_per_query": TOP_K,
        "length_penalty": 0.0,
        "renormalize_logits": False,
        "decoding": "beam search restricted to valid paper IDs",
        "ndcg_gain": "linear",
        "binary_relevance_threshold": 1,
        "unjudged_documents": "treated as nonrelevant",
        "test_queries_used": False,
       
    }

    write_json(output_dir / "metrics.json", report)

    print("\nEvaluation completed:")
    print(json.dumps(report, indent=2))
    print(f"\nResults saved to: {output_dir}")


