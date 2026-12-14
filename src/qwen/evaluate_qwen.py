import argparse
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def save_json(path, value):
    path.write_text(
        json.dumps(value, indent=2), encoding="utf-8"
    )


def read_qrels(path):
    judgments = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 4:
                raise ValueError(
                    f"Expected four qrel columns at line {line_number}"
                )
            query_id, _, paper_id, grade = fields
            grade = int(grade)
            if grade < 0:
                raise ValueError("Negative relevance grade.")
            pair = (query_id, paper_id)
            judgments[pair] = max(grade, judgments.get(pair, grade))

    grouped = defaultdict(dict)
    for (query_id, paper_id), grade in judgments.items():
        grouped[query_id][paper_id] = grade
    return dict(grouped)


def calculate_metrics(ranking, judgments):
    relevant = {
        paper_id for paper_id, grade in judgments.items()
        if grade >= 1
    }
    if not relevant:
        raise ValueError("Query has no positive relevance judgments.")

    gains = [judgments.get(paper_id, 0) for paper_id in ranking[:10]]
    dcg = sum(
        gain / math.log2(rank + 2)
        for rank, gain in enumerate(gains)
    )
    ideal = sorted(judgments.values(), reverse=True)[:10]
    idcg = sum(
        gain / math.log2(rank + 2)
        for rank, gain in enumerate(ideal)
    )
    reciprocal_rank = next(
        (
            1.0 / rank
            for rank, paper_id in enumerate(ranking[:10], start=1)
            if paper_id in relevant
        ),
        0.0,
    )

    return {
        "nDCG@10": dcg / idcg,
        "MRR@10": reciprocal_rank,
        "Recall@100": len(set(ranking[:100]) & relevant) / len(relevant),
    }


def average_metrics(rows):
    keys = ("nDCG@10", "MRR@10", "Recall@100")
    return {
        key: sum(row["metrics"][key] for row in rows) / len(rows)
        for key in keys
    }


def main(*, semantic=False, generation_only=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional query limit for checking the evaluator.",
    )
    if not generation_only:
        splits = ["Train", "Study", "Test"] if semantic else ["Train", "Study"]
        parser.add_argument("--split", choices=splits, default="Study")
    if semantic:
        parser.add_argument("--qrels", type=Path, help="Official judgments for Test scoring")
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        GenerationConfig,
    )

    split = "Test" if generation_only else args.split
    if semantic and bool(args.qrels) != (split == "Test"):
        parser.error("--qrels is required exclusively for semantic Test evaluation")
    id_type = "semantic" if semantic else "arXiv"
    tag = "qwen_semantic" if semantic else "qwen_constrained"
    suffix = "train_candidates" if split == "Train" else split.lower()
    experiment = ("qwen_semantic_" if semantic else "qwen_") + suffix

    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive.")
    if not os.environ.get("IR_DATA_DIR"):
        raise SystemExit("Use ./run.sh with the corresponding command.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable.")

    torch.set_num_threads(4)
    torch.manual_seed(42)

    checkpoint = args.checkpoint.resolve()
    if not (checkpoint / "checkpoint_complete.json").exists():
        raise ValueError("Checkpoint completion marker missing.")

    config = json.loads(
        (checkpoint / "experiment_config.json").read_text()
    )
    if config.get("model") != "Qwen/Qwen3-0.6B":
        raise ValueError("Expected our Qwen3-0.6B checkpoint.")

    paper_ids = json.loads(
        (checkpoint / "paper_ids.json").read_text()
    )
    if semantic:
        if config.get("identifier_scheme") != "hierarchical_kmeans_v1":
            raise ValueError("Expected semantic-ID checkpoint.")
        mapping_path = checkpoint / "semantic_to_paper.json"
        if hashlib.sha256(mapping_path.read_bytes()).hexdigest() != config["mapping_sha256"]:
            raise ValueError("Mapping hash mismatch.")
        semantic_to_paper = json.loads(mapping_path.read_text())
        if set(semantic_to_paper.values()) != set(paper_ids) or len(semantic_to_paper) != len(paper_ids):
            raise ValueError("Mapping and candidate papers disagree.")
        identifiers = sorted(semantic_to_paper.items())
    else:
        if config.get("identifier_scheme") == "hierarchical_kmeans_v1":
            raise ValueError("Use evaluate-semantic for this checkpoint.")
        identifiers = [(paper_id, paper_id) for paper_id in paper_ids]
    valid_ids = set(paper_ids)
    if len(valid_ids) != len(paper_ids) or len(valid_ids) < 100:
        raise ValueError("Invalid candidate ID collection.")

    data = Path(os.environ["IR_DATA_DIR"])
    all_queries = json.loads((data / f"{split}.json").read_text())
    if len({str(row["query_id"]) for row in all_queries}) != len(all_queries):
        raise ValueError(f"Duplicate {split} query IDs.")

    queries = all_queries[:args.limit] if args.limit else all_queries
    if not queries:
        raise ValueError("Empty query file.")
    if not generation_only:
        qrels = read_qrels(args.qrels if split == "Test" else data / f"{split}_paper_qrel.tsv")
        if split == "Test" and set(qrels) != {str(row["query_id"]) for row in all_queries}:
            raise ValueError("Test topics and qrels query IDs do not match.")
        train_qrels = read_qrels(data / "Train_paper_qrel.tsv")
        supervised_ids = {
            paper_id
            for judgments in train_qrels.values()
            for paper_id, grade in judgments.items()
            if grade >= 1
        }

        for row in queries:
            query_id = str(row["query_id"])
            judgments = qrels.get(query_id)
            if not judgments or not any(grade >= 1 for grade in judgments.values()):
                raise ValueError(f"Missing positive qrels: {query_id}")
            unknown = set(judgments) - valid_ids
            if unknown:
                raise ValueError(f"Qrels contain unknown IDs: {sorted(unknown)[:3]}")

    project = Path(__file__).resolve().parents[2]
    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    results = (
        project / "results" / experiment
        / f"{checkpoint.name}_{run_id}"
    )
    results.mkdir(parents=True, exist_ok=False)

    print(f"Checkpoint: {checkpoint}", flush=True)
    print(f"Candidate papers: {len(paper_ids):,}", flush=True)
    print(f"{split} queries: {len(queries)}", flush=True)
    print("Beam width: 100", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("Missing end-of-sequence token.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Build a map from generated token prefixes to legal next tokens.
    allowed = defaultdict(set)
    token_to_paper = {}
    longest_target = 0

    for identifier, paper_id in identifiers:
        tokens = tokenizer.encode(identifier, add_special_tokens=False)
        key = tuple(tokens)
        if key in token_to_paper:
            raise ValueError("Two paper IDs have identical token sequences.")
        if eos in tokens:
            raise ValueError("Unexpected EOS inside a paper ID.")
        token_to_paper[key] = paper_id

        sequence = tokens + [eos]
        longest_target = max(longest_target, len(sequence))
        for position, token in enumerate(sequence):
            allowed[tuple(sequence[:position])].add(token)

    allowed = {
        prefix: sorted(tokens) for prefix, tokens in allowed.items()
    }

    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        dtype=torch.float32,
        attn_implementation="sdpa",
    ).to("cuda")
    model.eval()

    # A fresh generation configuration avoids chat-model sampling
    # defaults or repetition penalties changing retrieval scores.
    generation = GenerationConfig(
        do_sample=False,
        num_beams=100,
        num_return_sequences=100,
        max_new_tokens=longest_target,
        length_penalty=0.0,
        early_stopping=True,
        renormalize_logits=False,
        repetition_penalty=1.0,
        no_repeat_ngram_size=0,
        eos_token_id=eos,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        use_cache=True,
        return_dict_in_generate=True,
        output_scores=True,
    )

    records = []
    torch.cuda.reset_peak_memory_stats()

    with (results / "run.tsv").open("w", encoding="utf-8") as run_file:
        for query_number, row in enumerate(queries, start=1):
            query_id = str(row["query_id"])

            # Match the preprocessing used during training.
            text = "retrieve: " + row["query"].strip()
            content_ids = tokenizer.encode(
                text, add_special_tokens=False
            )[:config["content_token_limit"]]
            content = tokenizer.decode(
                content_ids, skip_special_tokens=True
            )
            prompt = tokenizer.apply_chat_template(
                [
                    {
                        "role": "system",
                        "content": (
                            f"Return only the {id_type} paper ID. "
                            "For an indexing input, identify that paper. "
                            "For a retrieval input, identify a relevant paper."
                        ),
                    },
                    {"role": "user", "content": content},
                ],
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompt_length = len(prompt)

            def allowed_tokens(batch_id, input_ids):
                prefix = tuple(input_ids[prompt_length:].tolist())
                if eos in prefix:
                    return [tokenizer.pad_token_id]
                choices = allowed.get(prefix)
                if choices is None:
                    raise RuntimeError("Generated an unexpected ID prefix.")
                return choices

            inputs = torch.tensor(
                [prompt], dtype=torch.long, device="cuda"
            )
            torch.cuda.synchronize()
            started = time.perf_counter()

            with torch.inference_mode():
                output = model.generate(
                    input_ids=inputs,
                    attention_mask=torch.ones_like(inputs),
                    generation_config=generation,
                    prefix_allowed_tokens_fn=allowed_tokens,
                    logits_to_keep=1,
                )

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started

            sequences = output.sequences[:, prompt_length:].tolist()
            scores = output.sequences_scores.detach().cpu().tolist()
            ranked = {}

            for sequence, score in zip(sequences, scores):
                if eos not in sequence:
                    raise RuntimeError("Generated ID has no end token.")
                tokens = tuple(sequence[:sequence.index(eos)])
                paper_id = token_to_paper.get(tokens)
                if paper_id is None or not math.isfinite(score):
                    raise RuntimeError("Invalid generated ID or score.")
                ranked[paper_id] = max(
                    score, ranked.get(paper_id, -math.inf)
                )

            ranking = sorted(
                ranked.items(), key=lambda item: (-item[1], item[0])
            )
            if len(ranking) != 100:
                raise RuntimeError(
                    f"Expected 100 unique IDs; received {len(ranking)}."
                )

            record = {
                "query_id": query_id,
                "query": row["query"],
                "retrieval_seconds": elapsed,
                "top_10": [
                    {"paper_id": paper_id, "score": score}
                    for paper_id, score in ranking[:10]
                ],
            }
            if not generation_only:
                ordered_ids = [paper_id for paper_id, _ in ranking]
                judgments = qrels[query_id]
                relevant = {
                    paper_id for paper_id, grade in judgments.items()
                    if grade >= 1
                }
                covered = relevant & supervised_ids

                if not covered:
                    group = "no_relevant_papers_supervised"
                elif covered == relevant:
                    group = "all_relevant_papers_supervised"
                else:
                    group = "some_relevant_papers_supervised"
                record.update(training_coverage=group, metrics=calculate_metrics(ordered_ids, judgments))
            records.append(record)

            for rank, (paper_id, score) in enumerate(ranking, start=1):
                run_file.write(
                    f"{query_id}\tQ0\t{paper_id}\t{rank}\t"
                    f"{score:.9f}\t{tag}\n"
                )
            run_file.flush()
            save_json(results / "per_query.json", records)

            detail = "" if generation_only else f" | nDCG@10={record['metrics']['nDCG@10']:.4f}"
            print(f"Query {query_number}/{len(queries)} | ID={query_id} | {elapsed:.2f}s{detail}", flush=True)
            del output, inputs

    report = {
        "checkpoint": str(checkpoint),
        "model": config["model"],
        "collection_papers": len(paper_ids),
        "mean_retrieval_seconds": (
            sum(row["retrieval_seconds"] for row in records) / len(records)
        ),
        "peak_allocated_gpu_gib": (
            torch.cuda.max_memory_allocated() / 1024**3
        ),
        "content_token_limit": config["content_token_limit"],
        "dtype": "float32",
        "beam_width": 100,
        "results_per_query": 100,
        "length_penalty": 0.0,
        "renormalize_logits": False,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "evaluation_split": split,
        "test_queries_used": split == "Test",
        "test_queries_used_for_training": False,
    }
    if generation_only:
        report.update(queries_generated=len(records), full_test_generation=len(records) == len(all_queries),
                      qrels_loaded=False, effectiveness_evaluated=False)
        save_json(results / "summary.json", report)
    else:
        coverage = {}
        for group in sorted({row["training_coverage"] for row in records}):
            subset = [
                row for row in records if row["training_coverage"] == group
            ]
            coverage[group] = {
                "queries": len(subset),
                "metrics": average_metrics(subset),
            }

        report.update(queries_evaluated=len(records), metrics=average_metrics(records),
                      by_training_coverage=coverage, ndcg_gain="linear", binary_relevance_threshold=1,
                      unjudged_documents="treated as nonrelevant")
        report[f"full_{split.lower()}_evaluation"] = len(records) == len(all_queries)
        if semantic:
            report.update(identifier_scheme=config["identifier_scheme"], mapping_sha256=config["mapping_sha256"])
        if split == "Test":
            report.update(test_topics_sha256=hashlib.sha256((data / "Test.json").read_bytes()).hexdigest(),
                          test_qrels_sha256=hashlib.sha256(args.qrels.read_bytes()).hexdigest(),
                          evaluation_context="Semantic extension developed after earlier-model Test inspection; selected using Study.")
        if split == "Train":
            recalls = [r["metrics"]["Recall@100"] for r in records]
            hits = sum(value > 0 for value in recalls)
            report.update(training_set_only=True, study_queries_used=False,
                          purpose="Candidate generation for teacher-guided training",
                          queries_with_any_relevant_in_top_100=hits,
                          fraction_queries_with_any_relevant_in_top_100=hits / len(records),
                          queries_with_no_relevant_in_top_100=len(records) - hits,
                          queries_with_all_known_relevant_in_top_100=recalls.count(1))
        save_json(results / "metrics.json", report)
    print(json.dumps(report, indent=2), flush=True)
    print(f"Results saved to: {results}", flush=True)


