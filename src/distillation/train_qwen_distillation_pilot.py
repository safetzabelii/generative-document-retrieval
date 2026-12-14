import argparse
import hashlib
import json
import math
import os
import shlex
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


SEED = 42
LEARNING_RATE = 1e-5
RANK_MARGIN = 1.0


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--teacher-dir", type=Path, required=True)
    parser.add_argument("--weight", type=float, required=True)
    parser.add_argument("--steps", type=int, default=500)
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer


    if args.steps < 1:
        raise ValueError("--steps must be positive.")
    if not math.isfinite(args.weight) or args.weight < 0:
        raise ValueError("--weight must be finite and nonnegative.")

    for name in (
        "HF_HOME", "IR_DATA_DIR", "IR_PROCESSED_DIR", "IR_CHECKPOINT_DIR"
    ):
        if not os.environ.get(name):
            raise SystemExit("Use ./run.sh with the corresponding command.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable.")

    source = args.checkpoint.resolve()
    teacher_dir = args.teacher_dir.resolve()

    if not (source / "checkpoint_complete.json").exists():
        raise ValueError("Source checkpoint is incomplete.")

    source_config = json.loads(
        (source / "experiment_config.json").read_text()
    )
    if source_config.get("model") != "Qwen/Qwen3-0.6B":
        raise ValueError("Expected our Qwen3 checkpoint.")

    teacher_config = json.loads(
        (teacher_dir / "config.json").read_text()
    )
    teacher_summary = json.loads(
        (teacher_dir / "summary.json").read_text()
    )
    if teacher_summary.get("evaluation_split") != "Train":
        raise ValueError("Only Train teacher scores may be used.")
    if teacher_config.get("study_used") is not False:
        raise ValueError("Teacher scores must exclude Study.")
    if teacher_config.get("test_used") is not False:
        raise ValueError("Teacher scores must exclude Test.")
    if Path(teacher_config["student_checkpoint"]).resolve() != source:
        raise ValueError("Teacher candidates came from a different checkpoint.")

    data = Path(os.environ["IR_DATA_DIR"])
    for filename, key in [
        ("Train.json", "train_queries_sha256"),
        ("Train_paper_qrel.tsv", "train_qrels_sha256"),
    ]:
        if sha256(data / filename) != teacher_config[key]:
            raise ValueError(f"Teacher provenance mismatch: {filename}")

    processed = Path(os.environ["IR_PROCESSED_DIR"])
    document_path = processed / "indexing_train.jsonl"
    query_path = processed / "retrieval_train.jsonl"
    for path, key in [
        (document_path, "document_data_sha256"),
        (query_path, "query_data_sha256"),
    ]:
        if sha256(path) != source_config[key]:
            raise ValueError(f"Training-data mismatch: {path.name}")

    documents = read_jsonl(document_path)
    retrieval_rows = read_jsonl(query_path)
    paper_ids = json.loads((source / "paper_ids.json").read_text())
    valid_ids = set(paper_ids)

    if {row["target"] for row in documents} != valid_ids:
        raise ValueError("Collection IDs differ from the checkpoint.")

    by_query = defaultdict(list)
    for row in retrieval_rows:
        if row["target"] not in valid_ids:
            raise ValueError("Unknown positive training ID.")
        by_query[str(row["query_id"])].append(row)

    teacher_rows = defaultdict(list)
    score_path = teacher_dir / "teacher_scores.jsonl"
    for row in read_jsonl(score_path):
        query_id = str(row["query_id"])
        if row["paper_id"] not in valid_ids:
            raise ValueError("Unknown teacher candidate ID.")
        if not math.isfinite(float(row["teacher_score"])):
            raise ValueError("Non-finite teacher score.")
        teacher_rows[query_id].append(row)

    if set(teacher_rows) != set(by_query):
        raise ValueError("Teacher and training query sets differ.")

    for query_id, rows in teacher_rows.items():
        rows.sort(key=lambda row: row["teacher_rank"])
        if len(rows) != 100:
            raise ValueError(f"Expected 100 candidates for {query_id}")
        if len({row["paper_id"] for row in rows}) != 100:
            raise ValueError("Duplicate teacher candidate IDs.")
        if [row["teacher_rank"] for row in rows] != list(range(1, 101)):
            raise ValueError("Invalid teacher ranks.")
        if len({row["input"] for row in by_query[query_id]}) != 1:
            raise ValueError("Inconsistent training query text.")

    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    rng = random.Random(SEED)

    print(f"Loading tokenizer: {source}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(source)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.eos_token_id is None:
        raise ValueError("Missing end token.")

    def encode(input_text, target):
        content_ids = tokenizer.encode(
            input_text, add_special_tokens=False
        )[:source_config["content_token_limit"]]
        content = tokenizer.decode(
            content_ids, skip_special_tokens=True
        )
        prompt = tokenizer.apply_chat_template(
            [
                {
                    "role": "system",
                    "content": (
                        "Return only the arXiv paper ID. "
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
        answer = tokenizer.encode(
            target, add_special_tokens=False
        ) + [tokenizer.eos_token_id]
        return {
            "input_ids": prompt + answer,
            "labels": [-100] * len(prompt) + answer,
        }

    # Prepare exactly the same schedule for both experimental arms.
    query_ids = sorted(by_query)
    batches = []
    schedule = []
    print("Preparing matched training schedule...", flush=True)

    for step in range(1, args.steps + 1):
        query_id = rng.choice(query_ids)
        positives = by_query[query_id]
        gold = rng.choice(positives)
        document = rng.choice(documents)
        grades = {
            row["target"]: row["relevance_grade"] for row in positives
        }

        candidates = teacher_rows[query_id]
        pair = None
        for _ in range(100):
            preferred = rng.choice(candidates[:10])
            other = rng.choice(candidates[10:])

            # Do not teach a known positive to rank below an unjudged
            # candidate or a positive with a lower known grade.
            other_grade = grades.get(other["paper_id"])
            preferred_grade = grades.get(preferred["paper_id"])
            if other_grade is not None:
                if preferred_grade is None or preferred_grade < other_grade:
                    continue
            if preferred["teacher_score"] <= other["teacher_score"]:
                continue
            pair = (preferred["paper_id"], other["paper_id"])
            break

        enabled = pair is not None
        if pair is None:
            pair = (gold["target"], gold["target"])

        batches.append([
            encode(gold["input"], gold["target"]),
            encode(document["input"], document["target"]),
            encode(gold["input"], pair[0]),
            encode(gold["input"], pair[1]),
        ])
        schedule.append({
            "step": step,
            "query_id": query_id,
            "gold_id": gold["target"],
            "document_id": document["target"],
            "teacher_preferred_id": pair[0],
            "teacher_other_id": pair[1],
            "ranking_enabled": enabled,
        })

    project = Path(__file__).resolve().parents[2]
    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    arm = "control" if args.weight == 0 else "teacher"
    results = (
        project / "results" / "qwen_distillation_pilot"
        / f"{arm}_{run_id}"
    )
    checkpoint = (
        Path(os.environ["IR_CHECKPOINT_DIR"])
        / "qwen_distillation_pilot"
        / f"{arm}_{run_id}"
    )
    results.mkdir(parents=True, exist_ok=False)
    checkpoint.mkdir(parents=True, exist_ok=False)

    schedule_hash = hashlib.sha256(
        json.dumps(schedule, sort_keys=True).encode("utf-8")
    ).hexdigest()

    config = {
        **source_config,
        "experiment": "matched pairwise distillation pilot",
        "arm": arm,
        "parent_checkpoint": str(source),
        "pilot_steps": args.steps,
        "pilot_seed": SEED,
        "learning_rate": LEARNING_RATE,
        "optimizer": "fresh AdamW in both arms",
        "documents_per_batch": 1,
        "queries_per_batch": 1,
        "ranking_sequences_per_batch": 2,
        "teacher_weight": args.weight,
        "ranking_margin": RANK_MARGIN,
        "teacher_scores_sha256": sha256(score_path),
        "schedule_sha256": schedule_hash,
        "teacher": teacher_config["teacher"],
        "ranking_score": "sum of target-token log probabilities including EOS",
        "ranking_loss": "pairwise hinge; DGR-inspired, not exact DGR",
        "study_used": False,
        "test_used": False,
    }
    save_json(results / "config.json", config)
    save_json(results / "schedule.json", schedule)

    print(f"Loading model for arm: {arm}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        source,
        dtype=torch.float32,
        attn_implementation="sdpa",
    ).to("cuda")
    model.config.use_cache = False
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, foreach=False
    )
    # Match training randomness after loading in both arms.
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.cuda.reset_peak_memory_stats()

    recent = []
    with (results / "training_log.jsonl").open(
        "w", encoding="utf-8"
    ) as log:
        for index, rows in enumerate(batches):
            length = max(len(row["input_ids"]) for row in rows)
            ids, masks, targets = [], [], []
            for row in rows:
                padding = length - len(row["input_ids"])
                ids.append(
                    row["input_ids"]
                    + [tokenizer.pad_token_id] * padding
                )
                masks.append(
                    [1] * len(row["input_ids"]) + [0] * padding
                )
                targets.append(row["labels"] + [-100] * padding)

            input_ids = torch.tensor(ids, device="cuda")
            attention_mask = torch.tensor(masks, device="cuda")
            labels = torch.tensor(targets, device="cuda")

            optimizer.zero_grad(set_to_none=True)
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            shifted_labels = labels[:, 1:].contiguous()
            shifted_logits = output.logits[:, :-1, :].contiguous()

            token_loss = F.cross_entropy(
                shifted_logits.reshape(-1, shifted_logits.shape[-1]),
                shifted_labels.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).reshape_as(shifted_labels)

            mask = shifted_labels != -100
            generation_loss = token_loss[:2].sum() / mask[:2].sum()

            # Negative token loss is log probability of the target ID.
            sequence_scores = -token_loss.sum(dim=1)
            ranking_loss = F.relu(
                RANK_MARGIN - sequence_scores[2] + sequence_scores[3]
            )
            if not schedule[index]["ranking_enabled"]:
                ranking_loss = ranking_loss * 0.0

            total_loss = generation_loss + args.weight * ranking_loss
            if not torch.isfinite(total_loss):
                raise RuntimeError(f"Non-finite loss at step {index + 1}")

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()

            record = {
                "step": index + 1,
                "generation_loss": generation_loss.detach().item(),
                "ranking_loss": ranking_loss.detach().item(),
                "total_loss": total_loss.detach().item(),
            }
            log.write(json.dumps(record) + "\n")
            recent.append(record)

            if (index + 1) % 50 == 0 or index + 1 == args.steps:
                print(
                    f"{arm}: {index + 1}/{args.steps} | "
                    f"generation loss="
                    f"{sum(r['generation_loss'] for r in recent)/len(recent):.4f} | "
                    f"ranking loss="
                    f"{sum(r['ranking_loss'] for r in recent)/len(recent):.4f}",
                    flush=True,
                )
                recent.clear()
                log.flush()

            del (
                output, shifted_logits, shifted_labels, token_loss,
                mask, generation_loss, ranking_loss, total_loss,
                sequence_scores, input_ids, attention_mask, labels
            )

    optimizer.zero_grad(set_to_none=True)
    print(f"Saving: {checkpoint}", flush=True)
    model.save_pretrained(checkpoint, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint)
    save_json(checkpoint / "experiment_config.json", config)
    save_json(checkpoint / "paper_ids.json", paper_ids)
    save_json(
        checkpoint / "checkpoint_complete.json",
        {"pilot_steps": args.steps, "arm": arm},
    )

    summary = {
        "arm": arm,
        "steps": args.steps,
        "teacher_weight": args.weight,
        "schedule_sha256": schedule_hash,
        "distinct_training_queries_sampled": len({
            row["query_id"] for row in schedule
        }),
        "ranking_steps_enabled": sum(
            row["ranking_enabled"] for row in schedule
        ),
        "peak_allocated_gpu_gib": (
            torch.cuda.max_memory_allocated() / 1024**3
        ),
        "checkpoint": str(checkpoint),
        "results_directory": str(results),
        "retrieval_evaluated": False,
        
    }
    save_json(results / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)

    command = shlex.join([
        "./run.sh", "evaluate-qwen",
        "--checkpoint", str(checkpoint),
    ])
    print(f"\nEvaluate with:\n{command}", flush=True)
