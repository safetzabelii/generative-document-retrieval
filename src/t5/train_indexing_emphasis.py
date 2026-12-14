import argparse
import hashlib
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path


SEED = 42
DOCUMENTS_PER_BATCH = 14
QUERIES_PER_BATCH = 2
SAVE_EVERY_PASSES = 2


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [
            json.loads(line)
            for line in handle
            if line.strip()
        ]


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2),
        encoding="utf-8",
    )


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="Completed checkpoint to continue training from.",
    )
    parser.add_argument(
        "--passes",
        type=int,
        default=10,
        help="Additional passes through the document collection.",
    )
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


    if args.passes < 1:
        raise ValueError("--passes must be positive.")

    for variable in (
        "HF_HOME",
        "IR_PROCESSED_DIR",
        "IR_CHECKPOINT_DIR",
    ):
        if not os.environ.get(variable):
            raise SystemExit(
                f"Missing {variable}. Use ./run.sh with the corresponding command."
            )

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable.")

    source = args.checkpoint.resolve()

    if not (source / "checkpoint_complete.json").exists():
        raise ValueError("Source checkpoint has no completion marker.")

    source_config = json.loads(
        (source / "experiment_config.json").read_text()
    )

    # Keep these settings identical to the original experiment.
    max_input_length = source_config["max_input_length"]
    learning_rate = source_config["learning_rate"]

    if source_config["torch_version"] != torch.__version__:
        raise ValueError("PyTorch version differs from the checkpoint.")

    if source_config["transformers_version"] != transformers.__version__:
        raise ValueError("Transformers version differs from the checkpoint.")

    processed = Path(os.environ["IR_PROCESSED_DIR"])
    document_path = processed / "indexing_train.jsonl"
    query_path = processed / "retrieval_train.jsonl"

    if sha256(document_path) != source_config["document_data_sha256"]:
        raise ValueError("Indexing data differs from the training data.")

    if sha256(query_path) != source_config["query_data_sha256"]:
        raise ValueError("Query data differs from the training data.")

    documents = read_jsonl(document_path)
    queries = read_jsonl(query_path)

    paper_ids = json.loads(
        (source / "paper_ids.json").read_text()
    )

    if len(paper_ids) != len(set(paper_ids)):
        raise ValueError("Duplicate checkpoint paper IDs.")

    if len(documents) != len(paper_ids):
        raise ValueError("Document count does not match checkpoint.")

    if {row["target"] for row in documents} != set(paper_ids):
        raise ValueError("Document IDs do not match checkpoint.")

    if any(row["target"] not in set(paper_ids) for row in queries):
        raise ValueError("Unknown paper ID in query examples.")

    if len(queries) < QUERIES_PER_BATCH:
        raise ValueError("Not enough query examples.")

    # Load only a trusted checkpoint produced by our own training code.
    state = torch.load(
        source / "training_state.pt",
        map_location="cpu",
        weights_only=True,
    )
    source_epochs = state["completed_epochs"]
    global_step = state["global_step"]

    project = Path(__file__).resolve().parents[2]
    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    results_dir = project / "results" / "indexing_emphasis" / run_id
    models_dir = (
        Path(os.environ["IR_CHECKPOINT_DIR"])
        / "indexing_emphasis"
        / run_id
    )

    results_dir.mkdir(parents=True, exist_ok=False)
    models_dir.mkdir(parents=True, exist_ok=False)

    config = {
        **source_config,
        "experiment": "indexing_emphasis",
        "parent_checkpoint": str(source),
        "parent_completed_epochs": source_epochs,
        "additional_document_passes": args.passes,
        "documents_per_batch": DOCUMENTS_PER_BATCH,
        "queries_per_batch": QUERIES_PER_BATCH,
        "sampling_seed": SEED,
        "optimizer_state_loaded": True,
        "save_every_passes": SAVE_EVERY_PASSES,
        "study_used_for_training": False,
        "test_used_for_training": False,
    }
    write_json(results_dir / "config.json", config)

    torch.set_num_threads(4)

    print(f"Continuing from: {source}", flush=True)
    print(f"Previously completed document passes: {source_epochs}", flush=True)
    print(f"Additional document passes: {args.passes}", flush=True)
    print(
        f"Batch: {DOCUMENTS_PER_BATCH} documents + "
        f"{QUERIES_PER_BATCH} query examples",
        flush=True,
    )
    print(f"Input length: {max_input_length}", flush=True)
    print(f"Learning rate: {learning_rate}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        source,
        use_fast=True,
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        source,
    ).to(device="cuda", dtype=torch.float32)

    model.config.use_cache = False

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        foreach=False,
    )
    optimizer.load_state_dict(state["optimizer"])

    # Restore dropout RNG states from the completed checkpoint.
    torch.set_rng_state(state["cpu_rng_state"])
    torch.cuda.set_rng_state(state["cuda_rng_state"])
    del state

    print("Tokenizing prepared examples...", flush=True)

    examples = documents + queries
    inputs = tokenizer(
        [row["input"] for row in examples],
        padding="max_length",
        truncation=True,
        max_length=max_input_length,
        return_tensors="pt",
    )
    targets = tokenizer(
        text_target=[row["target"] for row in examples],
        padding=True,
        return_tensors="pt",
    )
    labels = targets["input_ids"].clone()
    labels[targets["attention_mask"] == 0] = -100
    del targets

    batches_per_pass = math.ceil(
        len(documents) / DOCUMENTS_PER_BATCH
    )

    print(
        f"Batches per document pass: {batches_per_pass:,}",
        flush=True,
    )

    model.train()
    reports = []
    latest_checkpoint = None

    with (results_dir / "training_log.jsonl").open(
        "w", encoding="utf-8"
    ) as log:
        for additional_pass in range(1, args.passes + 1):
            total_passes = source_epochs + additional_pass

            order = list(range(len(documents)))
            random.Random(SEED + total_passes).shuffle(order)
            query_rng = random.Random(SEED + 100_000 + total_passes)

            losses = []
            recent = []
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.perf_counter()

            for batch_number, start in enumerate(
                range(0, len(documents), DOCUMENTS_PER_BATCH),
                start=1,
            ):
                document_indices = order[
                    start:start + DOCUMENTS_PER_BATCH
                ]

                query_indices = [
                    len(documents) + index
                    for index in query_rng.sample(
                        range(len(queries)),
                        QUERIES_PER_BATCH,
                    )
                ]

                indices = torch.tensor(
                    document_indices + query_indices,
                    dtype=torch.long,
                )
                batch_inputs = {
                    key: value.index_select(0, indices).to("cuda")
                    for key, value in inputs.items()
                }
                batch_labels = labels.index_select(
                    0, indices
                ).to("cuda")

                optimizer.zero_grad(set_to_none=True)
                output = model(
                    **batch_inputs,
                    labels=batch_labels,
                )
                loss = output.loss
                loss_value = float(loss.detach().cpu())

                if not math.isfinite(loss_value):
                    raise RuntimeError(
                        f"Non-finite loss at pass {additional_pass}, "
                        f"batch {batch_number}."
                    )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                    error_if_nonfinite=True,
                )
                optimizer.step()

                global_step += 1
                losses.append(loss_value)
                recent.append(loss_value)

                log.write(json.dumps({
                    "additional_pass": additional_pass,
                    "total_document_passes": total_passes,
                    "batch": batch_number,
                    "global_step": global_step,
                    "loss": loss_value,
                }) + "\n")

                if batch_number % 200 == 0:
                    print(
                        f"Pass {additional_pass}/{args.passes} | "
                        f"batch {batch_number}/{batches_per_pass} | "
                        f"recent loss={sum(recent) / len(recent):.4f}",
                        flush=True,
                    )
                    recent.clear()
                    log.flush()

                del output, loss, batch_inputs, batch_labels

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started

            report = {
                "additional_pass": additional_pass,
                "total_document_passes": total_passes,
                "global_step": global_step,
                "mean_batch_loss": sum(losses) / len(losses),
                "training_seconds_excluding_checkpoint": elapsed,
                "peak_allocated_gpu_gib": (
                    torch.cuda.max_memory_allocated() / 1024**3
                ),
                "checkpoint": None,
            }

            should_save = (
                additional_pass % SAVE_EVERY_PASSES == 0
                or additional_pass == args.passes
            )

            if should_save:
                checkpoint = (
                    models_dir / f"document_pass_{total_passes:03d}"
                )
                checkpoint.mkdir(exist_ok=False)

                print(f"Saving checkpoint: {checkpoint}", flush=True)

                model.save_pretrained(
                    checkpoint,
                    safe_serialization=True,
                )
                tokenizer.save_pretrained(checkpoint)
                write_json(checkpoint / "experiment_config.json", config)
                write_json(checkpoint / "paper_ids.json", paper_ids)

                torch.save(
                    {
                        "completed_epochs": total_passes,
                        "global_step": global_step,
                        "optimizer": optimizer.state_dict(),
                        "cpu_rng_state": torch.get_rng_state(),
                        "cuda_rng_state": torch.cuda.get_rng_state(),
                    },
                    checkpoint / "training_state.pt",
                )

                write_json(
                    checkpoint / "checkpoint_complete.json",
                    {
                        "completed_epochs": total_passes,
                        "global_step": global_step,
                    },
                )

                latest_checkpoint = checkpoint
                report["checkpoint"] = str(checkpoint)

            reports.append(report)
            write_json(results_dir / "pass_reports.json", reports)
            log.flush()
            print(json.dumps(report, indent=2), flush=True)

    summary = {
        "experiment": "indexing_emphasis",
        "parent_checkpoint": str(source),
        "additional_document_passes": args.passes,
        "total_document_passes": source_epochs + args.passes,
        "batch_composition": {
            "documents": DOCUMENTS_PER_BATCH,
            "queries": QUERIES_PER_BATCH,
        },
        "global_step": global_step,
        "last_checkpoint": str(latest_checkpoint),
        "results_directory": str(results_dir),
        "evaluation_performed": False,
    }
    write_json(results_dir / "summary.json", summary)

    print("\nTraining completed:")
    print(json.dumps(summary, indent=2))


