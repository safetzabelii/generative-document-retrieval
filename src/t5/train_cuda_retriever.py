import argparse
import hashlib
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path


MODEL_NAME = "google-t5/t5-small"
SEED = 42
DOCS_PER_BATCH = 8
MAX_INPUT_LENGTH = 128
LEARNING_RATE = 1e-4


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
        "--epochs", "--passes",
        type=int,
        default=3,
        help="Total epoch target, including completed epochs on resume.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="Checkpoint directory created by this script.",
    )
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


    if args.epochs < 1:
        raise ValueError("--epochs must be positive.")

    for name in (
        "HF_HOME",
        "IR_PROCESSED_DIR",
        "IR_CHECKPOINT_DIR",
    ):
        if not os.environ.get(name):
            raise SystemExit(
                f"Missing {name}. Use ./run.sh with the corresponding command."
            )

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable.")

    # Limit CPU threads on the shared machine.
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    random.seed(SEED)

    device = torch.device("cuda")
    project = Path(__file__).resolve().parents[2]
    processed = Path(os.environ["IR_PROCESSED_DIR"])
    checkpoint_root = Path(os.environ["IR_CHECKPOINT_DIR"])

    document_path = processed / "indexing_train.jsonl"
    query_path = processed / "retrieval_train.jsonl"

    documents = read_jsonl(document_path)
    queries = read_jsonl(query_path)

    if not documents or len(queries) < DOCS_PER_BATCH:
        raise ValueError("Prepared training data is missing or too small.")

    paper_ids = [row["target"] for row in documents]

    if len(paper_ids) != len(set(paper_ids)):
        raise ValueError("Duplicate paper IDs in indexing examples.")

    valid_ids = set(paper_ids)

    if any(row["target"] not in valid_ids for row in queries):
        raise ValueError("A training query targets an unknown paper.")

    config = {
        "model": MODEL_NAME,
        "seed": SEED,
        "documents": len(documents),
        "query_paper_examples": len(queries),
        "documents_per_batch": DOCS_PER_BATCH,
        "queries_per_batch": DOCS_PER_BATCH,
        "max_input_length": MAX_INPUT_LENGTH,
        "learning_rate": LEARNING_RATE,
        "dtype": "float32",
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "document_data_sha256": sha256(document_path),
        "query_data_sha256": sha256(query_path),
        "study_used_for_training": False,
        "test_used_for_training": False,
    }

    resume_state = None
    completed_epochs = 0
    global_step = 0
    source = MODEL_NAME

    if args.resume:
        resume_path = args.resume.resolve()
        previous = json.loads(
            (resume_path / "experiment_config.json").read_text()
        )

        for key, value in config.items():
            if previous.get(key) != value:
                raise ValueError(
                    f"Resume configuration mismatch for {key}."
                )

        resume_state = torch.load(
            resume_path / "training_state.pt",
            map_location="cpu",
            weights_only=True,
        )
        completed_epochs = resume_state["completed_epochs"]
        global_step = resume_state["global_step"]
        source = str(resume_path)

        if completed_epochs >= args.epochs:
            raise SystemExit(
                f"This checkpoint already completed {completed_epochs} "
                "epochs. Increase --epochs to continue."
            )

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    results_dir = project / "results" / "cuda_full_training" / run_id
    models_dir = checkpoint_root / "t5_small_full" / run_id

    results_dir.mkdir(parents=True, exist_ok=False)
    models_dir.mkdir(parents=True, exist_ok=False)

    write_json(results_dir / "config.json", config)
    write_json(
        results_dir / "run_settings.json",
        {
            "target_epochs": args.epochs,
            "resume_from": source if args.resume else None,
            "starting_completed_epochs": completed_epochs,
            "gpu": torch.cuda.get_device_name(0),
        },
    )

    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print(f"Documents: {len(documents):,}", flush=True)
    print(f"Training query-paper pairs: {len(queries):,}", flush=True)
    print(f"Loading model from: {source}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        source,
        use_fast=True,
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(source)
    model = model.to(device=device, dtype=torch.float32)
    model.config.use_cache = False

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        foreach=False,
    )

    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer"])
        torch.set_rng_state(resume_state["cpu_rng_state"])
        torch.cuda.set_rng_state(resume_state["cuda_rng_state"])
        del resume_state

    # Keep tokenized data in system RAM; move only each batch to GPU.
    # No Study or Test queries are loaded.
    examples = documents + queries
    print("Tokenizing training examples...", flush=True)

    inputs = tokenizer(
        [row["input"] for row in examples],
        padding="max_length",
        truncation=True,
        max_length=MAX_INPUT_LENGTH,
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

    steps_per_epoch = math.ceil(
        len(documents) / DOCS_PER_BATCH
    )
    print(f"Steps per epoch: {steps_per_epoch:,}", flush=True)

    model.train()
    epoch_reports = []
    last_checkpoint = None

    with (results_dir / "training_log.jsonl").open(
        "w", encoding="utf-8"
    ) as log:
        for epoch_index in range(completed_epochs, args.epochs):
            epoch_number = epoch_index + 1

            # Deterministic per-epoch sampling also works on resume.
            document_order = list(range(len(documents)))
            random.Random(SEED + epoch_index).shuffle(document_order)
            query_rng = random.Random(SEED + 100_000 + epoch_index)

            losses = []
            recent_losses = []
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            epoch_started = time.perf_counter()

            for batch_number, start in enumerate(
                range(0, len(documents), DOCS_PER_BATCH),
                start=1,
            ):
                doc_indices = document_order[
                    start:start + DOCS_PER_BATCH
                ]

                # Keep equal task counts in the final, smaller batch.
                query_indices = [
                    len(documents) + index
                    for index in query_rng.sample(
                        range(len(queries)),
                        len(doc_indices),
                    )
                ]

                indices = torch.tensor(
                    doc_indices + query_indices,
                    dtype=torch.long,
                )

                batch_inputs = {
                    key: value.index_select(0, indices).to(device)
                    for key, value in inputs.items()
                }
                batch_labels = labels.index_select(
                    0, indices
                ).to(device)

                optimizer.zero_grad(set_to_none=True)
                output = model(
                    **batch_inputs,
                    labels=batch_labels,
                )
                loss = output.loss
                loss_value = float(loss.detach().cpu())

                if not math.isfinite(loss_value):
                    raise RuntimeError(
                        f"Non-finite loss in epoch {epoch_number}, "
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
                recent_losses.append(loss_value)

                log.write(json.dumps({
                    "epoch": epoch_number,
                    "batch": batch_number,
                    "global_step": global_step,
                    "loss": loss_value,
                }) + "\n")

                del output, loss, batch_inputs, batch_labels

                if batch_number % 200 == 0:
                    average = sum(recent_losses) / len(recent_losses)
                    print(
                        f"Epoch {epoch_number}/{args.epochs} | "
                        f"batch {batch_number}/{steps_per_epoch} | "
                        f"recent mean loss={average:.4f}",
                        flush=True,
                    )
                    recent_losses.clear()
                    log.flush()

            torch.cuda.synchronize()
            training_seconds = time.perf_counter() - epoch_started

            checkpoint = models_dir / f"epoch_{epoch_number:03d}"
            checkpoint.mkdir(exist_ok=False)
            print(f"Saving checkpoint: {checkpoint}", flush=True)

            model.save_pretrained(
                checkpoint,
                safe_serialization=True,
            )
            tokenizer.save_pretrained(checkpoint)
            write_json(
                checkpoint / "experiment_config.json",
                config,
            )
            write_json(
                checkpoint / "paper_ids.json",
                sorted(valid_ids),
            )

            torch.save(
                {
                    "completed_epochs": epoch_number,
                    "global_step": global_step,
                    "optimizer": optimizer.state_dict(),
                    "cpu_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state(),
                },
                checkpoint / "training_state.pt",
            )

            # Written last: identifies a completed checkpoint save.
            write_json(
                checkpoint / "checkpoint_complete.json",
                {
                    "completed_epochs": epoch_number,
                    "global_step": global_step,
                },
            )

            report = {
                "epoch": epoch_number,
                "global_step": global_step,
                "mean_batch_loss": sum(losses) / len(losses),
                "training_seconds_excluding_checkpoint": training_seconds,
                "peak_allocated_gpu_gib": (
                    torch.cuda.max_memory_allocated() / 1024**3
                ),
                "checkpoint": str(checkpoint),
            }
            epoch_reports.append(report)
            last_checkpoint = checkpoint

            write_json(
                results_dir / "epoch_reports.json",
                epoch_reports,
            )
            log.flush()
            print(json.dumps(report, indent=2), flush=True)

    summary = {
        "completed_epochs": args.epochs,
        "global_step": global_step,
        "documents": len(documents),
        "query_paper_examples": len(queries),
        "last_checkpoint": str(last_checkpoint),
        "results_directory": str(results_dir),
        "evaluation_performed": False,
       
    }

    write_json(results_dir / "summary.json", summary)
    print("\nTraining completed:")
    print(json.dumps(summary, indent=2))


