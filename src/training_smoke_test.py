import json
import math
import random
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results" / "training_smoke_test"

MODEL_NAME = "google-t5/t5-small"
SEED = 42
STEPS = 20
BATCH_SIZE = 2
MAX_INPUT_LENGTH = 128
LEARNING_RATE = 1e-4


def load_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [
            json.loads(line)
            for line in handle
            if line.strip()
        ]


def main():
    if not torch.backends.mps.is_available():
        raise SystemExit(
            "Apple GPU support is unavailable. "
            "Stop here and share the GPU-check output."
        )

    random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("mps")
    print(f"Device: {device}", flush=True)
    print(f"PyTorch: {torch.__version__}", flush=True)

    retrieval = load_jsonl(
        PROCESSED / "retrieval_train.jsonl"
    )
    indexing = load_jsonl(
        PROCESSED / "indexing_train.jsonl"
    )

    if not retrieval or not indexing:
        raise ValueError("Prepared training data is empty.")

    indexing_by_id = {
        row["paper_id"]: row
        for row in indexing
    }

    selected = random.sample(
        retrieval,
        min(16, len(retrieval)),
    )

    examples = []

    for row in selected:
        paper_id = row["paper_id"]

        if paper_id not in indexing_by_id:
            raise ValueError(
                f"Missing indexing example: {paper_id}"
            )

        examples.append(row)
        examples.append(indexing_by_id[paper_id])

    print(
        f"Using {len(examples)} examples for a hardware test.",
        flush=True,
    )
    print(
        "Loading T5-small. The first run downloads model files.",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True,
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
    )

    # Float32 is the initial compatibility baseline.
    model = model.to(device=device, dtype=torch.float32)
    model.config.use_cache = False
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        foreach=False,
    )

    # Tokenize once so timings focus on training.
    inputs = tokenizer(
        [row["input"] for row in examples],
        padding="max_length",
        truncation=True,
        max_length=MAX_INPUT_LENGTH,
        return_tensors="pt",
    )

    # Targets are short paper IDs. Do not truncate them.
    targets = tokenizer(
        text_target=[row["target"] for row in examples],
        padding=True,
        return_tensors="pt",
    )

    labels = targets["input_ids"].clone()

    # Ignore target padding when calculating the loss.
    labels[targets["attention_mask"] == 0] = -100

    losses = []
    step_seconds = []
    sampled_driver_memory = []

    torch.mps.synchronize()
    started = time.perf_counter()

    for step in range(1, STEPS + 1):
        indices = random.sample(
            range(len(examples)),
            BATCH_SIZE,
        )

        batch_inputs = {
            key: value[indices].to(device)
            for key, value in inputs.items()
        }
        batch_labels = labels[indices].to(device)

        torch.mps.synchronize()
        step_started = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)

        output = model(
            **batch_inputs,
            labels=batch_labels,
        )
        loss = output.loss

        loss_value = float(loss.detach().cpu())

        if not math.isfinite(loss_value):
            raise RuntimeError(
                f"Non-finite loss at step {step}: {loss_value}"
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True,
        )

        optimizer.step()
        torch.mps.synchronize()

        elapsed = time.perf_counter() - step_started
        driver_gb = (
            torch.mps.driver_allocated_memory() / 1024**3
        )

        losses.append(loss_value)
        step_seconds.append(elapsed)
        sampled_driver_memory.append(driver_gb)

        print(
            f"Step {step:02d}/{STEPS} | "
            f"loss={loss_value:.4f} | "
            f"time={elapsed:.2f}s | "
            f"MPS driver memory={driver_gb:.2f} GiB",
            flush=True,
        )

        del output, loss, batch_inputs, batch_labels

    total_seconds = time.perf_counter() - started

    steady_times = step_seconds[2:]

    report = {
        "purpose": "hardware and training-pipeline smoke test",
        "model": MODEL_NAME,
        "model_revision": getattr(
            model.config, "_commit_hash", None
        ),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "device": str(device),
        "dtype": "float32",
        "seed": SEED,
        "steps": STEPS,
        "batch_size": BATCH_SIZE,
        "max_input_tokens": MAX_INPUT_LENGTH,
        "learning_rate": LEARNING_RATE,
        "training_examples_in_sample": len(examples),
        "total_training_seconds": total_seconds,
        "mean_step_seconds_after_warmup": (
            sum(steady_times) / len(steady_times)
        ),
        "maximum_sampled_mps_driver_memory_gib": max(
            sampled_driver_memory
        ),
        "memory_note": (
            "Sampled MPS driver allocation, not total "
            "system memory or a guaranteed peak."
        ),
        "losses": losses,
        "step_seconds": step_seconds,
        "study_queries_used": False,
        "test_queries_used": False,
        "checkpoint_saved": False,
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    report_path = RESULTS / "report.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nTraining smoke test completed.")
    print(
        "Mean step time after warmup: "
        f"{report['mean_step_seconds_after_warmup']:.2f}s"
    )
    print(
        "Maximum sampled MPS driver memory: "
        f"{report['maximum_sampled_mps_driver_memory_gib']:.2f} GiB"
    )
    print(f"Report saved to: {report_path}")
    print(
        "This test does not establish retrieval accuracy "
        "or full-dataset training feasibility."
    )


if __name__ == "__main__":
    main()