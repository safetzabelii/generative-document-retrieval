import argparse
import hashlib
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path


MODEL = "Qwen/Qwen3-0.6B"
SEED = 42
DOCS_PER_BATCH = 6
CONTENT_TOKENS = 128
LEARNING_RATE = 1e-5


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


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


def semantic_mapping(processed, document_path, query_path, valid_ids, documents, queries):
    if not (processed / "complete.json").exists():
        raise ValueError("Semantic preparation is incomplete.")
    semantic_config = json.loads((processed / "semantic_config.json").read_text())
    semantic_to_paper = json.loads((processed / "semantic_to_paper.json").read_text())
    if sha256(processed / "semantic_to_paper.json") != semantic_config["mapping_sha256"]:
        raise ValueError("Semantic mapping hash mismatch.")
    for path, key in [(document_path, "document_data_sha256"), (query_path, "query_data_sha256")]:
        if sha256(path) != semantic_config[key]:
            raise ValueError("Prepared semantic examples changed.")
    if len(set(semantic_to_paper.values())) != len(semantic_to_paper):
        raise ValueError("Non-bijective semantic mapping.")
    if valid_ids != set(semantic_to_paper):
        raise ValueError("Semantic targets do not match mapping.")
    if any(semantic_to_paper[r["target"]] != r["paper_id"] for r in documents + queries):
        raise ValueError("Example paper_id/target mismatch.")
    return semantic_config, semantic_to_paper


def main(*, semantic=False):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--passes",
        type=int,
        default=3,
        help="Additional document passes in this invocation.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="Completed checkpoint made by this script.",
    )
    if semantic:
        parser.add_argument("--semantic-data", type=Path, required=True)
        parser.set_defaults(mode="semantic")
    else:
        parser.add_argument("--mode", choices=["joint", "documents", "recovery"], default="joint")
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.mode in ("documents", "recovery") and args.resume is None:
        parser.error("Document continuation and joint recovery require --resume.")
    queries_per_batch = 0 if args.mode == "documents" else 2
    experiment = {
        "joint": "qwen_full_training",
        "documents": "qwen_document_only",
        "recovery": "qwen_joint_recovery",
        "semantic": "qwen_semantic_training",
    }[args.mode]
    id_type = "semantic" if semantic else "arXiv"

    if args.passes < 1:
        raise ValueError("--passes must be positive.")

    for name in (
        "HF_HOME",
        "IR_PROCESSED_DIR",
        "IR_CHECKPOINT_DIR",
    ):
        if not os.environ.get(name):
            raise SystemExit("Use ./run.sh with the corresponding command.")

    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable.")

    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    processed = args.semantic_data.resolve() if semantic else Path(os.environ["IR_PROCESSED_DIR"])
    document_path = processed / "indexing_train.jsonl"
    query_path = processed / "retrieval_train.jsonl"
    documents = read_jsonl(document_path)
    queries = read_jsonl(query_path)

    if not documents or len(queries) < queries_per_batch:
        raise ValueError("Missing or insufficient training examples.")

    valid_ids = {row["target"] for row in documents}
    if len(valid_ids) != len(documents):
        raise ValueError("Duplicate document IDs.")
    if any(row["target"] not in valid_ids for row in queries):
        raise ValueError("Query target is absent from the collection.")

    config = {
        "model": MODEL,
        "seed": SEED,
        "documents": len(documents),
        "query_paper_examples": len(queries),
        "documents_per_batch": DOCS_PER_BATCH,
        "queries_per_batch": queries_per_batch,
        "content_token_limit": CONTENT_TOKENS,
        "learning_rate": LEARNING_RATE,
        "dtype": "float32",
        "thinking_enabled": False,
        "loss_scope": "target ID and end token only",
        "loss_reduction": "mean over all unmasked target tokens",
        "document_data_sha256": sha256(document_path),
        "query_data_sha256": sha256(query_path),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "study_used": False,
        "test_used": False,
    }

    if semantic:
        semantic_config, semantic_to_paper = semantic_mapping(
            processed, document_path, query_path, valid_ids, documents, queries
        )
        config.update(identifier_scheme="hierarchical_kmeans_v1", mapping_sha256=semantic_config["mapping_sha256"])
    elif any(row["target"] != row["paper_id"] for row in documents):
        raise ValueError("Expected original paper ID targets.")

    source = MODEL
    state = None
    completed_passes = 0
    global_step = 0

    if args.resume:
        source = args.resume.resolve()
        if not (source / "checkpoint_complete.json").exists():
            raise ValueError("Incomplete source checkpoint.")

        previous_config = json.loads(
            (source / "experiment_config.json").read_text()
        )
        for key, value in config.items():
            if args.mode in ("documents", "recovery") and key == "queries_per_batch":
                if previous_config.get(key) not in (0, 2):
                    raise ValueError("Unexpected parent query batch size.")
                continue
            if previous_config.get(key) != value:
                raise ValueError(f"Resume configuration mismatch: {key}")

        # Only load our own trusted training checkpoint.
        state = torch.load(
            source / "training_state.pt",
            map_location="cpu",
            weights_only=True,
        )
        completed_passes = state["completed_passes"]
        global_step = state["global_step"]

    project = Path(__file__).resolve().parents[2]
    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    results = project / "results" / experiment / run_id
    models = (
        Path(os.environ["IR_CHECKPOINT_DIR"])
        / experiment
        / run_id
    )
    results.mkdir(parents=True, exist_ok=False)
    models.mkdir(parents=True, exist_ok=False)

    save_json(results / "config.json", config)
    save_json(
        results / "run_settings.json",
        {
            "source": str(source),
            "additional_passes": args.passes,
            "starting_completed_passes": completed_passes,
            "experiment": experiment,
            "query_examples_used_for_updates": bool(queries_per_batch),
            "optimizer_state_restored": state is not None,
        },
    )

    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print(f"Documents: {len(documents):,}", flush=True)
    print(f"Query-paper pairs: {len(queries):,}", flush=True)
    print(f"Loading tokenizer: {source}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(source)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.eos_token_id is None:
        raise ValueError("Missing end-of-sequence token.")

    token_stats = {}
    if semantic:
        token_keys = [tuple(tokenizer.encode(s, add_special_tokens=False)) for s in sorted(valid_ids)]
        if len(set(token_keys)) != len(valid_ids) or any(not t or tokenizer.eos_token_id in t for t in token_keys):
            raise ValueError("Semantic IDs are not uniquely tokenizable.")
        lengths = [len(tokens) + 1 for tokens in token_keys]
        token_stats = dict(target_tokens_including_eos_min=min(lengths),
                           target_tokens_including_eos_max=max(lengths),
                           target_tokens_including_eos_mean=sum(lengths) / len(lengths))

    def encode(row):
        content_ids = tokenizer.encode(
            row["input"], add_special_tokens=False
        )[:CONTENT_TOKENS]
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
        target = tokenizer.encode(
            row["target"], add_special_tokens=False
        ) + [tokenizer.eos_token_id]

        return {
            "input_ids": prompt + target,
            "labels": [-100] * len(prompt) + target,
        }

    print("Preparing tokenized training examples...", flush=True)
    encoded = []
    for index, row in enumerate(documents + queries, start=1):
        encoded.append(encode(row))
        if index % 5000 == 0:
            print(f"Prepared {index:,} examples", flush=True)

    save_json(
        results / "tokenization.json",
        {
            **token_stats,
            "maximum_total_sequence_length": max(
                len(row["input_ids"]) for row in encoded
            ),
            "content_token_limit": CONTENT_TOKENS,
        },
    )

    def make_batch(indices):
        rows = [encoded[index] for index in indices]
        length = max(len(row["input_ids"]) for row in rows)
        ids, masks, labels = [], [], []

        for row in rows:
            padding = length - len(row["input_ids"])
            ids.append(
                row["input_ids"]
                + [tokenizer.pad_token_id] * padding
            )
            masks.append(
                [1] * len(row["input_ids"]) + [0] * padding
            )
            labels.append(row["labels"] + [-100] * padding)

        return {
            "input_ids": torch.tensor(
                ids, dtype=torch.long, device="cuda"
            ),
            "attention_mask": torch.tensor(
                masks, dtype=torch.long, device="cuda"
            ),
        }, torch.tensor(labels, dtype=torch.long, device="cuda")

    print(f"Loading model: {source}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        source,
        dtype=torch.float32,
        attn_implementation="sdpa",
    ).to("cuda")
    model.config.use_cache = False

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, foreach=False
    )

    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng_state"])
        torch.cuda.set_rng_state(state["cuda_rng_state"])
        del state

    steps_per_pass = math.ceil(len(documents) / DOCS_PER_BATCH)
    print(f"Steps per document pass: {steps_per_pass:,}", flush=True)
    print(f"Batch composition: 6 documents + {queries_per_batch} queries", flush=True)

    reports = []
    last_checkpoint = None
    model.train()

    with (results / "training_log.jsonl").open(
        "w", encoding="utf-8"
    ) as log:
        for offset in range(args.passes):
            pass_number = completed_passes + offset + 1
            order = list(range(len(documents)))
            random.Random(SEED + pass_number).shuffle(order)
            query_rng = random.Random(SEED + 100000 + pass_number)

            doc_loss_sum = 0.0
            query_loss_sum = 0.0
            doc_tokens = 0
            query_tokens = 0

            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.perf_counter()

            for batch_number, start in enumerate(
                range(0, len(documents), DOCS_PER_BATCH),
                start=1,
            ):
                doc_indices = order[start:start + DOCS_PER_BATCH]
                query_indices = [
                    len(documents) + index
                    for index in query_rng.sample(
                        range(len(queries)), queries_per_batch
                    )
                ]
                inputs, labels = make_batch(
                    doc_indices + query_indices
                )
                n_docs = len(doc_indices)

                optimizer.zero_grad(set_to_none=True)
                output = model(**inputs, use_cache=False)

                # Causal prediction: position t predicts target t+1.
                # Prompt and padding labels remain excluded.
                shifted_labels = labels[:, 1:].contiguous()
                shifted_logits = output.logits[:, :-1, :].contiguous()

                token_losses = F.cross_entropy(
                    shifted_logits.reshape(-1, shifted_logits.shape[-1]),
                    shifted_labels.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).reshape_as(shifted_labels)

                mask = shifted_labels != -100
                loss = token_losses.sum() / mask.sum()

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite loss: pass {pass_number}, "
                        f"batch {batch_number}"
                    )

                with torch.no_grad():
                    doc_sum = token_losses[:n_docs].sum().item()
                    query_sum = token_losses[n_docs:].sum().item()
                    n_doc_tokens = mask[:n_docs].sum().item()
                    n_query_tokens = mask[n_docs:].sum().item()

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()

                global_step += 1
                doc_loss_sum += doc_sum
                query_loss_sum += query_sum
                doc_tokens += n_doc_tokens
                query_tokens += n_query_tokens

                log.write(json.dumps({
                    "pass": pass_number,
                    "batch": batch_number,
                    "global_step": global_step,
                    "document_loss": doc_sum / n_doc_tokens,
                    "query_loss": (
                        query_sum / n_query_tokens
                        if n_query_tokens else None
                    ),
                }) + "\n")

                del (
                    output, loss, token_losses, shifted_logits,
                    shifted_labels, mask, inputs, labels
                )

                if batch_number % 200 == 0:
                    query_mean = f"{query_loss_sum / query_tokens:.4f}" if query_tokens else "N/A"
                    print(
                        f"Pass {pass_number} | "
                        f"batch {batch_number}/{steps_per_pass} | "
                        f"running document loss="
                        f"{doc_loss_sum / doc_tokens:.4f} | "
                        f"query loss={query_mean}",
                        flush=True,
                    )
                    log.flush()

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            peak = torch.cuda.max_memory_allocated() / 1024**3
            optimizer.zero_grad(set_to_none=True)

            checkpoint = models / f"document_pass_{pass_number:03d}"
            checkpoint.mkdir(exist_ok=False)
            print(f"Saving: {checkpoint}", flush=True)

            model.save_pretrained(checkpoint, safe_serialization=True)
            tokenizer.save_pretrained(checkpoint)
            save_json(checkpoint / "experiment_config.json", config)
            if semantic:
                save_json(checkpoint / "paper_ids.json", sorted(semantic_to_paper.values()))
                (checkpoint / "semantic_to_paper.json").write_bytes((processed / "semantic_to_paper.json").read_bytes())
                save_json(checkpoint / "semantic_config.json", semantic_config)
            else:
                save_json(checkpoint / "paper_ids.json", sorted(valid_ids))

            torch.save(
                {
                    "completed_passes": pass_number,
                    "global_step": global_step,
                    "optimizer": optimizer.state_dict(),
                    "cpu_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state(),
                },
                checkpoint / "training_state.pt",
            )
            save_json(
                checkpoint / "checkpoint_complete.json",
                {
                    "completed_passes": pass_number,
                    "global_step": global_step,
                },
            )

            report = {
                "completed_document_passes": pass_number,
                "global_step": global_step,
                "document_loss_per_target_token": (
                    doc_loss_sum / doc_tokens
                ),
                "query_loss_per_target_token": (
                    query_loss_sum / query_tokens
                    if query_tokens else None
                ),
                "training_seconds_excluding_save": elapsed,
                "peak_allocated_gpu_gib": peak,
                "checkpoint": str(checkpoint),
            }
            reports.append(report)
            last_checkpoint = checkpoint
            save_json(results / "pass_reports.json", reports)
            print(json.dumps(report, indent=2), flush=True)

    summary = {
        "model": MODEL,
        "completed_document_passes": completed_passes + args.passes,
        "global_step": global_step,
        "last_checkpoint": str(last_checkpoint),
        "results_directory": str(results),
        "retrieval_evaluated": False,
        
    }
    save_json(results / "summary.json", summary)
    print("\nTraining completed:", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


