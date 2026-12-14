import argparse
import hashlib
import json
import math
import os
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path.write_text(
        json.dumps(value, indent=2), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        GenerationConfig,
    )


    if not os.environ.get("IR_PROCESSED_DIR"):
        raise SystemExit("Use ./run.sh with the corresponding command.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable.")

    torch.set_num_threads(4)
    torch.manual_seed(42)

    checkpoint = args.checkpoint.resolve()
    if not (checkpoint / "checkpoint_complete.json").exists():
        raise ValueError("Incomplete checkpoint.")

    config = json.loads(
        (checkpoint / "experiment_config.json").read_text()
    )
    if config.get("model") != "Qwen/Qwen3-0.6B":
        raise ValueError("Expected our full-collection Qwen checkpoint.")

    processed = Path(os.environ["IR_PROCESSED_DIR"])
    document_path = processed / "indexing_train.jsonl"
    query_path = processed / "retrieval_train.jsonl"

    for path, key in [
        (document_path, "document_data_sha256"),
        (query_path, "query_data_sha256"),
    ]:
        if sha256(path) != config[key]:
            raise ValueError(f"Training-data mismatch: {path.name}")

    documents = read_jsonl(document_path)
    queries = read_jsonl(query_path)
    supervised_ids = {row["target"] for row in queries}

    paper_ids = json.loads(
        (checkpoint / "paper_ids.json").read_text()
    )
    if len(paper_ids) != len(set(paper_ids)):
        raise ValueError("Duplicate candidate IDs.")
    if {row["target"] for row in documents} != set(paper_ids):
        raise ValueError("Document IDs differ from checkpoint IDs.")

    groups = {
        "documents_with_query_supervision": [
            row for row in documents
            if row["target"] in supervised_ids
        ],
        "documents_without_query_supervision": [
            row for row in documents
            if row["target"] not in supervised_ids
        ],
    }

    rng = random.Random(42)
    samples = {}
    for name, rows in groups.items():
        if len(rows) < 50:
            raise ValueError(f"Not enough documents in {name}")
        samples[name] = rng.sample(rows, 50)

    project = Path(__file__).resolve().parents[2]
    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    results = project / "results" / "qwen_document_diagnostics" / run_id
    results.mkdir(parents=True, exist_ok=False)

    save_json(
        results / "sampled_paper_ids.json",
        {
            name: [row["target"] for row in rows]
            for name, rows in samples.items()
        },
    )

    print(f"Loading checkpoint: {checkpoint}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("Missing end token.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    allowed = defaultdict(set)
    token_to_paper = {}
    max_target_length = 0

    for paper_id in paper_ids:
        tokens = tokenizer.encode(paper_id, add_special_tokens=False)
        key = tuple(tokens)
        if key in token_to_paper:
            raise ValueError("Duplicate tokenized ID.")
        if eos in tokens:
            raise ValueError("Unexpected end token inside an ID.")

        token_to_paper[key] = paper_id
        sequence = tokens + [eos]
        max_target_length = max(max_target_length, len(sequence))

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

    generation = GenerationConfig(
        do_sample=False,
        num_beams=100,
        num_return_sequences=100,
        max_new_tokens=max_target_length,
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

    report = {
        "checkpoint": str(checkpoint),
        "candidate_papers": len(paper_ids),
        "beam_width": 100,
        "content_token_limit": config["content_token_limit"],
        "seed": 42,
        "groups": {},
    }
    cases = []

    for group, rows in samples.items():
        hits = {1: 0, 10: 0, 100: 0}

        for number, row in enumerate(rows, start=1):
            content_ids = tokenizer.encode(
                row["input"], add_special_tokens=False
            )[:config["content_token_limit"]]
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
            prompt_length = len(prompt)

            def allowed_tokens(batch_id, input_ids):
                prefix = tuple(input_ids[prompt_length:].tolist())
                if eos in prefix:
                    return [tokenizer.pad_token_id]
                if prefix not in allowed:
                    raise RuntimeError("Unexpected generated ID prefix.")
                return allowed[prefix]

            inputs = torch.tensor(
                [prompt], dtype=torch.long, device="cuda"
            )

            with torch.inference_mode():
                output = model.generate(
                    input_ids=inputs,
                    attention_mask=torch.ones_like(inputs),
                    generation_config=generation,
                    prefix_allowed_tokens_fn=allowed_tokens,
                    logits_to_keep=1,
                )

            sequences = output.sequences[:, prompt_length:].tolist()
            scores = output.sequences_scores.detach().cpu().tolist()
            ranked = {}

            for sequence, score in zip(sequences, scores):
                if eos not in sequence:
                    raise RuntimeError("Generated ID has no end token.")
                key = tuple(sequence[:sequence.index(eos)])
                paper_id = token_to_paper.get(key)
                if paper_id is None or not math.isfinite(score):
                    raise RuntimeError("Invalid ID or score.")
                ranked[paper_id] = max(
                    score, ranked.get(paper_id, -math.inf)
                )

            ranking = sorted(
                ranked.items(), key=lambda item: (-item[1], item[0])
            )
            if len(ranking) != 100:
                raise RuntimeError("Expected 100 unique ranked IDs.")

            ordered_ids = [paper_id for paper_id, _ in ranking]
            target = row["target"]
            rank = (
                ordered_ids.index(target) + 1
                if target in ordered_ids else None
            )

            for cutoff in hits:
                if rank is not None and rank <= cutoff:
                    hits[cutoff] += 1

            cases.append({
                "group": group,
                "target": target,
                "rank_within_returned_100": rank,
                "top_10": [
                    {"paper_id": paper_id, "score": score}
                    for paper_id, score in ranking[:10]
                ],
            })
            save_json(results / "cases.json", cases)

            if number % 10 == 0:
                print(
                    f"{group}: {number}/{len(rows)} | "
                    f"top-1 correct={hits[1]} | "
                    f"top-100 correct={hits[100]}",
                    flush=True,
                )

            del output, inputs

        report["groups"][group] = {
            "cases": len(rows),
            **{
                f"Hits@{cutoff}": count / len(rows)
                for cutoff, count in hits.items()
            },
        }
        save_json(results / "summary.json", report)

    print(json.dumps(report, indent=2), flush=True)
    print(f"Saved to: {results}", flush=True)


