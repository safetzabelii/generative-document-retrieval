"""Build a DSI inspired hierarchy from document text.. never reads Study/Test."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hierarchy(vectors, paper_ids, branches=10, leaf_size=100, seed=42):
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits
    if len(paper_ids) != len(set(paper_ids)) or len(vectors) != len(paper_ids):
        raise ValueError("Duplicate IDs or mismatched embeddings")
    if branches < 2 or leaf_size < 1 or not np.isfinite(vectors).all():
        raise ValueError("Invalid clustering inputs")
    mapping, leaves = {}, []

    def visit(indices, prefix):
        indices = sorted(indices, key=lambda i: paper_ids[i])
        if len(indices) <= leaf_size:
            groups = None
        else:
            with threadpool_limits(limits=1):
                labels = KMeans(n_clusters=min(branches, len(indices)), n_init=10,
                                max_iter=300, random_state=seed, algorithm="lloyd").fit_predict(vectors[indices])
            groups = [[indices[j] for j in range(len(indices)) if labels[j] == label]
                      for label in sorted(set(labels))]
            # Identical vectors can produce a single cluster: terminate safely.
            if len(groups) < 2 or len(prefix) >= 20:
                groups = None
        if groups is None:
            leaves.append({"prefix": prefix, "size": len(indices)})
            for number, i in enumerate(indices):
                mapping[paper_ids[i]] = "-".join(map(str, prefix + [number]))
            return
        groups.sort(key=lambda g: min(paper_ids[i] for i in g))
        for number, group in enumerate(groups):
            visit(group, prefix + [number])

    visit(list(range(len(paper_ids))), [])
    if len(mapping) != len(paper_ids) or len(set(mapping.values())) != len(mapping):
        raise ValueError("Mapping is not one-to-one")
    return mapping, leaves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=os.environ.get("IR_PROCESSED_DIR"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--recorded", action="store_true",
                        help="Reuse the paper mapping after verifying the training data hashes")
    args = parser.parse_args()
    if args.processed is None or args.batch_size < 1:
        raise SystemExit("Set IR_PROCESSED_DIR or --processed; batch size must be positive.")
    if not os.environ.get("HF_HOME"):
        raise SystemExit("Set HF_HOME to your netstore cache before downloading models.")
    doc_path = args.processed / "indexing_train.jsonl"
    query_path = args.processed / "retrieval_train.jsonl"
    documents = [json.loads(l) for l in doc_path.read_text().splitlines() if l.strip()]
    queries = [json.loads(l) for l in query_path.read_text().splitlines() if l.strip()]
    ids = [str(r["paper_id"]) for r in documents]
    if not documents or len(ids) != len(set(ids)) or any(r["target"] != i for r, i in zip(documents, ids)):
        raise ValueError("Expected original arXiv-ID document examples")
    valid_ids = set(ids)
    if any(r["target"] not in valid_ids for r in queries):
        raise ValueError("Training target missing from collection")
    if args.recorded:
        recorded = Path(__file__).resolve().parents[2] / "config/semantic_ids"
        report = json.loads((recorded / "semantic_config.json").read_text())
        inverse_path = recorded / "semantic_to_paper.json"
        if (sha(doc_path) != report["source_document_sha256"]
                or sha(query_path) != report["source_query_sha256"]
                or sha(inverse_path) != report["mapping_sha256"]):
            raise ValueError("Training data or mapping differs from the paper run.")
        inverse = json.loads(inverse_path.read_text())
        if len(inverse) != len(ids) or set(inverse.values()) != valid_ids:
            raise ValueError("Invalid recorded mapping.")
        mapping = {paper: key for key, paper in inverse.items()}
        args.output.mkdir(parents=True, exist_ok=False)
        write_examples(args.output, documents, queries, ids, mapping)
        for filename, key in [("indexing_train.jsonl", "document_data_sha256"),
                              ("retrieval_train.jsonl", "query_data_sha256"),
                              ("semantic_to_paper.json", "mapping_sha256")]:
            if sha(args.output / filename) != report[key]:
                raise ValueError(f"Recorded hash mismatch for {filename}")
        report["preparation"] = "Reused recorded mapping. Versions describe the original build."
        finish(args.output, report)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    import transformers
    import sklearn
    from transformers import AutoModel, AutoTokenizer
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModel.from_pretrained(args.model, revision=args.revision).to(args.device).eval()
    chunks = []
    for start in range(0, len(documents), args.batch_size):
        texts = [r["input"].removeprefix("index: ") for r in documents[start:start + args.batch_size]]
        batch = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(args.device)
        with torch.inference_mode():
            tokens = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(tokens.dtype)
            vectors = (tokens * mask).sum(1) / mask.sum(1).clamp(min=1)
            vectors = torch.nn.functional.normalize(vectors, p=2, dim=1)
        chunks.append(vectors.cpu().numpy().astype("float32"))
        if start % (args.batch_size * 50) == 0:
            print(f"Embedded {min(start + args.batch_size, len(documents))}/{len(documents)}", flush=True)
    embeddings = np.concatenate(chunks)
    np.save(args.output / "embeddings.npy", embeddings)
    print("Clustering document embeddings...", flush=True)
    mapping, leaves = hierarchy(embeddings, ids)
    write_examples(args.output, documents, queries, ids, mapping)
    for name, value in [("embedding_paper_ids.json", ids), ("leaves.json", leaves)]:
        (args.output / name).write_text(json.dumps(value, indent=2, sort_keys=True))
    report = {"identifier_scheme": "hierarchical_kmeans_v1", "documents": len(ids),
              "query_examples": len(queries), "embedding_model": args.model,
              "embedding_revision": getattr(model.config, "_commit_hash", None),
              "requested_revision": args.revision, "embedding_token_limit": 256,
              "pooling": "attention-masked mean; L2 normalized", "branches": 10,
              "leaf_size": 100, "seed": 42, "kmeans_n_init": 10,
              "leaf_suffix": "position in arXiv-ID-sorted leaf", "leaves": len(leaves),
              "largest_leaf": max(x["size"] for x in leaves),
              "source_document_sha256": sha(doc_path), "source_query_sha256": sha(query_path),
              "mapping_sha256": sha(args.output / "semantic_to_paper.json"),
              "document_data_sha256": sha(args.output / "indexing_train.jsonl"),
              "query_data_sha256": sha(args.output / "retrieval_train.jsonl"),
              "python": platform.python_version(), "numpy": np.__version__,
              "sklearn": sklearn.__version__, "torch": torch.__version__,
              "transformers": transformers.__version__, "study_queries_used": False,
              "test_queries_used": False,
              "limitations": "DSI-inspired adaptation, not exact reproduction. Extra pretrained encoder and identifier token lengths differ from baseline. Corpus-wide text used without Study/Test queries or judgments."}
    finish(args.output, report)


def write_examples(output, documents, queries, ids, mapping):
    inverse = {v: k for k, v in mapping.items()}
    for name, value in [("paper_to_semantic.json", mapping), ("semantic_to_paper.json", inverse),
                        ("paper_ids.json", sorted(ids))]:
        (output / name).write_text(json.dumps(value, indent=2, sort_keys=True))
    for name, rows in [("indexing_train.jsonl", documents), ("retrieval_train.jsonl", queries)]:
        with (output / name).open("w") as f:
            for row in rows:
                new = dict(row)
                new["target"] = mapping[row["target"]]
                f.write(json.dumps(new) + "\n")


def finish(output, report):
    (output / "semantic_config.json").write_text(json.dumps(report, indent=2))
    (output / "complete.json").write_text(json.dumps({"mapping_sha256": report["mapping_sha256"]}))
    print(json.dumps(report, indent=2), flush=True)
    print("Prepared semantic data:", output, flush=True)


