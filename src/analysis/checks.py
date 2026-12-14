"""Verify the paper's Test candidate coverage, oracle rankings and overlap."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from src.runner import score_run


def ideal_dcg(grades):
    return sum(grade / math.log2(i + 2)
               for i, grade in enumerate(sorted(grades, reverse=True)[:10]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2] / "results/test"
    topics = args.data / "Test.json"
    qrels = args.data / "Test_paper_qrels.tsv"
    gold = defaultdict(dict)
    for line in qrels.read_text().splitlines():
        if line.strip():
            query, _, doc, grade = line.split()
            gold[query][doc] = max(int(grade), gold[query].get(doc, 0))
    relevant = {q: {doc for doc, g in grades.items() if g > 0} for q, grades in gold.items()}
    if len(gold) != 250 or not all(relevant.values()):
        raise ValueError("Expected 250 Test queries with positive judgments.")

    def mean(values):
        return math.fsum(values) / len(gold)

    runs = {}
    for row in json.loads((root / "comparison.json").read_text()):
        name = row["system"]
        path = root.parent / row["source"]
        # The shared scorer checks duplicate documents, query IDs and rank order..
        report = score_run(path, topics, qrels)
        if abs(report["metrics"]["Recall@100"] - row["Recall@100"]) >= 1e-10:
            raise ValueError(f"Recall differs from saved results for {name}")
        ranks = defaultdict(dict)
        for line in path.read_text().splitlines():
            q, _, doc, rank, _, _ = line.split()
            ranks[q][int(rank)] = doc
        if any(len(ranks[q]) != 100 for q in gold):
            raise ValueError(f"Expected 100 candidates per query for {name}")

        counts, recalls = [], []
        for k in (1, 10, 100):
            candidates = {q: {ranks[q][i] for i in range(1, k + 1)} for q in gold}
            counts.append(sum(bool(candidates[q] & relevant[q]) for q in gold))
            recalls.append(mean(len(candidates[q] & relevant[q]) / len(relevant[q]) for q in gold))
        runs[name] = candidates
        oracle = mean(ideal_dcg(gold[q].get(doc, 0) for doc in candidates[q])
                      / ideal_dcg(gold[q].values()) for q in gold)
        print(name, "hits", counts, "recall", recalls, "oracle", oracle)

    semantic = runs["semantic_selected"]
    if semantic != runs["semantic_reranked"]:
        raise ValueError("Reranking changed the semantic candidate set.")
    for name in ("bm25_title_abstract", "bm25_full_text", "qwen_selected"):
        other = runs[name]
        overlap = Counter((bool(other[q] & relevant[q]), bool(semantic[q] & relevant[q]))
                          for q in gold)
        print(name, "(other hit, semantic hit)", overlap)
        print("Union recall", mean(len((semantic[q] | other[q]) & relevant[q])
                                  / len(relevant[q]) for q in gold))
