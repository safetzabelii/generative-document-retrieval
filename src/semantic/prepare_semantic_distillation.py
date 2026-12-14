"""Audit Train teacher preferences; default pool requires two explicit judgments."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify(preferred, other, judgments):
    a, b = judgments.get(preferred), judgments.get(other)
    if a is None or b is None:
        if a is None and b is not None and b > 0:
            return "unjudged_above_positive_excluded"
        return "involves_unjudged_excluded"
    if a < b:
        return "contradicts_grade_excluded"
    if a == b:
        return "equal_grade_excluded"
    return "agrees_with_strict_grade"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--teacher-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raw = Path(os.environ["IR_DATA_DIR"])
    source = args.checkpoint.resolve()
    teacher = args.teacher_dir.resolve()
    cfg = json.loads((source / "experiment_config.json").read_text())
    tc = json.loads((teacher / "config.json").read_text())
    ts = json.loads((teacher / "summary.json").read_text())
    if not (source / "checkpoint_complete.json").exists():
        raise ValueError("Incomplete checkpoint")
    if cfg.get("identifier_scheme") != "hierarchical_kmeans_v1":
        raise ValueError("Expected semantic checkpoint")
    if ts.get("evaluation_split") != "Train" or tc.get("study_used") is not False or tc.get("test_used") is not False:
        raise ValueError("Teacher data must be Train only")
    if Path(tc["student_checkpoint"]).resolve() != source:
        raise ValueError("Teacher candidates used a different checkpoint")
    mapping_path = source / "semantic_to_paper.json"
    if sha(mapping_path) != cfg["mapping_sha256"] or tc.get("mapping_sha256") != cfg["mapping_sha256"]:
        raise ValueError("Mapping mismatch")
    mapping = json.loads(mapping_path.read_text())
    inverse = {paper: sid for sid, paper in mapping.items()}
    if len(mapping) != len(inverse):
        raise ValueError("Mapping not bijective")
    for filename, key in [("Train.json", "train_queries_sha256"), ("Train_paper_qrel.tsv", "train_qrels_sha256")]:
        if sha(raw / filename) != tc[key]:
            raise ValueError("Teacher provenance mismatch: " + filename)
    topics = json.loads((raw / "Train.json").read_text())
    qids = {str(r["query_id"]) for r in topics}
    if len(qids) != len(topics):
        raise ValueError("Duplicate training query")
    judgments = defaultdict(dict)
    for line in (raw / "Train_paper_qrel.tsv").read_text().splitlines():
        if not line.strip():
            continue
        q, _, paper, grade = line.split()
        grade = int(grade)
        if q not in qids or paper not in inverse or grade < 0:
            raise ValueError("Invalid Train judgment")
        judgments[q][paper] = max(grade, judgments[q].get(paper, grade))
    scores_path = teacher / "teacher_scores.jsonl"
    scores = defaultdict(list)
    for line in scores_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        q = str(row["query_id"])
        if q not in qids or row["paper_id"] not in inverse or not math.isfinite(float(row["teacher_score"])):
            raise ValueError("Invalid teacher score row")
        scores[q].append(row)
    if set(scores) != qids:
        raise ValueError("Teacher query coverage mismatch")
    counts = Counter()
    pairs = []
    for q in sorted(scores):
        rows = sorted(scores[q], key=lambda r: r["teacher_rank"])
        if len(rows) != 100 or len({r["paper_id"] for r in rows}) != 100 or [r["teacher_rank"] for r in rows] != list(range(1, 101)):
            raise ValueError("Invalid teacher ranking: " + q)
        if any(float(a["teacher_score"]) < float(b["teacher_score"]) for a, b in zip(rows, rows[1:])):
            raise ValueError("Teacher scores disagree with ranks")
        for i, a in enumerate(rows):
            for b in rows[i + 1:]:
                counts["all_pairs"] += 1
                if a["teacher_score"] <= b["teacher_score"]:
                    counts["teacher_score_tie_excluded"] += 1
                    continue
                category = classify(a["paper_id"], b["paper_id"], judgments[q])
                counts[category] += 1
                if category != "agrees_with_strict_grade":
                    continue
                pairs.append({"query_id": q, "preferred_paper_id": a["paper_id"],
                              "other_paper_id": b["paper_id"],
                              "preferred_semantic_id": inverse[a["paper_id"]],
                              "other_semantic_id": inverse[b["paper_id"]],
                              "preferred_grade": judgments[q][a["paper_id"]],
                              "other_grade": judgments[q][b["paper_id"]],
                              "teacher_preferred_rank": a["teacher_rank"],
                              "teacher_other_rank": b["teacher_rank"]})
    args.output.mkdir(parents=True, exist_ok=False)
    pair_path = args.output / "pairs.jsonl"
    pair_path.write_text("".join(json.dumps(p) + "\n" for p in pairs))
    summary = {"checkpoint": str(source), "teacher_directory": str(teacher),
               "training_queries": len(qids), "candidate_pairs_audited": dict(counts),
               "eligible_pairs": len(pairs), "eligible_queries": len({p["query_id"] for p in pairs}),
               "policy": "Only teacher preferences agreeing with two explicit, unequal relevance grades. No unjudged or equal-grade pair is a training preference.",
               "mapping_sha256": cfg["mapping_sha256"], "teacher_scores_sha256": sha(scores_path),
               "train_queries_sha256": tc["train_queries_sha256"], "train_qrels_sha256": tc["train_qrels_sha256"],
               "pairs_sha256": sha(pair_path), "study_used": False, "test_used": False,
               "ready_for_pilot": bool(pairs),
               "limitation": "Conservative teacher-filtered graded-pair experiment, not exact DGR. May cover few queries and cannot teach preferences involving unjudged documents. Audit coverage before choosing to train."}
    (args.output / "audit.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print("Saved to:", args.output, flush=True)


