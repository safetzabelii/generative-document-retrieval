import csv
import json
import math
import re
import sqlite3
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DATABASE = ROOT / "data" / "bm25.sqlite"
RESULTS = ROOT / "results"

# Keep this configuration fixed for the initial baseline.
# Index titles and abstracts with equal weight.
# No stemming or stopword removal.
# SQLite BM25 defaults: k1 = 1.2, b = 0.75.


def build_index():
    files = sorted((RAW / "JSON Files").rglob("*.json"))
    files = [
        path for path in files
        if "__MACOSX" not in path.parts
        and not path.name.startswith("._")
    ]
    if not files:
        raise ValueError("No paper JSON files found in data/raw/JSON Files")

    with sqlite3.connect(DATABASE) as connection:
        # A transaction prevents a failed rebuild from saving a partial index.
        connection.execute("BEGIN")
        connection.execute("DROP TABLE IF EXISTS papers")
        connection.execute("""
            CREATE VIRTUAL TABLE papers USING fts5(
                paper_id UNINDEXED,
                title,
                abstract,
                tokenize='unicode61'
            )
        """)

        seen = set()
        for number, path in enumerate(files, start=1):
            paper = json.loads(path.read_text(encoding="utf-8"))
            paper_id = str(paper["paper_id"])

            if paper_id in seen:
                raise ValueError(f"Duplicate paper ID: {paper_id}")
            seen.add(paper_id)

            title = paper["title"]
            abstract = paper["abstract"]
            if not isinstance(title, str) or not isinstance(abstract, str):
                raise ValueError(f"Invalid title or abstract: {path}")

            connection.execute(
                "INSERT INTO papers VALUES (?, ?, ?)",
                (paper_id, title, abstract),
            )

            if number % 5000 == 0:
                print(f"Indexed {number:,} papers...", flush=True)

    print(f"Finished: indexed {len(seen):,} papers.")


def search(connection, query, limit=100):
    # Quote individual terms so query punctuation cannot become SQL/FTS syntax.
    terms = list(dict.fromkeys(re.findall(r"[^\W_]+", query.lower())))
    if not terms:
        return []

    expression = " OR ".join(f'"{term}"' for term in terms)

    # SQLite's BM25 scores are lower for better matches.
    # paper_id provides deterministic ordering for tied scores.
    return connection.execute("""
        SELECT paper_id, title, bm25(papers) AS score
        FROM papers
        WHERE papers MATCH ?
        ORDER BY score ASC, paper_id ASC
        LIMIT ?
    """, (expression, limit)).fetchall()


def load_qrels(path):
    judgments = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            query_id, _, paper_id, grade = line.split()
            judgments.setdefault(query_id, {})[paper_id] = int(grade)
    return judgments


def score_query(ranked_ids, judgments):
    # Grades >= 1 count as relevant for MRR and Recall.
    relevant = {doc for doc, grade in judgments.items() if grade > 0}

    reciprocal_rank = next(
        (1 / rank for rank, doc in enumerate(ranked_ids[:10], 1)
         if doc in relevant),
        0.0,
    )

    recall = (
        len(set(ranked_ids[:100]) & relevant) / len(relevant)
        if relevant else 0.0
    )

    # Linear relevance gains: grade 2 contributes twice grade 1.
    def dcg(grades):
        return sum(
            grade / math.log2(rank + 1)
            for rank, grade in enumerate(grades, 1)
        )

    actual = dcg([judgments.get(doc, 0) for doc in ranked_ids[:10]])
    ideal = dcg(sorted(judgments.values(), reverse=True)[:10])
    ndcg = actual / ideal if ideal else 0.0

    return {
        "nDCG@10": ndcg,
        "MRR@10": reciprocal_rank,
        "Recall@100": recall,
    }


def evaluate(connection):
    queries = json.loads(
        (RAW / "Study.json").read_text(encoding="utf-8")
    )
    qrels = load_qrels(RAW / "Study_paper_qrel.tsv")
    query_ids = [str(query["query_id"]) for query in queries]

    if not queries or len(query_ids) != len(set(query_ids)):
        raise ValueError("Study queries are empty or contain duplicate IDs.")
    if set(query_ids) != set(qrels):
        raise ValueError("Study query IDs and qrel query IDs do not match.")

    indexed = {
        row[0] for row in connection.execute("SELECT paper_id FROM papers")
    }
    judged = {doc for judgments in qrels.values() for doc in judgments}
    missing = judged - indexed
    if missing:
        raise ValueError(f"{len(missing)} judged papers are missing from index.")

    RESULTS.mkdir(exist_ok=True)
    per_query = []

    with (RESULTS / "bm25_study_run.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle, delimiter="\t")

        for number, query in enumerate(queries, start=1):
            query_id = str(query["query_id"])
            hits = search(connection, query["query"])
            ranked_ids = [hit[0] for hit in hits]

            for rank, (paper_id, title, score) in enumerate(hits, 1):
                # Negate SQLite scores: higher is better in saved run files.
                writer.writerow([
                    query_id, "Q0", paper_id, rank, -score, "sqlite_bm25"
                ])

            metrics = score_query(ranked_ids, qrels[query_id])
            per_query.append({"query_id": query_id, **metrics})

            if number % 25 == 0:
                print(f"Evaluated {number}/{len(queries)} queries...", flush=True)

    averages = {
        metric: sum(row[metric] for row in per_query) / len(per_query)
        for metric in ("nDCG@10", "MRR@10", "Recall@100")
    }

    report = {
        "system": "SQLite FTS5 BM25",
        "python_version": sys.version,
        "sqlite_version": sqlite3.sqlite_version,
        "documents": len(indexed),
        "queries": len(queries),
        "fields": ["title", "abstract"],
        "tokenizer": "unicode61",
        "stemming": False,
        "stopword_removal": False,
        "k1": 1.2,
        "b": 0.75,
        "ndcg_gain": "linear",
        "binary_relevance_threshold": 1,
        "unjudged_documents": "treated as nonrelevant",
        "metrics": averages,
    }

    (RESULTS / "bm25_study_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (RESULTS / "bm25_study_per_query.json").write_text(
        json.dumps(per_query, indent=2), encoding="utf-8"
    )

    print(json.dumps(averages, indent=2))


def main():
    if len(sys.argv) < 2:
        raise SystemExit(
            'Use: python src/bm25_baseline.py build | evaluate | search "query"'
        )

    command = sys.argv[1]
    if command == "build":
        build_index()
        return

    if command not in {"search", "evaluate"}:
        raise SystemExit("Choose build, search, or evaluate.")
    if not DATABASE.exists():
        raise SystemExit("Build the index first.")

    with sqlite3.connect(DATABASE) as connection:
        if command == "evaluate":
            evaluate(connection)
        else:
            if len(sys.argv) < 3:
                raise SystemExit('Provide a query after "search".')
            query = " ".join(sys.argv[2:])
            for rank, (paper_id, title, _) in enumerate(
                search(connection, query, limit=10), 1
            ):
                print(f"{rank}. [{paper_id}] {title}")


if __name__ == "__main__":
    main()