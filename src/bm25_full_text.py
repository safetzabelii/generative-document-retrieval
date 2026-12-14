import csv
import json
import math
import re
import sqlite3
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DATABASE = ROOT / "data" / "bm25_full_text.sqlite"
RESULTS = ROOT / "results" / "bm25_full_text"

# - Title, abstract, and paragraph text have equal weight.
# - Unicode tokenization.
# - No stemming or stopword removal.
# - SQLite BM25 defaults: k1 = 1.2, b = 0.75.
# - Exact repeated text is removed after whitespace normalization.


def build_index():
    """Build a separate full-text index from the paper JSON files."""
    files = sorted((RAW / "JSON Files").rglob("*.json"))
    files = [
        path
        for path in files
        if "__MACOSX" not in path.parts
        and not path.name.startswith("._")
    ]

    if not files:
        raise ValueError(
            "No paper JSON files found in data/raw/JSON Files"
        )

    with sqlite3.connect(DATABASE) as connection:
        # Keep the rebuild inside a transaction so a failure
        # does not leave a partially rebuilt index.
        connection.execute("BEGIN")
        connection.execute("DROP TABLE IF EXISTS papers")

        connection.execute("""
            CREATE VIRTUAL TABLE papers USING fts5(
                paper_id UNINDEXED,
                title,
                abstract,
                body,
                tokenize='unicode61'
            )
        """)

        seen_ids = set()

        for number, path in enumerate(files, start=1):
            paper = json.loads(path.read_text(encoding="utf-8"))

            paper_id = str(paper["paper_id"])
            title = paper["title"]
            abstract = paper["abstract"]
            paragraphs = paper["paragraphs"]

            if paper_id in seen_ids:
                raise ValueError(f"Duplicate paper ID: {paper_id}")

            seen_ids.add(paper_id)

            if not isinstance(title, str):
                raise ValueError(f"Invalid title: {path}")

            if not isinstance(abstract, str):
                raise ValueError(f"Invalid abstract: {path}")

            if not isinstance(paragraphs, dict):
                raise ValueError(
                    f"Expected paragraph dictionary: {path}"
                )

            # Some papers repeat their abstract in the paragraphs.
            # Avoiding indexing the same text again.
            seen_text = {
                " ".join(title.split()),
                " ".join(abstract.split()),
            }
            body_parts = []

            for text in paragraphs.values():
                if not isinstance(text, str):
                    raise ValueError(f"Invalid paragraph: {path}")

                normalized = " ".join(text.split())

                if normalized and normalized not in seen_text:
                    seen_text.add(normalized)
                    body_parts.append(text)

            body = "\n".join(body_parts)

            connection.execute(
                "INSERT INTO papers VALUES (?, ?, ?, ?)",
                (paper_id, title, abstract, body),
            )

            if number % 5000 == 0:
                print(
                    f"Indexed {number:,} papers...",
                    flush=True,
                )

    print(f"Finished: indexed {len(seen_ids):,} papers.")
    print(f"Index saved to: {DATABASE}")


def search(connection, query, limit=100):
    """Return ranked paper IDs, titles, and SQLite BM25 scores."""
    terms = list(
        dict.fromkeys(
            re.findall(r"[^\W_]+", query.lower())
        )
    )

    if not terms:
        return []

    # Quote terms to prevent punctuation from becoming FTS syntax.
    # OR allowing documents matching any query term to be considered.
    expression = " OR ".join(
        f'"{term}"' for term in terms
    )

    # SQLite BM25 uses lower scores for better matches.
    # Paper ID breaks score ties deterministically.
    return connection.execute("""
        SELECT paper_id, title, bm25(papers) AS score
        FROM papers
        WHERE papers MATCH ?
        ORDER BY score ASC, paper_id ASC
        LIMIT ?
    """, (expression, limit)).fetchall()


def load_qrels(path):
    """Read query-to-paper relevance judgments."""
    judgments = {}

    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue

            query_id, _, paper_id, grade = line.split()

            judgments.setdefault(query_id, {})[paper_id] = int(
                grade
            )

    return judgments


def score_query(ranked_ids, judgments):
    """Calculate metrics for a single query."""
    # Both grade 1 and grade 2 count as relevant for MRR and Recall.
    relevant = {
        paper_id
        for paper_id, grade in judgments.items()
        if grade > 0
    }

    reciprocal_rank = next(
        (
            1 / rank
            for rank, paper_id in enumerate(ranked_ids[:10], 1)
            if paper_id in relevant
        ),
        0.0,
    )

    recall = (
        len(set(ranked_ids[:100]) & relevant) / len(relevant)
        if relevant
        else 0.0
    )

    # Linear gains: grade 2 contributes twice as much as grade 1.
    def dcg(grades):
        return sum(
            grade / math.log2(rank + 1)
            for rank, grade in enumerate(grades, 1)
        )

    actual_dcg = dcg(
        [
            judgments.get(paper_id, 0)
            for paper_id in ranked_ids[:10]
        ]
    )

    ideal_dcg = dcg(
        sorted(judgments.values(), reverse=True)[:10]
    )

    ndcg = (
        actual_dcg / ideal_dcg
        if ideal_dcg
        else 0.0
    )

    return {
        "nDCG@10": ndcg,
        "MRR@10": reciprocal_rank,
        "Recall@100": recall,
    }


def evaluate(connection):
    """Evaluate the full-text baseline on the Study queries."""
    queries = json.loads(
        (RAW / "Study.json").read_text(encoding="utf-8")
    )
    qrels = load_qrels(RAW / "Study_paper_qrel.tsv")

    query_ids = [
        str(query["query_id"])
        for query in queries
    ]

    if not queries:
        raise ValueError("Study queries are empty.")

    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Study contains duplicate query IDs.")

    if set(query_ids) != set(qrels):
        raise ValueError(
            "Study query IDs and qrel query IDs do not match."
        )

    indexed_ids = {
        row[0]
        for row in connection.execute(
            "SELECT paper_id FROM papers"
        )
    }

    judged_ids = {
        paper_id
        for judgments in qrels.values()
        for paper_id in judgments
    }

    missing = judged_ids - indexed_ids

    if missing:
        raise ValueError(
            f"{len(missing)} judged papers are missing from the index."
        )

    RESULTS.mkdir(parents=True, exist_ok=True)

    run_path = RESULTS / "bm25_study_run.tsv"
    metrics_path = RESULTS / "bm25_study_metrics.json"
    per_query_path = RESULTS / "bm25_study_per_query.json"

    per_query = []

    with run_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.writer(handle, delimiter="\t")

        for number, query in enumerate(queries, start=1):
            query_id = str(query["query_id"])
            hits = search(
                connection,
                query["query"],
                limit=100,
            )

            ranked_ids = [
                hit[0]
                for hit in hits
            ]

            for rank, (paper_id, title, score) in enumerate(
                hits,
                start=1,
            ):
                # Negate SQLite scores so higher is better
                # in the saved TREC-style run.
                writer.writerow([
                    query_id,
                    "Q0",
                    paper_id,
                    rank,
                    -score,
                    "sqlite_bm25_full_text",
                ])

            metrics = score_query(
                ranked_ids,
                qrels[query_id],
            )

            per_query.append({
                "query_id": query_id,
                **metrics,
            })

            if number % 25 == 0:
                print(
                    f"Evaluated {number}/{len(queries)} queries...",
                    flush=True,
                )

    averages = {
        metric: sum(
            row[metric]
            for row in per_query
        ) / len(per_query)
        for metric in (
            "nDCG@10",
            "MRR@10",
            "Recall@100",
        )
    }

    report = {
        "system": "SQLite FTS5 BM25",
        "experiment": "full_text",
        "python_version": sys.version,
        "sqlite_version": sqlite3.sqlite_version,
        "documents": len(indexed_ids),
        "queries": len(queries),
        "fields": [
            "title",
            "abstract",
            "paragraphs",
        ],
        "paragraph_deduplication": (
            "Exact text after whitespace normalization; "
            "includes title and abstract"
        ),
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

    metrics_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    per_query_path.write_text(
        json.dumps(per_query, indent=2),
        encoding="utf-8",
    )

    print("\nFull-text BM25 results:")
    print(json.dumps(averages, indent=2))
    print(f"\nResults saved to: {RESULTS}")


def main():
    if len(sys.argv) < 2:
        raise SystemExit(
            "Usage:\n"
            "  python src/bm25_full_text.py build\n"
            '  python src/bm25_full_text.py search "your query"\n'
            "  python src/bm25_full_text.py evaluate"
        )

    command = sys.argv[1]

    if command == "build":
        build_index()
        return

    if command not in {"search", "evaluate"}:
        raise SystemExit(
            "Choose build, search, or evaluate."
        )

    if not DATABASE.exists():
        raise SystemExit(
            "Build the full-text index first:\n"
            "python src/bm25_full_text.py build"
        )

    with sqlite3.connect(DATABASE) as connection:
        if command == "evaluate":
            evaluate(connection)
        else:
            if len(sys.argv) < 3:
                raise SystemExit(
                    'Provide a query after "search".'
                )

            query = " ".join(sys.argv[2:])
            hits = search(
                connection,
                query,
                limit=10,
            )

            if not hits:
                print("No matching papers found.")

            for rank, (paper_id, title, _) in enumerate(
                hits,
                start=1,
            ):
                print(f"{rank}. [{paper_id}] {title}")


if __name__ == "__main__":
    main()