import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUTPUT = ROOT / "data" / "processed"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path, examples):
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(
                json.dumps(example, ensure_ascii=False) + "\n"
            )


def main():
    # Only Train queries and Train judgments are used.
    queries = read_json(RAW / "Train.json")
    query_by_id = {}

    for query in queries:
        query_id = str(query["query_id"])
        text = query["query"]

        if query_id in query_by_id:
            raise ValueError(f"Duplicate query ID: {query_id}")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Invalid query text: {query_id}")

        query_by_id[query_id] = text.strip()

    if not query_by_id:
        raise ValueError("No training queries found.")

    # Group judgments by query-paper pair.
    # Preserve all grades so duplicate conflicts are documented.
    grades_by_pair = {}
    qrel_rows = 0

    with (RAW / "Train_paper_qrel.tsv").open(
        encoding="utf-8"
    ) as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            columns = line.split()

            if len(columns) != 4:
                raise ValueError(
                    f"Invalid qrel row at line {line_number}"
                )

            query_id, _, paper_id, grade_text = columns
            grade = int(grade_text)
            qrel_rows += 1

            if query_id not in query_by_id:
                raise ValueError(
                    f"Judgment refers to unknown query: {query_id}"
                )

            pair = (query_id, paper_id)
            grades_by_pair.setdefault(pair, []).append(grade)

    duplicate_report = []
    pairs = []

    for (query_id, paper_id), grades in grades_by_pair.items():
        # Explicit preparation policy: keep the maximum grade.
        retained_grade = max(grades)

        if len(grades) > 1:
            duplicate_report.append({
                "query_id": query_id,
                "paper_id": paper_id,
                "original_grades": grades,
                "conflicting_grades": len(set(grades)) > 1,
                "retained_grade": retained_grade,
                "resolution": "maximum grade",
            })

        if retained_grade > 0:
            pairs.append(
                (query_id, paper_id, retained_grade)
            )

    covered_queries = {
        query_id for query_id, _, _ in pairs
    }
    missing_queries = set(query_by_id) - covered_queries

    if missing_queries:
        raise ValueError(
            f"{len(missing_queries)} training queries "
            "have no positive judgments."
        )

    # Read the searchable collection.
    paper_files = sorted(
        (RAW / "JSON Files").rglob("*.json")
    )
    paper_files = [
        path
        for path in paper_files
        if "__MACOSX" not in path.parts
        and not path.name.startswith("._")
    ]

    if not paper_files:
        raise ValueError("No paper JSON files found.")

    paper_ids = set()
    indexing_examples = []

    for number, path in enumerate(paper_files, start=1):
        paper = read_json(path)

        paper_id = str(paper["paper_id"])
        title = paper["title"]
        abstract = paper["abstract"]

        if paper_id in paper_ids:
            raise ValueError(
                f"Duplicate paper ID: {paper_id}"
            )

        if not isinstance(title, str):
            raise ValueError(f"Invalid title: {paper_id}")

        if not isinstance(abstract, str):
            raise ValueError(f"Invalid abstract: {paper_id}")

        if not title.strip() and not abstract.strip():
            raise ValueError(
                f"Empty title and abstract: {paper_id}"
            )

        paper_ids.add(paper_id)

        indexing_examples.append({
            "task": "index",
            "paper_id": paper_id,
            "input": (
                f"index: title: {title.strip()}\n"
                f"abstract: {abstract.strip()}"
            ),
            "target": paper_id,
        })

        if number % 5000 == 0:
            print(
                f"Prepared {number:,} papers...",
                flush=True,
            )

    training_paper_ids = {
        paper_id for _, paper_id, _ in pairs
    }
    missing_papers = training_paper_ids - paper_ids

    if missing_papers:
        raise ValueError(
            f"{len(missing_papers)} relevant training papers "
            "are missing from the collection."
        )

    retrieval_examples = []

    for query_id, paper_id, grade in pairs:
        retrieval_examples.append({
            "task": "retrieve",
            "query_id": query_id,
            "paper_id": paper_id,
            "relevance_grade": grade,
            "input": f"retrieve: {query_by_id[query_id]}",
            "target": paper_id,
        })

    # Save only after all validation checks pass.
    OUTPUT.mkdir(parents=True, exist_ok=True)

    write_jsonl(
        OUTPUT / "indexing_train.jsonl",
        indexing_examples,
    )
    write_jsonl(
        OUTPUT / "retrieval_train.jsonl",
        retrieval_examples,
    )

    (OUTPUT / "paper_ids.json").write_text(
        json.dumps(sorted(paper_ids), indent=2),
        encoding="utf-8",
    )

    (OUTPUT / "duplicate_judgments.json").write_text(
        json.dumps(duplicate_report, indent=2),
        encoding="utf-8",
    )

    summary = {
        "collection_papers": len(paper_ids),
        "training_queries": len(query_by_id),
        "original_qrel_rows": qrel_rows,
        "unique_query_paper_judgments": len(grades_by_pair),
        "duplicate_rows_removed": (
            qrel_rows - len(grades_by_pair)
        ),
        "conflicting_query_paper_pairs": sum(
            entry["conflicting_grades"]
            for entry in duplicate_report
        ),
        "duplicate_resolution": "maximum grade",
        "indexing_examples": len(indexing_examples),
        "retrieval_examples": len(retrieval_examples),
        "distinct_papers_in_training_judgments": len(
            training_paper_ids
        ),
        "papers_without_positive_training_queries": len(
            paper_ids - training_paper_ids
        ),
        "training_paper_coverage_percent": round(
            100 * len(training_paper_ids) / len(paper_ids),
            2,
        ),
        "indexing_fields": ["title", "abstract"],
        "retrieval_positive_threshold": 1,
        "study_queries_used": False,
        "test_queries_used": False,
    }

    (OUTPUT / "training_data_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nTraining data prepared successfully:")
    print(json.dumps(summary, indent=2))

    if duplicate_report:
        print("\nDuplicate judgments resolved:")
        print(json.dumps(duplicate_report, indent=2))

    print("\nExample retrieval training pair:")
    print(
        json.dumps(
            retrieval_examples[0],
            indent=2,
            ensure_ascii=False,
        )
    )

    print(f"\nFiles saved to: {OUTPUT}")


if __name__ == "__main__":
    main()