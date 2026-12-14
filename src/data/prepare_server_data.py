import hashlib
import json
import os
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)
    return digest.hexdigest()


def main():
    required = ["IR_DATA_DIR", "IR_PROCESSED_DIR"]
    missing = [name for name in required if not os.environ.get(name)]

    if missing:
        raise SystemExit(
            "Missing environment settings: "
            + ", ".join(missing)
            + ". Use ./run.sh with the corresponding command."
        )

    raw = Path(os.environ["IR_DATA_DIR"])
    output = Path(os.environ["IR_PROCESSED_DIR"])

    project = Path(__file__).resolve().parents[2]
    report_dir = project / "results" / "data_preparation"

    # Read training queries only.
    query_by_id = {}

    for row in read_json(raw / "Train.json"):
        query_id = str(row["query_id"])
        text = row["query"]

        if query_id in query_by_id:
            raise ValueError(f"Duplicate query ID: {query_id}")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Invalid query: {query_id}")

        query_by_id[query_id] = text.strip()

    if not query_by_id:
        raise ValueError("No training queries found.")

    # Group repeated judgments and record any conflicts.
    grades_by_pair = {}
    qrel_rows = 0

    with (raw / "Train_paper_qrel.tsv").open(
        encoding="utf-8"
    ) as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue

            columns = line.split()

            if len(columns) != 4:
                raise ValueError(
                    f"Invalid qrel row: line {line_number}"
                )

            query_id, _, paper_id, grade_text = columns
            grade = int(grade_text)

            if query_id not in query_by_id:
                raise ValueError(
                    f"Unknown query in judgments: {query_id}"
                )

            grades_by_pair.setdefault(
                (query_id, paper_id), []
            ).append(grade)
            qrel_rows += 1

    pairs = []
    duplicates = []

    for (query_id, paper_id), grades in grades_by_pair.items():
        grade = max(grades)

        if len(grades) > 1:
            duplicates.append({
                "query_id": query_id,
                "paper_id": paper_id,
                "original_grades": grades,
                "retained_grade": grade,
                "conflicting_grades": len(set(grades)) > 1,
                "resolution": "maximum grade",
            })

        if grade > 0:
            pairs.append((query_id, paper_id, grade))

    covered_queries = {query_id for query_id, _, _ in pairs}

    if covered_queries != set(query_by_id):
        raise ValueError(
            "Some training queries have no positive judgments."
        )

    files = sorted((raw / "JSON Files").rglob("*.json"))
    files = [
        path
        for path in files
        if "__MACOSX" not in path.parts
        and not path.name.startswith("._")
    ]

    if not files:
        raise ValueError("No paper JSON files found.")

    indexing_examples = []
    paper_ids = set()

    for number, path in enumerate(files, 1):
        paper = read_json(path)

        paper_id = str(paper["paper_id"])
        title = paper["title"]
        abstract = paper["abstract"]

        if paper_id in paper_ids:
            raise ValueError(f"Duplicate paper ID: {paper_id}")

        if not isinstance(title, str) or not isinstance(abstract, str):
            raise ValueError(f"Invalid paper text: {paper_id}")

        if not title.strip() and not abstract.strip():
            raise ValueError(f"Empty paper text: {paper_id}")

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

    training_papers = {paper_id for _, paper_id, _ in pairs}
    missing_papers = training_papers - paper_ids

    if missing_papers:
        raise ValueError(
            f"{len(missing_papers)} training targets "
            "are missing from the collection."
        )

    retrieval_examples = [
        {
            "task": "retrieve",
            "query_id": query_id,
            "paper_id": paper_id,
            "relevance_grade": grade,
            "input": f"retrieve: {query_by_id[query_id]}",
            "target": paper_id,
        }
        for query_id, paper_id, grade in pairs
    ]

    # Original shared files are never modified.
    output.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    write_jsonl(
        output / "indexing_train.jsonl",
        indexing_examples,
    )
    write_jsonl(
        output / "retrieval_train.jsonl",
        retrieval_examples,
    )
    write_json(
        output / "paper_ids.json",
        sorted(paper_ids),
    )
    write_json(
        report_dir / "duplicate_judgments.json",
        duplicates,
    )

    summary = {
        "collection_papers": len(paper_ids),
        "training_queries": len(query_by_id),
        "original_qrel_rows": qrel_rows,
        "unique_query_paper_judgments": len(grades_by_pair),
        "duplicate_rows_removed": qrel_rows - len(grades_by_pair),
        "conflicting_query_paper_pairs": sum(
            row["conflicting_grades"] for row in duplicates
        ),
        "duplicate_resolution": "maximum grade",
        "indexing_examples": len(indexing_examples),
        "retrieval_examples": len(retrieval_examples),
        "distinct_papers_in_training_judgments": len(training_papers),
        "papers_without_positive_training_queries": len(
            paper_ids - training_papers
        ),
        "training_paper_coverage_percent": round(
            100 * len(training_papers) / len(paper_ids), 2
        ),
        "indexing_fields": ["title", "abstract"],
        "study_queries_used": False,
        "test_queries_used": False,
        "source_directory": str(raw),
        "output_directory": str(output),
        "prepared_file_sha256": {
            name: sha256(output / name)
            for name in (
                "indexing_train.jsonl",
                "retrieval_train.jsonl",
                "paper_ids.json",
            )
        },
    }

    write_json(
        output / "training_data_summary.json",
        summary,
    )
    write_json(
        report_dir / "training_data_summary.json",
        summary,
    )

    print("\nPreparation completed:")
    print(json.dumps(summary, indent=2))
    print(f"\nSmall reports: {report_dir}")
    print(f"Training files: {output}")


