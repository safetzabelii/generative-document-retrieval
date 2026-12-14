import json
import re
import sqlite3

# - Title, abstract, and paragraph text have equal weight.
# - Unicode tokenization.
# - No stemming or stopword removal.
# - SQLite BM25 defaults: k1 = 1.2, b = 0.75.
# - Exact repeated text is removed after whitespace normalization.


def build_index(raw, database, full):
    """Build a title/abstract or full-text index from the paper JSON files."""
    files = sorted((raw / "JSON Files").rglob("*.json"))
    files = [
        path
        for path in files
        if "__MACOSX" not in path.parts
        and not path.name.startswith("._")
    ]

    if not files:
        raise ValueError(
            "No paper JSON files found in the collection directory"
        )

    with sqlite3.connect(database) as connection:
        # Keep the rebuild inside a transaction so a failure
        # does not leave a partially rebuilt index.
        connection.execute("BEGIN")
        connection.execute("DROP TABLE IF EXISTS papers")

        body_column = "body," if full else ""
        connection.execute(f"""
            CREATE VIRTUAL TABLE papers USING fts5(
                paper_id UNINDEXED,
                title,
                abstract,
                {body_column}
                tokenize='unicode61'
            )
        """)

        seen_ids = set()

        for number, path in enumerate(files, start=1):
            paper = json.loads(path.read_text(encoding="utf-8"))

            paper_id = str(paper["paper_id"])
            title = paper["title"]
            abstract = paper["abstract"]


            if paper_id in seen_ids:
                raise ValueError(f"Duplicate paper ID: {paper_id}")

            seen_ids.add(paper_id)

            if not isinstance(title, str):
                raise ValueError(f"Invalid title: {path}")

            if not isinstance(abstract, str):
                raise ValueError(f"Invalid abstract: {path}")

            if full:
                body = paragraph_text(title, abstract, paper["paragraphs"], path)
                connection.execute("INSERT INTO papers VALUES (?, ?, ?, ?)", (paper_id, title, abstract, body))
            else:
                connection.execute("INSERT INTO papers VALUES (?, ?, ?)", (paper_id, title, abstract))

            if number % 5000 == 0:
                print(
                    f"Indexed {number:,} papers...",
                    flush=True,
                )

    print(f"Finished: indexed {len(seen_ids):,} papers.")
    print(f"Index saved to: {database}")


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



def paragraph_text(title, abstract, paragraphs, path):
    if not isinstance(paragraphs, dict):
        raise ValueError(f"Expected paragraph dictionary: {path}")
    seen = {" ".join(text.split()) for text in (title, abstract)}
    body = []
    for text in paragraphs.values():
        if not isinstance(text, str):
            raise ValueError(f"Invalid paragraph: {path}")
        normalized = " ".join(text.split())
        if normalized and normalized not in seen:
            seen.add(normalized)
            body.append(text)
    return "\n".join(body)
