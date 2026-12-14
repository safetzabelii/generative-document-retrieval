import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("runner", ROOT / "src/runner.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class ScoreTests(unittest.TestCase):
    def test_missing_results_included_and_maximum_duplicate_grade(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "topics.json").write_text(json.dumps([{"query_id": 1}, {"query_id": 2}]))
            (p / "qrels.tsv").write_text("1 0 a 2\n1 0 a 1\n2 0 b 1\n")
            (p / "run.tsv").write_text("1 Q0 a 1 5 demo\n")
            result = runner.score_run(p / "run.tsv", p / "topics.json", p / "qrels.tsv")
            self.assertEqual(result["metrics"], {"nDCG@10": .5, "MRR@10": .5, "Recall@100": .5})
            self.assertEqual(result["queries_without_results"], 1)

    def test_duplicate_document_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "topics.json").write_text('[{"query_id": 1}]')
            (p / "qrels.tsv").write_text("1 0 a 1\n")
            (p / "run.tsv").write_text("1 Q0 a 1 5 demo\n1 Q0 a 2 4 demo\n")
            with self.assertRaises(ValueError):
                runner.score_run(p / "run.tsv", p / "topics.json", p / "qrels.tsv")


class CommandTests(unittest.TestCase):
    def run_cli(self, *args, success=True):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts/run.py"), *map(str, args)],
            text=True, capture_output=True,
        )
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        return result

    def test_all_commands_load_without_cuda(self):
        for command in runner.COMMANDS:
            with self.subTest(command=command):
                self.run_cli(command, "--help")

    def test_saved_paper_runs(self):
        output = self.run_cli("review").stdout
        self.assertEqual(output.count("semantic_reranked"), 2)
        self.assertEqual(output.count("bm25_full_text"), 2)
        self.assertIn("semantic_distillation_teacher", output)

    def test_test_generation_rejects_judgments(self):
        result = self.run_cli("generate-test", "--checkpoint", ".", "--qrels", "file", success=False)
        self.assertIn("--qrels", result.stderr)

    def test_semantic_mapping_matches_record(self):
        import hashlib
        folder = ROOT / "config/semantic_ids"
        record = json.loads((folder / "semantic_config.json").read_text())
        raw = (folder / "semantic_to_paper.json").read_bytes()
        mapping = json.loads(raw)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), record["mapping_sha256"])
        self.assertEqual(len(mapping), record["documents"])
        self.assertEqual(len(set(mapping.values())), len(mapping))

    def test_bm25_index_fields(self):
        import sqlite3
        from contextlib import redirect_stdout
        import io
        from src.baselines import bm25
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            papers = raw / "JSON Files"
            papers.mkdir()
            paper = dict(paper_id="p1", title="Example", abstract="Travel",
                         paragraphs={"1": "Travel", "2": "Maine", "3": " Maine "})
            (papers / "p1.json").write_text(json.dumps(paper))
            for full in (False, True):
                database = raw / f"{full}.sqlite"
                with redirect_stdout(io.StringIO()):
                    bm25.build_index(raw, database, full)
                with sqlite3.connect(database) as con:
                    self.assertEqual(bool(bm25.search(con, "Maine")), full)
                    self.assertEqual(bm25.search(con, "Travel")[0][0], "p1")
                    if full:
                        self.assertEqual(con.execute("SELECT body FROM papers").fetchone()[0], "Maine")


if __name__ == "__main__":
    unittest.main()
