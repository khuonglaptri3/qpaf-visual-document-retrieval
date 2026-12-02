import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "external_test172.py"
BUNDLE = ROOT / "results" / "m2.8" / "RUN-QPAF-M2_8-EXPANSION-001-20261021T042029Z-A01" / "bundle"
OCR = ROOT / "results" / "m2.6" / "RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01" / "output"
F9 = ROOT / "results" / "lab" / "vidoseek" / "heldout"


class ExternalTest172Tests(unittest.TestCase):
    def command(self, *args, succeeds=True):
        result = subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)
        if succeeds:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout)
        return result

    def prepare(self, target):
        cohort = target / "cohort.json"
        self.command("prepare", "--bundle", BUNDLE, "--page-manifest", OCR / "page_hashes.csv", "--out", cohort)
        return cohort, json.loads(cohort.read_bytes())

    def seal(self, cohort, rankings, seal, succeeds=True):
        return self.command(
            "seal", "--cohort", cohort, "--rankings", rankings, "--method", "test",
            "--ranking-scope", "provided_candidate_pool", "--out", seal, succeeds=succeeds,
        )

    def score(self, cohort, rankings, seal, succeeds=True):
        return self.command(
            "score", "--cohort", cohort, "--rankings", rankings, "--seal", seal,
            "--qrels", BUNDLE / "qrels_test_sealed.json", succeeds=succeeds,
        )

    def test_prepare_exports_exact_label_free_cohort(self):
        with TemporaryDirectory() as name:
            _, cohort = self.prepare(Path(name))
            self.assertEqual(
                list(cohort["queries"]), (BUNDLE / "splits" / "test_ids.txt").read_text().splitlines()
            )
            self.assertEqual(len(cohort["pages"]), 5385)
            self.assertNotIn("qrels", cohort)

    def test_sealed_f9_replay_reproduces_published_metrics(self):
        with TemporaryDirectory() as name:
            target = Path(name)
            cohort, _ = self.prepare(target)
            rankings, seal = target / "rankings.jsonl", target / "seal.json"
            self.command(
                "replay-f9", "--cohort", cohort, "--archive", F9 / "test_predictions.csv.gz",
                "--archive-seal", F9 / "prediction_seal.json", "--column", "f9_qpaf_qwen4b", "--out", rankings,
            )
            self.seal(cohort, rankings, seal)
            result = json.loads(self.score(cohort, rankings, seal).stdout)
            self.assertAlmostEqual(result["mean"]["recall@1"], 141 / 172)
            self.assertAlmostEqual(result["mean"]["recall@3"], 159 / 172)
            self.assertAlmostEqual(result["mean"]["ndcg@10"], 0.8979961978347776)
            self.assertIsNone(result["timing"])
            with rankings.open("a", encoding="utf-8") as file:
                file.write("\n")
            self.assertIn("changed after sealing", self.score(cohort, rankings, seal, False).stderr)

    def test_empty_rankings_remain_in_denominator_and_duplicate_is_rejected(self):
        with TemporaryDirectory() as name:
            target = Path(name)
            cohort, manifest = self.prepare(target)
            rows = [{"query_id": query, "page_ids": []} for query in manifest["queries"]]
            rankings, seal = target / "rankings.jsonl", target / "seal.json"
            rankings.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            self.seal(cohort, rankings, seal)
            result = json.loads(self.score(cohort, rankings, seal).stdout)
            self.assertEqual(result["query_count"], 172)
            self.assertEqual(result["mean"], {"recall@1": 0.0, "recall@3": 0.0, "ndcg@10": 0.0})
            rows[0]["page_ids"] = [manifest["pages"][0]["page_id"]] * 2
            rankings.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            self.assertIn("duplicate page", self.seal(cohort, rankings, target / "bad.json", False).stderr)

    def test_prepare_rejects_edited_cohort_before_export(self):
        with TemporaryDirectory() as name:
            target = Path(name)
            cohort, manifest = self.prepare(target)
            first = next(iter(manifest["queries"]))
            manifest["queries"][first] += " edited"
            cohort.write_text(json.dumps(manifest), encoding="utf-8")
            result = self.command(
                "export-upstream", "--cohort", cohort, "--format", "heaven",
                "--out", target / "bad.json", succeeds=False,
            )
            self.assertIn("cohort.json: SHA-256 differs", result.stderr)

    def test_premir_export_and_native_rankings_with_timing(self):
        with TemporaryDirectory() as name:
            target = Path(name)
            cohort, manifest = self.prepare(target)
            native = target / "premir-queries.json"
            self.command("export-upstream", "--cohort", cohort, "--format", "premir", "--out", native)
            examples = json.loads(native.read_bytes())["examples"]
            self.assertEqual([row["uid"] for row in examples], list(manifest["queries"]))
            self.assertFalse(any(row["meta_info"]["reference_page"] for row in examples))

            native_csv = target / "premir.csv"
            page = manifest["pages"][0]
            token = f'{page["document_id"]}_{page["page_number"]}.txt'
            with native_csv.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(("question", "qclustered_sources"))
                writer.writerows((question, repr(["C:\\cache\\" + token])) for question in manifest["queries"].values())
            canonical = target / "canonical.jsonl"
            self.command("normalize", "--cohort", cohort, "--input", native_csv,
                         "--format", "premir-csv", "--out", canonical)
            rows = [json.loads(line) for line in canonical.read_text(encoding="utf-8").splitlines()]
            self.assertTrue(all(row["page_ids"] == [page["page_id"]] for row in rows))
            for row in rows:
                row["latency_ms"] = 100
            seeking = target / "timed.jsonl"
            seeking.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            seal = target / "timed-seal.json"
            self.command(
                "seal", "--cohort", cohort, "--rankings", seeking, "--method", "premir",
                "--ranking-scope", "full_corpus", "--device", "L4",
                "--timing-scope", "online_retrieval", "--gpu-seconds", 172,
                "--usd-per-gpu-second", 0.0002, "--out", seal,
            )
            timing = json.loads(self.score(cohort, seeking, seal).stdout)["timing"]
            self.assertEqual(timing["p95_ms"], 100)
            self.assertAlmostEqual(timing["estimated_gpu_usd_per_1000"], 0.2)
