"""Exercise the adaptive command-line entry points without optional model packages."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
CLI = "adaptive_study.py"


def run_cli(script, *args):
    return subprocess.run(
        [sys.executable, "-S", str(ROOT / "scripts" / script), *map(str, args)],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONUTF8": "1"},
        capture_output=True, text=True, encoding="utf-8", timeout=30,
    )


def load(path):
    return json.loads(path.read_bytes())


class AdaptiveCLITest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp = Path(directory.name)

    def require_success(self, process):
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)

    def run_demo(self):
        out = self.tmp / "demo"
        self.require_success(run_cli(CLI, "demo", "--out", out))
        return out

    def test_demo_produces_replay_reports_that_aggregate_again(self):
        demo = self.run_demo()
        bundle = load(demo / "pairs.json")
        self.assertEqual(set(bundle["roles"].values()), {"train", "development", "calibration", "test"})
        self.assertIs(bundle["synthetic"], True)
        self.assertEqual(load(demo / "router.json")["train_query_ids"], ["q1", "q2"])
        self.assertEqual(set(load(demo / "reports/routed/report.json")["per_query"]), {"q3", "q4"})
        reports = [demo / f"reports/{name}/report.json" for name in ("direct-S", "routed")]
        aggregate = self.tmp / "aggregate"
        self.require_success(run_cli(CLI, "aggregate", "--reports", *reports,
                                     "--reference", "direct-S", "--out", aggregate))
        result = load(aggregate / "aggregate.json")
        self.assertEqual({row["run_id"] for row in result["rows"]}, {"direct-S", "routed"})
        self.assertEqual(result["rows"][0]["mean_cost_ms"], 2)
        self.assertIs(result["protocol"]["synthetic"], True)
        self.assertTrue((aggregate / "aggregate.csv").is_file())
        self.assertTrue((demo / "aggregate/aggregate.md").is_file())

    def test_demo_imports_image_cache_and_routes_a_query_to_it(self):
        demo = self.run_demo()
        cache = load(demo / "I.json")
        self.assertIs(cache["manifest"]["synthetic"], True)
        self.assertEqual(cache["manifest"]["timing_kind"], "assumed")
        self.assertEqual(cache["manifest"]["backend"], "external")
        spec_bytes = (demo / "image-scoring-spec.json").read_bytes()
        self.assertEqual(cache["manifest"]["scoring_spec_sha256"], sha256(spec_bytes).hexdigest())
        image = (demo / "images/p3-answer.ppm").read_bytes()
        self.assertEqual(cache["manifest"]["images_sha256"]["p3-answer"], sha256(image).hexdigest())

        decision = load(demo / "route.json")["queries"]["q3"]
        self.assertEqual(decision["action"], "I")
        self.assertEqual(decision["ranking"][0], {"page_id": "p3-answer", "score": 0.95})
        direct = load(demo / "reports/direct-I/report.json")
        cascade = load(demo / "reports/cascade-I/report.json")
        self.assertEqual(direct["per_query"]["q3"]["action_ms"], {"I": 25})
        self.assertEqual(cascade["per_query"]["q3"]["action_ms"], {"S": 2, "I": 25})

    def test_text_only_demo_omits_image_policies(self):
        demo = self.tmp / "text-demo"
        self.require_success(run_cli(CLI, "demo", "--text-only", "--out", demo))
        self.assertFalse((demo / "I.json").exists())
        self.assertEqual(set(load(demo / "router.json")["models"]), {"T"})

    def test_owner_help_exposes_config_and_output(self):
        for owner in ("phat", "thanh", "khuong"):
            with self.subTest(owner=owner):
                result = run_cli(f"run_adaptive_{owner}.py", "--help")
                self.require_success(result)
                self.assertIn("--config", result.stdout)
                self.assertIn("--out", result.stdout)

    def test_owner_consumes_config_and_refuses_reusing_output(self):
        config = {"owner": "phat", "role": "calibration", "k": 2, "gain": "exponential", "seed": 147,
                  "ridge": 3.0, "eta": 0.01, "include_image": True, "output_root": "unused-by-explicit-out"}
        path = self.tmp / "config.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        out = self.tmp / "owner"
        self.require_success(run_cli("run_adaptive_phat.py", "--config", path, "--out", out))
        self.assertEqual(load(out / "config.json"), config)
        report = load(out / "reports/routed/report.json")
        self.assertEqual((report["protocol"]["role"], report["protocol"]["k"], report["protocol"]["gain"]),
                         ("calibration", 2, "exponential"))
        router = load(out / "router.json")
        self.assertEqual((router["ridge"], router["eta"]), (3, 0.01))
        self.assertEqual(load(out / "aggregate/aggregate.json")["bootstrap"]["seed"], 147)
        self.assertNotEqual(run_cli("run_adaptive_phat.py", "--config", path, "--out", out).returncode, 0)

    def test_owner_rejects_unknown_config_setting(self):
        config = load(ROOT / "configs/adaptive/phat.json")
        config["sead"] = 147
        path = self.tmp / "config.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        out = self.tmp / "output"
        result = run_cli("run_adaptive_phat.py", "--config", path, "--out", out)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("sead", result.stderr)
        self.assertFalse(out.exists())

    def test_export_train_binds_teacher_snapshot_and_refuses_changed_pairs(self):
        demo = self.run_demo()
        pairs, teacher, labels = demo / "pairs.json", demo / "T.json", demo / "qrels.json"
        out = self.tmp / "groups.json"
        args = ("export-train", "--pairs", pairs, "--qrels", labels, "--teacher", teacher,
                "--strategy", "top", "--size", 2, "--out", out)
        self.require_success(run_cli(CLI, *args))
        groups = load(out)
        self.assertEqual(groups["teacher_cache_sha256"], sha256(teacher.read_bytes()).hexdigest())
        self.assertEqual([row["query_id"] for row in groups["groups"]], ["q1", "q2"])
        self.assertTrue(all(len(group["pages"]) == 2 for group in groups["groups"]))

        original_output = out.read_bytes()
        pairs.write_bytes(pairs.read_bytes() + b"\n")
        result = run_cli(CLI, *args)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("pairs_sha256", result.stderr)
        self.assertEqual(out.read_bytes(), original_output)

    def test_aggregate_rejects_malformed_report_without_writing_outputs(self):
        bad_report = self.tmp / "bad.json"
        bad_report.write_text('{"schema_version": 1}', encoding="utf-8")
        out = self.tmp / "aggregate"
        result = run_cli(CLI, "aggregate", "--reports", bad_report, "--reference", "base", "--out", out)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid evaluation report schema", result.stderr)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
