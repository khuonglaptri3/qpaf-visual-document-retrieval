"""Offline checks for HEAVEN online timing, reranker screening, live routing, splits, and Top-KD."""
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except (ImportError, OSError):
    torch = None


class TestDefenseExperiments(unittest.TestCase):
    def test_original_vidoseek_split_deterministic_70_15_15(self):
        from experiments.split_vidoseek_original import create_deterministic_splits

        qids = [f"q_{i:04d}" for i in range(1142)]
        first = create_deterministic_splits(qids, seed=2026)
        second = create_deterministic_splits(list(reversed(qids)), seed=2026)
        self.assertEqual(first, second)
        self.assertEqual((len(first["train"]), len(first["val"]), len(first["test"])), (799, 171, 172))
        combined = first["train"] + first["val"] + first["test"]
        self.assertEqual(len(set(combined)), 1142)

    def test_online_benchmark_warms_up_and_assesses_live_rankings(self):
        from experiments.modal.heaven_online import benchmark_online

        calls = []

        def retrieve(query):
            calls.append(query)
            yield "false" if query == "first question" else "right"
            yield "right" if query == "first question" else "false"

        def sync():
            calls.append("sync")

        result = benchmark_online(
            {"q1": "first question", "q2": "second question"},
            {"q1": {"right": 1}, "q2": {"right": 1}},
            retrieve,
            warmup=1,
            synchronize=sync,
        )

        self.assertEqual(
            calls,
            ["first question", "sync", "first question", "sync", "sync", "second question", "sync"],
        )
        self.assertEqual(result["rankings"], {"q1": ["false", "right"], "q2": ["right", "false"]})
        self.assertAlmostEqual(result["metrics"]["mrr_at_10"], 0.75)
        self.assertEqual(set(result["latencies_ms"]), {"q1", "q2"})
        self.assertGreaterEqual(result["timings"]["cost_usd_per_1k"], 0.0)

    def test_heaven_cli_passes_inputs_to_pinned_worker(self):
        from experiments.modal import heaven_online

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            evidence = tmp_path / heaven_online.ARCHIVE_WORKER.parent
            evidence.mkdir(parents=True)
            worker = evidence / heaven_online.ARCHIVE_WORKER.name
            worker.touch()
            policy = evidence / "benchmark-policy.json"
            policy.touch()
            ledger = tmp_path / "ledger.json"
            ledger.touch()
            cache = tmp_path / "inputs"
            cache.mkdir()
            (cache / "cohort.json").touch()
            (cache / "heaven-queries.json").touch()
            output = tmp_path / "timings.json"

            modal = tmp_path / "modal"
            modal.mkdir()
            (modal / "__init__.py").touch()
            (modal / "__main__.py").write_text(
                "import json, pathlib, sys\n"
                "args = sys.argv[1:]\n"
                "pathlib.Path(args[args.index('--out-path') + 1]).write_text(json.dumps(args))\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
            subprocess.run(["git", "-C", str(tmp_path), "add", str(worker), str(policy)], check=True)
            subprocess.run(
                ["git", "-C", str(tmp_path), "-c", "user.name=Test", "-c", "user.email=test@example.org",
                 "commit", "--quiet", "-m", "Test archive"],
                check=True,
            )
            head = subprocess.check_output(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], text=True).strip()
            with patch.object(heaven_online, "ARCHIVE_COMMIT", head), patch.dict(
                os.environ, {"PYTHONPATH": str(tmp_path)}
            ):
                heaven_online.main([
                    "--archive-root", str(tmp_path), "--cache-dir", str(cache),
                    "--ledger-path", str(ledger), "--out-path", str(output),
                ])

            self.assertEqual(
                json.loads(output.read_text(encoding="utf-8")),
                [
                    "run", str(worker), "--mode", "run-c1b", "--policy-path", str(policy),
                    "--ledger-path", str(ledger), "--cache-dir", str(cache), "--out-path", str(output),
                ],
            )

    def test_screening_converts_model_outputs_in_pair_order(self):
        from experiments.screen_rerankers import score_screening_pairs

        pairs = [("query", "first OCR"), ("query", "second OCR")]
        cases = [
            ("kev-0.8b", [[0.1, 0.9], [0.87654, 0.12346]], [0.9, 0.12346]),
            ("nano-jev", [[0, math.log(2), math.log(5)], [0, 0, 0]], [0.75, 0.5]),
            ("rsi-jev-2b", [[1200, 1200 + math.log(3)], [0, -math.log(3)]], [0.75, 0.25]),
            ("kalm-reranker-nano", [-2, 4], [-2, 4]),
            ("kalm-reranker-small", [4, -2], [4, -2]),
        ]
        for backend, outputs, expected in cases:
            with self.subTest(backend=backend):
                def readout(shortlist, vals=outputs):
                    self.assertEqual(shortlist, pairs)
                    return vals

                np.testing.assert_allclose(score_screening_pairs(backend, pairs, readout), expected)

    def test_router_times_retrieval_and_only_calls_qwen_below_threshold(self):
        from experiments.modal.live_router import run_routed_query

        events = []

        def retrieve(query):
            events.append(query)
            scores = [0.5, 0.5, 0.125] if query == "ambiguous" else [0.5, 0.625, 0.125]
            return ["b", "a", "c"], ["B", "A", "C"], scores

        def qwen(pairs):
            events.append(pairs)
            return [0.0, 2.0]

        def sync():
            events.append("sync")

        options = {"threshold": 0.125, "top_k": 2, "synchronize": sync}
        routed = run_routed_query("ambiguous", retrieve, qwen, **options)
        skipped = run_routed_query("clear", retrieve, qwen, **options)

        self.assertEqual(
            events,
            ["sync", "ambiguous", [("ambiguous", "A"), ("ambiguous", "B")], "sync", "sync", "clear", "sync"],
        )
        self.assertTrue(routed["called_qwen"])
        self.assertEqual(routed["ranked_page_ids"], ["b", "a", "c"])
        np.testing.assert_allclose(routed["final_scores"], [2.8, 2.0, 0.125])
        self.assertFalse(skipped["called_qwen"])
        self.assertEqual(skipped["ranked_page_ids"], ["a", "b", "c"])

    @unittest.skipIf(torch is None, "optional PyTorch dependency is required")
    def test_top_kd_matches_kl_direction_and_freezes_teacher(self):
        from qpaf.distillation import torch_top_kd_loss

        student = torch.tensor([0.0, 0.0], requires_grad=True)
        teacher = torch.tensor([2 * math.log(3), 0.0], requires_grad=True)
        loss = torch_top_kd_loss(student, teacher, temperature=2.0)
        loss.backward()

        self.assertAlmostEqual(loss.item(), 4 * (0.75 * math.log(1.5) + 0.25 * math.log(0.5)), places=6)
        np.testing.assert_allclose(student.grad.tolist(), [-0.5, 0.5], atol=1e-6)
        self.assertIsNone(teacher.grad)

    @unittest.skipIf(torch is None, "optional PyTorch dependency is required")
    def test_top_kd_step_updates_student_toward_teacher_ranking(self):
        from qpaf.distillation import train_bge_top_kd_step

        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor([0.0]))

            def forward(self, input_ids):
                return SimpleNamespace(logits=input_ids * self.weight)

        def tokenizer(queries, pages, **options):
            self.assertEqual(queries, ["question", "question"])
            feats = {"first OCR": [1.0], "second OCR": [-1.0]}
            return {"input_ids": torch.tensor([feats[page] for page in pages])}

        model = Encoder()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        shortlist = [("first OCR", -2.0), ("second OCR", 2.0)]
        first_loss = train_bge_top_kd_step(model, tokenizer, optimizer, "question", shortlist)
        second_loss = train_bge_top_kd_step(model, tokenizer, optimizer, "question", shortlist)

        self.assertLess(model.weight.item(), 0.0)
        self.assertGreater(second_loss, 0.0)
        self.assertLess(second_loss, first_loss)


if __name__ == "__main__":
    unittest.main()
