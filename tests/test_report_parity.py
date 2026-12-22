"""Report parity tests verifying all Chapter 4 experiment scripts match Tables 4.1–4.7."""
import unittest

from experiments import (
    obj1_qpaf_vs_qarf,
    obj2_qpaf_vs_static,
    obj3_rerank_ablation,
    obj4_rerank_cost,
    obj5_selective_routing,
    online_heaven_bench,
)


class TestReportParity(unittest.TestCase):
    def test_table_4_1_obj1_qpaf_vs_qarf(self):
        s = obj1_qpaf_vs_qarf.load_report_summary()
        # Table 4.1: ViDoSeek Development (171 queries)
        self.assertAlmostEqual(s["dev171"]["qpaf"], 0.8663, places=4)
        self.assertAlmostEqual(s["dev171"]["qarf"], 0.7521, places=4)
        self.assertAlmostEqual(s["dev171"]["static"], 0.8714, places=4)
        self.assertAlmostEqual(s["dev171"]["colqwen25"], 0.8693, places=4)
        # Table 4.1: ViDoSeek TEST-172 (3-seed means for QPAF & QARF)
        self.assertAlmostEqual(s["test172"]["qpaf"], 0.8188, places=4)
        self.assertAlmostEqual(s["test172"]["qarf"], 0.7426, places=4)
        self.assertAlmostEqual(s["test172"]["static"], 0.8255, places=4)
        self.assertAlmostEqual(s["test172"]["colqwen25"], 0.8250, places=4)
        self.assertAlmostEqual(s["test172"]["qpaf_minus_qarf"], 0.0762, places=4)

    def test_table_4_2_obj2_qpaf_vs_static(self):
        s = obj2_qpaf_vs_static.load_report_summary()
        # Table 4.2: Mean nDCG@10 differences over 3 runs on 584 ViDoRe queries
        v = s["vidore584"]
        self.assertAlmostEqual(v["separate_tuning"]["qpaf_v1 - qarf_v1"]["mean"], -0.0175, places=4)
        self.assertAlmostEqual(v["shared_settings"]["qpaf_v1 - qarf_v1"]["mean"], 0.0157, places=4)
        self.assertAlmostEqual(v["separate_tuning"]["qpaf_sa - qarf_sa"]["mean"], -0.0245, places=4)
        self.assertAlmostEqual(v["shared_settings"]["qpaf_sa - qarf_sa"]["mean"], -0.0181, places=4)
        self.assertAlmostEqual(v["separate_tuning"]["qpaf_sa - trained_static"]["mean"], -0.0120, places=4)
        self.assertAlmostEqual(v["shared_settings"]["qpaf_sa - trained_static"]["mean"], -0.0076, places=4)
        # §4.3.3: ViMDoc confirmation (8,904 queries)
        vm = s["vimdoc_confirmation"]
        self.assertAlmostEqual(vm["qpaf_sa"], 0.960760, places=5)
        self.assertAlmostEqual(vm["static"], 0.958940, places=5)
        self.assertAlmostEqual(vm["qarf_sa"], 0.960990, places=5)
        self.assertAlmostEqual(vm["qpaf_sa_minus_static"], 0.001820, places=5)

    def test_table_4_3_and_4_4_obj3_rerank(self):
        s = obj3_rerank_ablation.load_report_summary()
        # Table 4.3: ViDoRe V3 controlled comparisons (965 queries, lambda=0.8)
        t3 = s["vidore_v3"]
        self.assertAlmostEqual(t3["shortlist_recall20_static"] * 100.0, 68.11, places=2)
        self.assertAlmostEqual(t3["shortlist_recall20_qpaf_sa"] * 100.0, 69.37, places=2)
        self.assertAlmostEqual(t3["add_qwen4b_ndcg10_delta"], 0.0815, places=4)
        self.assertAlmostEqual(t3["add_qwen4b_hit1_delta"] * 100.0, 10.67, places=2)
        self.assertAlmostEqual(t3["replace_scores_ndcg10_delta"], -0.001470, places=5)
        self.assertAlmostEqual(t3["own_shortlist_static_minus_qpaf_ndcg10"], -0.004163, places=5)
        # Table 4.4: Historical F7/F9 on ViDoSeek & ViMDoc
        t4 = s["historical"]
        self.assertAlmostEqual(t4["vidoseek_dev970"]["static_qwen4b"], 0.9220, places=4)
        self.assertAlmostEqual(t4["vidoseek_dev970"]["qpaf_qwen4b"], 0.9190, places=4)
        self.assertAlmostEqual(t4["vidoseek_test172"]["static_qwen4b"], 0.8951, places=4)
        self.assertAlmostEqual(t4["vidoseek_test172"]["qpaf_qwen4b"], 0.8980, places=4)
        self.assertAlmostEqual(t4["vimdoc_confirm8904"]["static_qwen4b"], 0.9682, places=4)
        self.assertAlmostEqual(t4["vimdoc_confirm8904"]["qpaf_qwen4b"], 0.9708, places=4)

    def test_table_4_5_obj4_rerank_cost(self):
        s = obj4_rerank_cost.load_report_summary()
        rows = s["test172_l4"]
        self.assertAlmostEqual(rows["gate"]["ndcg_at_10"], 0.8255, places=4)
        self.assertAlmostEqual(rows["gate_bge"]["ndcg_at_10"], 0.8634, places=4)
        self.assertAlmostEqual(rows["gate_rsi"]["ndcg_at_10"], 0.8714, places=4)
        self.assertAlmostEqual(rows["gate_qwen"]["ndcg_at_10"], 0.8966, places=4)
        self.assertAlmostEqual(rows["gate_bge"]["mean_ms"], 154.0, delta=1.0)
        self.assertAlmostEqual(rows["gate_rsi"]["mean_ms"], 1335.0, delta=1.0)
        self.assertAlmostEqual(rows["gate_qwen"]["mean_ms"], 2135.0, delta=1.0)
        self.assertAlmostEqual(rows["gate_bge"]["cost_usd_per_1k"], 0.032, places=3)
        self.assertAlmostEqual(rows["gate_rsi"]["cost_usd_per_1k"], 0.275, places=3)
        self.assertAlmostEqual(rows["gate_qwen"]["cost_usd_per_1k"], 0.440, places=3)

    def test_table_4_6_obj5_routing(self):
        s = obj5_selective_routing.load_report_summary()
        live = s["en_fr_live"]
        self.assertAlmostEqual(live["static"]["threshold"], 0.139371, places=6)
        self.assertAlmostEqual(live["qpaf_sa"]["threshold"], 0.138786, places=6)
        self.assertEqual(live["static"]["calls"], 541)
        self.assertEqual(live["qpaf_sa"]["calls"], 531)
        self.assertAlmostEqual(live["static"]["delta_ndcg10"], -0.0087, places=4)
        self.assertAlmostEqual(live["qpaf_sa"]["delta_ndcg10"], -0.0073, places=4)
        self.assertAlmostEqual(live["static"]["mean_ms"], 2886.74, places=2)
        self.assertAlmostEqual(live["qpaf_sa"]["mean_ms"], 2866.93, places=2)
        # §4.6.2 TEST-172 BGE->Qwen cascade
        self.assertAlmostEqual(s["test172_cascade"]["ndcg_at_10"], 0.8715, places=4)
        self.assertAlmostEqual(s["test172_cascade"]["mean_ms"], 646.0, delta=1.0)
        # §4.6.3 Top-KD 20-query single-cluster replay
        self.assertAlmostEqual(s["topkd_dev"]["base_direct_ndcg"], 0.9215, places=4)
        self.assertAlmostEqual(s["topkd_dev"]["topkd_direct_ndcg"], 0.8931, places=4)

    def test_table_4_7_online_heaven(self):
        s = online_heaven_bench.load_report_summary()
        sys_map = s["systems"]
        self.assertAlmostEqual(sys_map["heaven_online"]["ndcg_at_10"], 0.8223, places=4)
        self.assertAlmostEqual(sys_map["heaven_online"]["mean_ms"], 185.79, places=2)
        self.assertAlmostEqual(sys_map["static_qwen4b"]["ndcg_at_10"], 0.8926, places=4)
        self.assertAlmostEqual(sys_map["static_qwen4b"]["mean_ms"], 2205.02, places=2)
        self.assertAlmostEqual(sys_map["qpaf_qwen4b"]["ndcg_at_10"], 0.8928, places=4)
        self.assertAlmostEqual(sys_map["qpaf_qwen4b"]["mean_ms"], 2319.86, places=2)

    def test_modal_workers_are_self_contained_on_main(self):
        import importlib
        import sys
        from pathlib import Path

        modal_dir = Path(__file__).resolve().parents[1] / "experiments" / "modal"
        expected = [
            "stage1_extract",
            "train_gates",
            "rerank_scores",
            "live_router",
            "heaven_online",
        ]
        # Import every Modal worker cleanly on main with no broken legacy paths/modules
        for name in expected:
            path = modal_dir / f"{name}.py"
            self.assertTrue(path.is_file(), f"Missing modal worker: {path}")
            src = path.read_text(encoding="utf-8")
            for forbidden in (
                "m22-modal.lock",
                "ablation_math",
                "router_math",
                "heaven_common",
                "qpaf.lab",
                "qpaf.m12",
                "qpaf.m24",
                "qpaf.r7",
                "scripts/external_test172.py",
            ):
                self.assertNotIn(forbidden, src, f"{name}.py still references deleted artifact {forbidden!r}")
            mod = importlib.import_module(f"experiments.modal.{name}")
            self.assertTrue(hasattr(mod, "MODAL_SPEC"), f"{name}.py must expose MODAL_SPEC")
            self.assertTrue(callable(getattr(mod, "build_modal_app", None)), f"{name}.py must expose build_modal_app()")


if __name__ == "__main__":
    unittest.main()
