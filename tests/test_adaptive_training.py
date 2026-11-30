from importlib.util import find_spec
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from qpaf.adaptive import scoring, training
from qpaf.adaptive.contracts import read_action
from qpaf.adaptive.data import demo_bundle, training_groups
from qpaf.jev.contracts import read_json, sha256_file, write_json


def group_artifact(root):
    bundle, qrels = demo_bundle()
    pairs = root / "pairs.json"
    write_json(pairs, bundle)
    cache = {
        "schema_version": 1,
        "action": "T",
        "pairs_sha256": sha256_file(pairs),
        "scores": [0.0, 1.0, 3.0, -1.0] * 6,
        "cost_ms": {query: 2.0 for query in bundle["queries"]},
        "manifest": {
            "model_id": "fixture-teacher",
            "revision": "fixture-v1",
            "synthetic": True,
            "timing_kind": "assumed",
        },
    }
    raw_teacher = root / "teacher.json"
    write_json(raw_teacher, cache)
    artifact = training_groups(bundle, qrels, cache, size=4)
    artifact["teacher_cache_sha256"] = sha256_file(raw_teacher)
    return pairs, artifact


class TrainingInputTests(unittest.TestCase):
    def test_rejects_mixed_role_groups_before_importing_model_runtime(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, artifact = group_artifact(root)
            path, output = root / "groups.json", root / "output"
            for change in ({"role": "development"}, {"roles": {"q1": "train", "q2": "test"}}):
                data = {**artifact, **change}
                write_json(path, data)
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, "role"):
                    training.train_encoder(path, root / "nonexistent-model", output)
            artifact["groups"][1]["role"] = "test"
            write_json(path, artifact)
            with self.assertRaisesRegex(ValueError, "role"):
                training.train_encoder(path, root / "nonexistent-model", output)
            self.assertFalse(output.exists())

    def test_rejects_adapter_checkpoint_before_training(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, artifact = group_artifact(root)
            path, output, checkpoint = root / "groups.json", root / "output", root / "checkpoint"
            write_json(path, artifact)
            checkpoint.mkdir()
            (checkpoint / "model.safetensors").write_bytes(b"weights blob")
            (checkpoint / "adapter_model.safetensors").write_bytes(b"adapter weights blob")
            with patch("qpaf.adaptive.training._torch_device", side_effect=AssertionError("runtime entered")):
                with self.assertRaisesRegex(ValueError, "adapter"):
                    training.train_encoder(path, checkpoint, output)
            self.assertFalse(output.exists())

    def test_no_informative_groups_fail_before_model_loading_or_checkpoint_creation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, artifact = group_artifact(root)
            path, output = root / "groups.json", root / "checkpoint"
            for objective in ("gold", "kd"):
                for group in artifact["groups"]:
                    if objective == "kd":
                        group["pages"] = group["pages"][:1]
                    for index, page in enumerate(group["pages"]):
                        page["relevance"] = 1 if index == 0 else None
                write_json(path, artifact)
                with self.subTest(objective=objective), self.assertRaisesRegex(ValueError, "informative"):
                    training.train_encoder(path, root / "missing-model", output, objective=objective)
                self.assertFalse(output.exists())

    def test_gold_requires_a_judged_positive(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, artifact = group_artifact(root)
            for row in artifact["groups"]:
                for page in row["pages"]:
                    if page["relevance"] is not None:
                        page["relevance"] = 0
            path = root / "groups.json"
            write_json(path, artifact)
            with self.assertRaisesRegex(ValueError, "judged positive"):
                training.train_encoder(path, root / "nonexistent-model", root / "output", objective="gold")


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "requires adaptive-models runtime")
class TorchTrainingTests(unittest.TestCase):
    def test_unknown_page_participates_in_temperature_scaled_kl(self):
        import torch

        student = torch.tensor([0.0, 0.0, 0.0], requires_grad=True)
        loss = training._group_loss(student, [0.0, 0.0, 4.0], [1, 0, None], "kd", 2.0, 0.0)
        loss.backward()
        self.assertAlmostEqual(loss.item(), 1.73215843, places=5)
        self.assertLess(student.grad[2].item(), 0)

    def test_verified_pair_term_ignores_unknown_pages(self):
        import torch

        student = torch.tensor([0.0, 0.0, 10.0], requires_grad=True)
        with_pair = training._group_loss(student, [0.0] * 3, [2, 0, None], "kd", 1.0, 2.0)
        kd_only = training._group_loss(student, [0.0] * 3, [2, 0, None], "kd", 1.0, 0.0)
        pair_term = with_pair - kd_only
        pair_term.backward()
        self.assertAlmostEqual(pair_term.item(), 1.38629436, places=5)
        self.assertEqual(student.grad.tolist(), [-1.0, 1.0, 0.0])

    def test_supervised_loss_uses_only_judged_support(self):
        import torch

        student = torch.tensor([0.0, 0.0, 20.0, 0.0], requires_grad=True)
        loss = training._group_loss(student, [200.0, 0.0, 200.0, 0.0], [2, 0, None, 1], "gold", 1.0, 0.0)
        loss.backward()
        self.assertAlmostEqual(loss.item(), 1.09861229, places=5)
        self.assertAlmostEqual(student.grad[0].item(), -1.0 / 3, places=6)
        self.assertAlmostEqual(student.grad[1].item(), 1.0 / 3, places=6)
        self.assertEqual(student.grad[2].item(), 0.0)
        self.assertAlmostEqual(student.grad[3].item(), 0.0, places=6)

    def test_actual_encoder_update_reload_and_content_identity(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, BertConfig
        from transformers import BertForSequenceClassification, BertTokenizerFast

        prior_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, prior_threads)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            model, output = root / "base", root / "checkpoint"
            model.mkdir()
            vocab = model / "vocab.txt"
            vocab.write_text(
                "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nwhat\nwas\nthe\nharbor\n"
                "orchard\nfigure\nannual\nreport\ncapacity\n2024\n2023\n.\n?\n",
                encoding="utf-8",
            )
            tokenizer = BertTokenizerFast(vocab=str(vocab), do_lower_case=True)
            self.assertNotEqual(tokenizer.convert_tokens_to_ids('harbor'), tokenizer.unk_token_id)
            tokenizer.save_pretrained(model)
            torch.manual_seed(123)
            original = BertForSequenceClassification(BertConfig(
                vocab_size=len(tokenizer), hidden_size=12, num_hidden_layers=1,
                num_attention_heads=2, intermediate_size=16, max_position_embeddings=64, num_labels=1,
            ))
            original.save_pretrained(model)
            pairs, groups = group_artifact(root)
            groups_path = root / "groups.json"
            extra = dict(groups["groups"][0], query_id="singleton", pages=groups["groups"][0]["pages"][:1])
            extra["pages"] = [dict(extra["pages"][0], relevance=1)]
            groups["groups"].append(extra)
            write_json(groups_path, groups)
            manifest = training.train_encoder(
                groups_path, model, output, learning_rate=0.01, pair_weight=0.2, seed=9, max_length=32,
            )
            self.assertEqual(manifest, read_json(output / "training_manifest.json"))
            self.assertEqual(manifest["role"], "train")
            self.assertEqual(manifest["groups_sha256"], sha256_file(groups_path))
            self.assertEqual(manifest["teacher_manifest"], groups["teacher_manifest"])
            self.assertEqual(manifest["teacher_cache_sha256"], groups["teacher_cache_sha256"])
            self.assertEqual(manifest["pairs_sha256"], groups["pairs_sha256"])
            self.assertEqual(manifest["steps"], 2)
            self.assertEqual(manifest["groups_skipped_by_reason"], {"single_candidate": 1})
            for page in groups["groups"][1]["pages"]:
                page["relevance"] = None
            write_json(groups_path, groups)
            gold = training.train_encoder(groups_path, model, root / "gold", objective="gold", max_length=32)
            self.assertEqual(gold["steps"], 1)
            self.assertEqual(gold["groups_skipped_by_reason"], {"no_judged_positive": 1, "single_judged_candidate": 1})
            self.assertEqual(gold["groups_without_judged_positive_skipped"], 1)
            self.assertTrue(all(0 < loss < 10 for loss in manifest["epoch_losses"]))
            self.assertEqual(len(manifest["epoch_losses"]), 1)
            with self.assertRaisesRegex(ValueError, "already exists"):
                training.train_encoder(groups_path, model, output)
            self.assertEqual(manifest, read_json(output / "training_manifest.json"))

            reloaded = AutoModelForSequenceClassification.from_pretrained(output, local_files_only=True).eval()
            self.assertFalse(torch.equal(original.classifier.weight, reloaded.classifier.weight))
            self.assertFalse(torch.equal(
                original.bert.embeddings.word_embeddings.weight, reloaded.bert.embeddings.word_embeddings.weight,
            ))
            bundle = read_json(pairs)
            batch = bundle["pairs"][:4]
            tokenizer = AutoTokenizer.from_pretrained(output, local_files_only=True)
            features = tokenizer([bundle["queries"][q] for q, _ in batch], [bundle["pages"][p] for _, p in batch],
                                 padding=True, truncation=True, max_length=32, return_tensors="pt")
            with torch.inference_mode():
                expected = reloaded(**features).logits[:, 0]
            cache_path = root / "scores.json"
            cache = scoring.score_action(pairs, cache_path, action="S", backend="encoder", model_path=output,
                                         max_length=32)
            self.assertEqual(cache, read_action(cache_path, pairs))
            torch.testing.assert_close(torch.tensor(cache["scores"][:4]), expected)
            self.assertTrue(all(value > 0 for value in cache["cost_ms"].values()))
            self.assertEqual(cache["manifest"]["timing_kind"], "measured")
            self.assertIn("hardware", cache["manifest"])
            self.assertEqual(cache["manifest"]["readout"], "raw_classifier_logit")
            self.assertEqual(cache["manifest"]["revision"], manifest["checkpoint_sha256"])

            copied = root / "copy"
            copytree(output, copied)
            self.assertEqual(scoring._checkpoint_digest(copied), manifest["checkpoint_sha256"])
            (copied / "training_manifest.json").write_text("{}", encoding="utf-8")
            self.assertEqual(scoring._checkpoint_digest(copied), manifest["checkpoint_sha256"])
            tokenizer_config = copied / "tokenizer_config.json"
            config = read_json(tokenizer_config)
            config["padding_side"] = "left"
            write_json(tokenizer_config, config)
            self.assertNotEqual(scoring._checkpoint_digest(copied), manifest["checkpoint_sha256"])

            from safetensors.torch import load, save_file

            weights = copied / "model.safetensors"
            incomplete = load(weights.read_bytes())
            del incomplete["classifier.weight"]
            save_file(incomplete, weights, metadata={"format": "pt"})
            with self.assertRaisesRegex(ValueError, "all trained model parameters"):
                scoring.score_action(pairs, root / "incomplete-scores.json", action="S", backend="encoder",
                                     model_path=copied, max_length=32)
            self.assertFalse((root / "incomplete-scores.json").exists())


if __name__ == "__main__":
    unittest.main()
