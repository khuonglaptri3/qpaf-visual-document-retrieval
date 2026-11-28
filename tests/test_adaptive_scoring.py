from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from qpaf.adaptive import scoring
from qpaf.adaptive.contracts import read_action
from qpaf.adaptive.data import demo_bundle
from qpaf.jev.contracts import sha256_file, write_json


class ActionScoringTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.pairs, self.raw, self.output = (root / name for name in ("pairs.json", "raw.json", "cache.json"))
        self.bundle, _ = demo_bundle()
        write_json(self.pairs, self.bundle)
        self.payload = {
            "scores": [[query, page, index] for index, (query, page) in enumerate(self.bundle["pairs"])][::-1],
            "cost_ms": {query: 12.5 for query in self.bundle["queries"]},
            "images_sha256": {
                page: sha256(page.encode()).hexdigest() for _, page in self.bundle["pairs"]
            },
        }

    def import_images(self):
        write_json(self.raw, self.payload)
        return scoring.import_action(
            self.pairs, self.raw, self.output, action="I",
            model_id="example/vision-model", revision="e" * 40, timing_kind="assumed",
        )

    def test_import_aligns_rows_and_preserves_image_and_timing_provenance(self):
        cache = self.import_images()
        self.assertEqual(cache, read_action(self.output, self.pairs))
        self.assertEqual(cache["scores"], list(range(24)))
        self.assertEqual(cache["cost_ms"]["q1"], 12.5)
        self.assertEqual(cache["manifest"]["images_sha256"], self.payload["images_sha256"])
        self.assertEqual(cache["manifest"]["timing_kind"], "assumed")
        self.assertEqual(cache["manifest"]["model_id"], "example/vision-model")
        self.assertEqual(cache["manifest"]["revision"], "e" * 40)
        self.assertEqual(cache["manifest"]["raw_sha256"], sha256_file(self.raw))
        self.assertTrue(cache["manifest"]["synthetic"])

    def test_import_rejects_incomplete_or_invalid_score_rows(self):
        rows = self.payload["scores"]
        query, page, _ = rows[0]
        for candidates in (rows[1:], rows + [rows[0]], [[query, "unknown-page", 0]] + rows[1:],
                           [[query, page, True]] + rows[1:]):
            with self.subTest(candidates=candidates[:1]), self.assertRaises(ValueError):
                self.payload["scores"] = candidates
                self.import_images()
            self.assertFalse(self.output.exists())

    def test_import_rejects_missing_images_and_costs(self):
        for key in ("images_sha256", "cost_ms"):
            original = self.payload[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.payload[key] = {}
                self.import_images()
            self.payload[key] = original
        self.payload["images_sha256"][next(iter(self.payload["images_sha256"]))] = "bad"
        with self.assertRaises(ValueError):
            self.import_images()
        self.assertFalse(self.output.exists())

    def test_no_model_download_without_an_explicit_remote_commit(self):
        for revision in (None, "main", "v1"):
            with self.subTest(revision=revision), self.assertRaisesRegex(ValueError, "revision"):
                scoring.score_action(
                    self.pairs, self.output, action="T", backend="qwen",
                    model_path="example/model", revision=revision,
                )

    def test_image_and_unknown_backends_do_not_fall_back_to_text(self):
        for action, backend in (("I", "bge"), ("S", "lexical")):
            with self.subTest(action=action, backend=backend), self.assertRaises(ValueError):
                scoring.score_action(self.pairs, self.output, action=action, backend=backend)

    def test_existing_input_cannot_be_overwritten_by_import(self):
        write_json(self.raw, self.payload)
        before = self.raw.read_bytes()
        with self.assertRaises(ValueError):
            scoring.import_action(
                self.pairs, self.raw, self.raw, action="I", model_id="example/vision-model",
                revision="e" * 40, timing_kind="measured",
            )
        self.assertEqual(self.raw.read_bytes(), before)


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "requires adaptive-models runtime")
class TextActionTests(unittest.TestCase):
    def test_qwen_scores_the_official_prompt_with_yes_minus_no(self):
        import torch
        from tokenizers.pre_tokenizers import ByteLevel
        from transformers import Qwen2Tokenizer, Qwen3Config, Qwen3ForCausalLM

        prior_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, prior_threads)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "qwen"
            tokens = list(dict.fromkeys([
                "[UNK]", "[PAD]", "yes", "no", "<|im_start|>", "<|im_end|>",
                *sorted(ByteLevel.alphabet()), "ye",
            ]))
            tokenizer = Qwen2Tokenizer(
                vocab={token: index for index, token in enumerate(tokens)},
                merges=[("y", "e"), ("ye", "s"), ("n", "o")],
                unk_token="[UNK]", pad_token="[PAD]", eos_token="[PAD]",
                additional_special_tokens=["<|im_start|>", "<|im_end|>"],
            )
            tokenizer.save_pretrained(checkpoint)
            model = Qwen3ForCausalLM(Qwen3Config(
                vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                head_dim=8, max_position_embeddings=512,
            )).eval()
            model.save_pretrained(checkpoint)
            bundle = {
                "dataset": "tiny-qwen-fixture", "synthetic": True, "top_k": 2,
                "queries": {"q": "fruit"}, "pages": {"p1": "apple", "p2": "red car"},
                "pairs": [["q", "p1"], ["q", "p2"]],
                "doc_ids": {"p1": "d1", "p2": "d2"}, "query_groups": {"q": "g"}, "roles": {"q": "train"},
            }
            pairs = root / "pairs.json"
            write_json(pairs, bundle)
            cache = scoring.score_action(pairs, root / "scores.json", action="T", backend="qwen",
                                         model_path=checkpoint, max_length=384)
            self.assertEqual(cache["manifest"]["readout"], "yes_minus_no_logit")
            self.assertEqual(cache["manifest"]["max_length"], 384)
            self.assertTrue(cache["manifest"]["prompt_sha256"])
            for index, page in enumerate(bundle["pages"].values()):
                prompt = (
                    '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
                    'and the Instruct provided. Note that the answer can only be "yes" or "no".'
                    '<|im_end|>\n<|im_start|>user\n<Instruct>: Given a question, retrieve the document page '
                    f'that contains the answer\n<Query>: fruit\n<Document>: {page}'
                    '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
                )
                inputs = tokenizer(prompt, return_tensors="pt", return_token_type_ids=False)
                with torch.inference_mode():
                    logits = model(**inputs).logits[0, -1]
                self.assertAlmostEqual(cache["scores"][index], (logits[2] - logits[3]).item(), places=5)


if __name__ == "__main__":
    unittest.main()
