"""Score byte-bound adaptive actions with actual text models or complete external results."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import platform
import re
from time import perf_counter

from qpaf.jev.backends import INSTRUCTION, PREFIX, SUFFIX, TransformerAdapter, _weight_files, model_spec
from qpaf.jev.contracts import (
    decode_json, encode_json, number, positive_int, score_vector, sha256_file, text_id, write_json,
)

from .contracts import ACTIONS, _is_checkpoint_revision, _is_sha256, timing_context, validate_action, validate_bundle


TRAINING_MANIFEST = "training_manifest.json"
_TEXT_BACKENDS = ("encoder", "bge", "qwen")
_HUB_ID = re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")
_ADAPTER_ERROR = "adapter-backed checkpoints are unsupported, supply a merged full checkpoint"


def _checkpoint_digest(path):
    """Hash local model files with their relative names, independent of checkpoint location."""
    path = Path(path)
    if any((path / name).exists() or (path / name).is_symlink() for name in _ADAPTER_FILES):
        raise ValueError(_ADAPTER_ERROR)
    weights = _weight_files(path)
    if not weights:
        raise ValueError(f"no supported model weights found in local checkpoint {path}")
    files = {
        file.relative_to(path).as_posix(): file
        for file in path.rglob("*")
        if file.is_file() and file != path / TRAINING_MANIFEST
        and not {".git", ".cache"}.intersection(file.relative_to(path).parts)
    }
    files.update(weights)
    names, targets = {}, {}
    for name, file in sorted(files.items()):
        target = file.resolve()
        if target not in targets:
            targets[target] = sha256_file(target)
        names[name] = targets[target]
    return sha256(encode_json(names)).hexdigest()


def _model_reference(model_path, revision):
    """Resolve an existing local directory or an explicitly pinned Hugging Face repository."""
    if model_path is None:
        raise ValueError("model_path must identify a local checkpoint directory or a model repository")
    model = Path(model_path)
    if model.is_dir():
        model = model.resolve()
        digest = _checkpoint_digest(model)
        if revision is not None and revision != digest:
            raise ValueError("local checkpoint revision does not match its content digest")
        return str(model), None, {"model_id": "local-checkpoint", "revision": digest}
    if model.exists() or not _HUB_ID.fullmatch(str(model_path)):
        raise ValueError(f"expected an existing local checkpoint directory or a repository ID: {model_path}")
    if not isinstance(revision, str) or not _COMMIT.fullmatch(revision):
        raise ValueError("remote model revision must be pinned to a full 40-character commit SHA")
    try:
        from transformers.utils.peft_utils import find_adapter_config_file
    except ImportError as exc:
        raise ValueError("install requirements/adaptive-models.txt to inspect remote model metadata") from exc
    if find_adapter_config_file(str(model_path), revision=revision) is not None:
        raise ValueError(_ADAPTER_ERROR)
    return str(model_path), revision, {"model_id": str(model_path), "revision": revision}


def _check_local_model(model, hub_revision, identity):
    if hub_revision is None and _checkpoint_digest(model) != identity["revision"]:
        raise ValueError("local checkpoint changed during model load")


def _torch_device(device):
    try:
        import torch
    except ImportError as exc:
        raise ValueError("install requirements/adaptive-models.txt to train or score with a model") from exc

    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable, select device='cpu' or install a CUDA Torch runtime")
    return torch, target


def _load_complete_model(loader, model, hub_revision, **kwargs):
    encoder, report = loader.from_pretrained(
        model, revision=hub_revision, local_files_only=hub_revision is None, output_loading_info=True,
        adapter_kwargs={"revision": hub_revision, "local_files_only": hub_revision is None}, **kwargs,
    )
    if getattr(encoder, "_hf_peft_config_loaded", False) or getattr(encoder, "peft_config", None):
        raise ValueError(_ADAPTER_ERROR)
    if report["missing_keys"] or report["mismatched_keys"]:
        raise ValueError("checkpoint must supply all trained model parameters")
    return encoder


class _CompleteTextAdapter(TransformerAdapter):
    """Use Jev tokenization/readout with an explicitly checked Transformers load."""

    def __init__(self, config, torch, dtype):
        from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

        self.torch, self.device, self.cap = torch, config["device"], config["input_cap"]
        self.qwen = config["backend"] == "qwen"
        model, revision = config["model"], config["hub_revision"]
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, local_files_only=revision is None)
        if self.qwen:
            self.tokenizer.padding_side = "left"
            self.prefix = self.tokenizer.encode(PREFIX, add_special_tokens=False)
            self.suffix = self.tokenizer.encode(SUFFIX, add_special_tokens=False)
            if self.cap <= len(self.prefix) + len(self.suffix):
                raise ValueError("Qwen input cap must leave room for the query and document after the prompt")
            self.yes, self.no = (self.tokenizer.convert_tokens_to_ids(token) for token in ("yes", "no"))
            if self.yes == self.no or {None, self.tokenizer.unk_token_id}.intersection((self.yes, self.no)):
                raise ValueError("Qwen tokenizer must have distinct yes and no tokens")
        loader = AutoModelForCausalLM if self.qwen else AutoModelForSequenceClassification
        self.model = _load_complete_model(loader, model, revision, dtype=dtype).to(self.device).eval()


def _pairs_snapshot(pairs_path, output_path, *other_inputs):
    output = Path(output_path).resolve()
    if any(output == Path(source).resolve() for source in (pairs_path, *other_inputs)):
        raise ValueError("action output must differ from its input files")
    raw = Path(pairs_path).read_bytes()
    return validate_bundle(decode_json(raw, pairs_path)), sha256(raw).hexdigest()


def _write_action(output_path, bundle, pairs_sha256, action, scores, costs, manifest):
    cache = {
        "schema_version": 1,
        "action": action,
        "pairs_sha256": pairs_sha256,
        "scores": scores,
        "cost_ms": costs,
        "manifest": {**manifest, "synthetic": bundle.get("synthetic", False)},
    }
    validate_action(cache, bundle, pairs_sha256)
    write_json(output_path, cache)
    return cache


def score_action(pairs_path, output_path, *, action, backend, model_path=None, revision=None,
                 device="cpu", max_length=512):
    """Measure text inference per query and write scores in original candidate-pair order."""
    if action not in ("S", "T"):
        raise ValueError("text scoring requires an S or T action. Use import-action for I.")
    if backend not in _TEXT_BACKENDS:
        raise ValueError(f"backend: expected one of {_TEXT_BACKENDS}")
    positive_int(max_length, "max_length")
    bundle, pairs_sha256 = _pairs_snapshot(pairs_path, output_path)
    spec = model_spec(backend) if backend in ("bge", "qwen") else None
    if model_path is None and spec is not None:
        model_path = spec["model"]
    model, hub_revision, identity = _model_reference(model_path, revision)
    if hub_revision is None and Path(output_path).resolve().is_relative_to(Path(model)):
        raise ValueError("action output must be outside the local checkpoint directory")

    torch, target = _torch_device(device)
    precision = "float32"
    if target.type == "cuda" and spec is not None:
        precision = {"fp16": "float16", "bf16": "bfloat16"}[spec["cuda_precision"]]
    try:
        adapter = _CompleteTextAdapter(
            {"model": model, "hub_revision": hub_revision, "device": target,
             "input_cap": max_length, "backend": backend},
            torch, getattr(torch, precision),
        )
    except ImportError as exc:
        raise ValueError("install requirements/adaptive-models.txt to score with Transformers") from exc
    _check_local_model(model, hub_revision, identity)

    positions = defaultdict(list)
    for index, (query_id, page_id) in enumerate(bundle["pairs"]):
        positions[query_id].append((index, page_id))
    scores, costs = [0.0] * len(bundle["pairs"]), {}
    for query_id, candidates in positions.items():
        if target.type == "cuda":
            torch.cuda.synchronize(target)
        started = perf_counter()
        batch = [(bundle["queries"][query_id], bundle["pages"][page]) for _, page in candidates]
        values, _ = adapter.score(batch)
        if target.type == "cuda":
            torch.cuda.synchronize(target)
        costs[query_id] = (perf_counter() - started) * 1000
        for (index, _), value in zip(candidates, score_vector(values, len(batch)), strict=True):
            scores[index] = value

    hardware = None
    if target.type == "cuda":
        hardware = torch.cuda.get_device_name(target)
    elif target.type == "cpu":
        hardware = platform.processor() or None
    manifest = {
        **identity,
        "backend": backend,
        "readout": "raw_classifier_logit" if spec is None else spec["readout"],
        "max_length": max_length,
        "device": str(target),
        "hardware": hardware,
        "precision": precision,
        "timing_kind": "measured",
        "timing_scope": "per_query_tokenization_forward_score_transfer",
    }
    if backend == "qwen":
        manifest["prompt_sha256"] = sha256(encode_json([PREFIX, INSTRUCTION, SUFFIX])).hexdigest()
    return _write_action(output_path, bundle, pairs_sha256, action, scores, costs, manifest)


def import_action(pairs_path, raw_path, output_path, *, scoring_spec_path, action, model_id, revision, timing_kind):
    """Import an external scorer's complete scores, timings and (for I) image digests."""
    if action not in ACTIONS:
        raise ValueError(f"action: expected one of {ACTIONS}")
    if not text_id(model_id):
        raise ValueError("external scorer requires a model ID")
    if not _is_checkpoint_revision(revision):
        raise ValueError("external scorer revision must be a full 40-digit commit or SHA-256 digest")
    bundle, pairs_sha256 = _pairs_snapshot(pairs_path, output_path, raw_path, scoring_spec_path)
    raw = Path(raw_path).read_bytes()
    payload = decode_json(raw, raw_path)
    if not isinstance(payload, dict) or not isinstance(payload.get("scores"), list):
        raise ValueError("external scores: expected an object with a scores array")
    for field, expected_digest in (("pairs_sha256", pairs_sha256),
                                   ("scoring_spec_sha256", sha256_file(scoring_spec_path))):
        digest = payload.get(field)
        if not _is_sha256(digest) or digest.lower() != expected_digest:
            raise ValueError(f"external {field} must match the frozen input bytes")
    expected = {tuple(pair) for pair in bundle["pairs"]}
    indexed = {}
    for index, row in enumerate(payload["scores"]):
        if not isinstance(row, list) or len(row) != 3 or not all(map(text_id, row[:2])):
            raise ValueError(f"scores[{index}]: expected [query_id, page_id, score]")
        query_id, page_id, score = row
        pair = query_id, page_id
        if pair in indexed:
            raise ValueError(f"external scores: duplicate pair {pair!r}")
        if pair not in expected:
            raise ValueError(f"external scores: unexpected pair {pair!r}")
        indexed[pair] = number(score, f"scores[{index}][2]")
    if missing := expected - indexed.keys():
        raise ValueError(f"external scores: missing {len(missing)} candidate pairs, including {min(missing)!r}")

    manifest = {
        "model_id": model_id,
        "revision": revision.lower(),
        "scoring_spec_sha256": payload["scoring_spec_sha256"].lower(),
        "timing_kind": timing_kind,
        "backend": "external",
        "readout": "external_score",
        **timing_context(payload),
        "raw_sha256": sha256(raw).hexdigest(),
    }
    if action == "I":
        manifest["images_sha256"] = payload.get("images_sha256")
    scores = [indexed[tuple(pair)] for pair in bundle["pairs"]]
    return _write_action(output_path, bundle, pairs_sha256, action, scores, payload.get("cost_ms"), manifest)
