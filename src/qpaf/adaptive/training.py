"""Fine-tune a single-logit encoder from train-only listwise teacher or page-label groups."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from qpaf.jev.contracts import decode_json, number, positive_int, text_id, write_json

from .contracts import _is_sha256
from .data import STRATEGIES
from .scoring import (
    TRAINING_MANIFEST, _check_local_model, _checkpoint_digest, _load_complete_model, _model_reference, _torch_device,
)


def _validate_groups(artifact):
    if (not isinstance(artifact, dict) or type(artifact.get("schema_version")) is not int
            or artifact["schema_version"] != 1):
        raise ValueError("training groups: expected an object with schema_version 1")
    if artifact.get("role") != "train":
        raise ValueError("training groups require role='train'")
    if not text_id(artifact.get("dataset")) or type(artifact.get("synthetic")) is not bool:
        raise ValueError("training groups require dataset and boolean synthetic provenance")
    if artifact.get("strategy") not in STRATEGIES:
        raise ValueError(f"training groups: expected a sampling strategy in {STRATEGIES}")
    for field in ("pairs_sha256", "teacher_cache_sha256"):
        if (field == "pairs_sha256" or field in artifact) and not _is_sha256(artifact.get(field)):
            raise ValueError(f"training groups require a SHA-256 digest for {field}")
    teacher = artifact.get("teacher_manifest")
    if (artifact.get("teacher_action") not in ("T", "I") or not isinstance(teacher, dict)
            or not all(text_id(teacher.get(field)) for field in ("model_id", "revision"))
            or teacher.get("synthetic") is not artifact["synthetic"]
            or teacher.get("timing_kind") not in ("measured", "assumed")):
        raise ValueError("training groups require complete T or I teacher provenance")
    if artifact["teacher_action"] == "I":
        images = teacher.get("images_sha256")
        if not isinstance(images, dict) or not images or not all(_is_sha256(digest) for digest in images.values()):
            raise ValueError("I teacher manifest requires SHA-256 image digests")
    else:
        images = None

    groups = artifact.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("training groups require at least one query group")
    queries, page_records = set(), {}
    for row in groups:
        if not isinstance(row, dict) or not all(text_id(row.get(field)) for field in ("query_id", "group", "query")):
            raise ValueError("training group requires query_id, group and query strings")
        query_id = row["query_id"]
        if row.get("role", "train") != "train":
            raise ValueError(f"query {query_id!r} has a non-train role")
        if query_id in queries:
            raise ValueError(f"duplicate training query {query_id!r}")
        queries.add(query_id)
        pages = row.get("pages")
        if not isinstance(pages, list) or not pages:
            raise ValueError(f"query {query_id!r} has no candidate pages")
        seen_pages = set()
        for page in pages:
            if (not isinstance(page, dict) or not text_id(page.get("page_id"))
                    or not text_id(page.get("doc_id")) or not isinstance(page.get("text"), str)):
                raise ValueError(f"query {query_id!r} requires page_id, doc_id and page text")
            if page.get("role", "train") != "train":
                raise ValueError(f"page {page['page_id']!r} has a non-train role")
            page_id = page["page_id"]
            if page_id in seen_pages:
                raise ValueError(f"query {query_id!r} has duplicate page {page_id!r}")
            seen_pages.add(page_id)
            if images is not None and page_id not in images:
                raise ValueError(f"I teacher manifest has no image digest for page {page_id!r}")
            record = page["doc_id"], page["text"]
            if page_records.setdefault(page_id, record) != record:
                raise ValueError(f"page {page_id!r} has inconsistent document or text")
            number(page.get("teacher_score"), f"{page_id}.teacher_score")
            if "relevance" not in page:
                raise ValueError(f"{page_id}.relevance must be a grade or null")
            grade = page["relevance"]
            if grade is not None and number(grade, f"{page_id}.relevance") < 0:
                raise ValueError(f"{page_id}.relevance must be nonnegative")
    if "roles" in artifact and artifact["roles"] != dict.fromkeys(queries, "train"):
        raise ValueError("training group roles must cover every query with role='train'")
    return groups


def _group_loss(student, teacher, grades, objective, temperature, pair_weight):
    import torch
    from torch.nn import functional as F

    if objective == "kd":
        teacher_logits = student.new_tensor(teacher, dtype=torch.float64)
        teacher_logits -= teacher_logits.max()
        student_log_probs = F.log_softmax(student.double() / temperature, dim=0)
        teacher_probs = F.softmax(teacher_logits / temperature, dim=0)
        loss = F.kl_div(student_log_probs, teacher_probs, reduction="sum") * temperature ** 2
    else:
        judged = [index for index, grade in enumerate(grades) if grade is not None]
        target = student.new_tensor([grades[index] for index in judged], dtype=torch.float64)
        target /= target.max()
        target /= target.sum()
        loss = -(target * F.log_softmax(student[judged].double(), dim=0)).sum()

    if pair_weight:
        positives = [index for index, grade in enumerate(grades) if grade is not None and grade > 0]
        negatives = [index for index, grade in enumerate(grades) if grade == 0]
        if positives and negatives:
            margins = student[negatives][None, :] - student[positives][:, None]
            loss = loss + pair_weight * F.softplus(margins).mean()
    return loss


def _new_output(path):
    if path.exists() or path.is_symlink():
        raise ValueError(f"training output already exists: {path}")


def train_encoder(groups_path, model_path, output_dir, *, revision=None, epochs=1, learning_rate=2e-5,
                  temperature=1.0, pair_weight=0.0, seed=42, max_length=512, device="cpu", objective="kd"):
    """Train one batch per query group and publish a complete Transformers checkpoint."""
    positive_int(epochs, "epochs")
    positive_int(max_length, "max_length")
    if type(seed) is not int:
        raise ValueError("seed: expected an integer")
    learning_rate = number(learning_rate, "learning_rate")
    temperature = number(temperature, "temperature")
    pair_weight = number(pair_weight, "pair_weight")
    if learning_rate <= 0 or temperature <= 0 or pair_weight < 0:
        raise ValueError("learning_rate and temperature must be positive and pair_weight nonnegative")
    if objective not in ("kd", "gold"):
        raise ValueError("objective: expected kd or gold")

    output = Path(output_dir).absolute()
    _new_output(output)
    raw = Path(groups_path).read_bytes()
    artifact = decode_json(raw, groups_path)
    groups, skipped = [], Counter()
    for row in _validate_groups(artifact):
        pages = row["pages"]
        if objective == "gold":
            judged = [page["relevance"] for page in pages if page["relevance"] is not None]
            if not any(judged):
                skipped["no_judged_positive"] += 1
                continue
            if len(judged) == 1:
                skipped["single_judged_candidate"] += 1
                continue
        elif len(pages) == 1:
            skipped["single_candidate"] += 1
            continue
        groups.append(row)
    if not groups:
        support = "two judged candidates including a judged positive" if objective == "gold" else "two candidates"
        raise ValueError(f"no informative {objective} groups: each needs at least {support}; skipped {dict(skipped)}")

    model, hub_revision, identity = _model_reference(model_path, revision)
    if hub_revision is None and output.resolve().is_relative_to(Path(model)):
        raise ValueError("training output must be outside the input checkpoint directory")
    torch, target = _torch_device(device)
    try:
        import transformers
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise ValueError("install requirements/adaptive-models.txt to train with Transformers") from exc

    rng = Random(seed)
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model, revision=hub_revision, local_files_only=hub_revision is None)
    encoder = _load_complete_model(AutoModelForSequenceClassification, model, hub_revision)
    _check_local_model(model, hub_revision, identity)
    if encoder.config.num_labels != 1:
        raise ValueError("encoder requires one classifier logit per pair")
    encoder.to(target).train()
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=learning_rate)
    epoch_losses = []
    for _ in range(epochs):
        total = 0.0
        for row in rng.sample(groups, len(groups)):
            pages = row["pages"]
            inputs = tokenizer(
                [row["query"]] * len(pages), [page["text"] for page in pages], padding=True,
                truncation=True, max_length=max_length, return_tensors="pt",
            ).to(target)
            optimizer.zero_grad(set_to_none=True)
            logits = encoder(**inputs).logits
            if tuple(logits.shape) != (len(pages), 1):
                raise ValueError(f"encoder expected one logit per pair, received {tuple(logits.shape)}")
            loss = _group_loss(
                logits[:, 0], [page["teacher_score"] for page in pages], [page["relevance"] for page in pages],
                objective, temperature, pair_weight,
            )
            value = number(loss.item(), f"loss for {row['query_id']!r}")
            loss.backward()
            optimizer.step()
            total += value / len(groups)
        epoch_losses.append(total)

    manifest = {
        "schema_version": 1,
        "dataset": artifact["dataset"],
        "synthetic": artifact["synthetic"],
        "role": "train",
        "strategy": artifact["strategy"],
        "groups_sha256": sha256(raw).hexdigest(),
        "pairs_sha256": artifact["pairs_sha256"],
        "teacher_action": artifact["teacher_action"],
        "teacher_manifest": artifact["teacher_manifest"],
        "initial_model": identity,
        "objective": objective,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "temperature": temperature,
        "pair_weight": pair_weight,
        "seed": seed,
        "max_length": max_length,
        "device": str(target),
        "torch_version": str(torch.__version__),
        "transformers_version": transformers.__version__,
        "steps": epochs * len(groups),
        "groups_trained": len(groups),
        "groups_skipped": sum(skipped.values()),
        "groups_skipped_by_reason": dict(skipped),
        "groups_without_judged_positive_skipped": skipped["no_judged_positive"],
        "epoch_losses": epoch_losses,
    }
    if "teacher_cache_sha256" in artifact:
        manifest["teacher_cache_sha256"] = artifact["teacher_cache_sha256"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".adaptive-training-") as staging:
        checkpoint = Path(staging) / "checkpoint"
        encoder.save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        manifest["checkpoint_sha256"] = _checkpoint_digest(checkpoint)
        write_json(checkpoint / TRAINING_MANIFEST, manifest)
        _new_output(output)
        checkpoint.rename(output)
    return manifest
