"""Validate candidate identities, role isolation, and byte-bound action caches."""

from hashlib import sha256
from pathlib import Path
import re

from qpaf.jev.contracts import (
    decode_json,
    number,
    read_json,
    score_vector,
    text_id,
    validate_pairs,
)


ROLES = ("train", "development", "calibration", "test")
ACTIONS = ("S", "T", "I")
TIMING_FIELDS = ("device", "hardware", "timing_scope")


def timing_context(metadata):
    """Read optional producer timing metadata; absent fields stay explicitly unknown."""
    context = {field: metadata.get(field) for field in TIMING_FIELDS}
    for field, value in context.items():
        if value is not None and not text_id(value):
            raise ValueError(f"timing context {field} must be a nonempty string or null")
    return context


def _covered_map(value, ids, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name}: expected a mapping")
    expected = set(ids)
    missing, extra = expected - value.keys(), value.keys() - expected
    if missing or extra:
        raise ValueError(
            f"{name}: missing IDs {sorted(missing)}, unexpected IDs {sorted(extra, key=repr)}"
        )
    return value


def _record_role(assignments, identity, role, name):
    first_role = assignments.setdefault(identity, role)
    if first_role != role:
        raise ValueError(f"{name} {identity!r} spans roles {first_role!r} and {role!r}")


def validate_bundle(bundle):
    """Validate the ordered pair pool and its exact document and query assignments."""
    validate_pairs(bundle)
    docs = _covered_map(bundle.get("doc_ids"), bundle["pages"], "doc_ids")
    groups = _covered_map(bundle.get("query_groups"), bundle["queries"], "query_groups")
    roles = _covered_map(bundle.get("roles"), bundle["queries"], "roles")
    for name, identities in (("doc_ids", docs), ("query_groups", groups)):
        for key, identity in identities.items():
            if not text_id(identity):
                raise ValueError(f"{name}[{key!r}]: expected a nonempty identity string")

    partition_roles = {
        "train": ("train",),
        "validation": ("development", "calibration"),
        "test": ("test",),
        None: ROLES,
    }[bundle.get("partition")]
    group_roles, document_roles = {}, {}
    for query_id, role in roles.items():
        if role not in ROLES:
            raise ValueError(f"roles[{query_id!r}]: expected one of {ROLES}")
        if role not in partition_roles:
            raise ValueError(f"role {role!r} for {query_id!r} conflicts with the source partition")
        _record_role(group_roles, groups[query_id], role, "query group")
    for query_id, page_id in bundle["pairs"]:
        _record_role(document_roles, docs[page_id], roles[query_id], "document")
    return bundle


def load_bundle(path):
    """Load a validated adaptive pair bundle from JSON."""
    return validate_bundle(read_json(path))


def _is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def _is_checkpoint_revision(value):
    return _is_sha256(value) or (isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{40}", value) is not None)


def validate_action(cache, bundle, pairs_sha256):
    """Check each score, cost, and provenance field against the given pair snapshot."""
    validate_bundle(bundle)
    if not isinstance(cache, dict) or type(cache.get("schema_version")) is not int or cache["schema_version"] != 1:
        raise ValueError("action cache: expected an object with schema_version 1")
    action = cache.get("action")
    if action not in ACTIONS:
        raise ValueError(f"action: expected one of {ACTIONS}")
    if not _is_sha256(pairs_sha256) or cache.get("pairs_sha256") != pairs_sha256:
        raise ValueError("pairs_sha256 does not match the bytes of the pairs file")

    score_vector(cache.get("scores"), len(bundle["pairs"]))
    costs = _covered_map(cache.get("cost_ms"), bundle["queries"], "cost_ms")
    for query_id, value in costs.items():
        field = f"cost_ms[{query_id!r}]"
        if number(value, field) < 0:
            raise ValueError(f"{field}: expected nonnegative milliseconds")

    manifest = cache.get("manifest")
    if not isinstance(manifest, dict):
        raise ValueError("action cache: manifest must be an object")
    for field in ("model_id", "revision"):
        if not text_id(manifest.get(field)):
            raise ValueError(f"manifest.{field}: expected a nonempty string")
    if manifest.get("backend") == "external":
        if not _is_checkpoint_revision(manifest.get("revision")):
            raise ValueError("manifest.revision: external checkpoint needs a full 40-digit commit or SHA-256 digest")
        if not _is_sha256(manifest.get("scoring_spec_sha256")):
            raise ValueError("manifest.scoring_spec_sha256: expected a SHA-256 digest")
    if type(manifest.get("synthetic")) is not bool or manifest["synthetic"] != bundle.get("synthetic", False):
        raise ValueError("manifest.synthetic must be boolean and match the pairs bundle")
    timing_context(manifest)
    if manifest.get("timing_kind") not in ("measured", "assumed"):
        raise ValueError("manifest.timing_kind must be measured or assumed")
    if action == "I":
        images = _covered_map(
            manifest.get("images_sha256"), (page for _, page in bundle["pairs"]), "manifest.images_sha256"
        )
        for page_id, digest in images.items():
            if not _is_sha256(digest):
                raise ValueError(f"manifest.images_sha256[{page_id!r}]: expected a SHA-256 digest")
    return cache


def read_action(path, pairs_path):
    """Load a cache against the exact bytes read and validated as one pairs snapshot."""
    raw = Path(pairs_path).read_bytes()
    bundle = decode_json(raw, pairs_path)
    return validate_action(read_json(path), bundle, sha256(raw).hexdigest())
