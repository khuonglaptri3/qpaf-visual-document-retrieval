"""Fit regularized per-action expected nDCG gains and replay whole-query decisions."""

from hashlib import sha256
import math
from pathlib import Path
import platform
from statistics import fmean
from time import perf_counter_ns

from qpaf.jev.contracts import decode_json, number, score_vector, write_json
from .contracts import validate_action, validate_bundle
from .evaluation import (
    _distinct_output, _incompatible_label_ids, _identities, _inputs, _labels, _metric_config, _metrics, _nonnegative, _positions,
    _ranking, _snapshot, _unit,
)


FEATURES = ("query_words", "candidate_count", "student_top_gap", "base_present", "base_top_gap",
            "student_base_top_disagreement", "mean_ocr_words", "empty_ocr_fraction")


def _features(bundle, positions, student):
    """Only query, initial candidate order/scores, S outputs, and retrieved OCR are observable."""
    q = bundle["pairs"][positions[0]][0]
    student_order = sorted(positions, key=student["scores"].__getitem__, reverse=True)
    student_top = student_order[0]
    student_gap = 0.0
    if len(positions) > 1:
        student_gap = student["scores"][student_top] - student["scores"][student_order[1]]
    base = bundle.get("base_scores")
    base_gap, disagreement = 0.0, 0.0
    if base is not None:
        base_order = sorted(positions, key=base.__getitem__, reverse=True)
        disagreement = int(student_top != base_order[0])
        if len(base_order) > 1:
            base_gap = base[base_order[0]] - base[base_order[1]]
    lengths = [len(bundle["pages"][bundle["pairs"][i][1]].split()) for i in positions]
    vector = [len(bundle["queries"][q].split()), len(positions), student_gap, int(base is not None),
              base_gap, disagreement, fmean(lengths), lengths.count(0)/len(lengths)]
    return score_vector(vector, len(FEATURES), "observable features")


def _standardize(row, means, scales):
    return [number((x - mean) / scale, "standardized feature") for x, mean, scale in zip(row, means, scales)]


def _solve(matrix, rhs):
    """Cholesky solve of the small positive-definite regularized normal equations."""
    size = len(rhs)
    lower = [[0.] * size for _ in rhs]
    for i in range(size):
        for j in range(i + 1):
            residual = matrix[i][j] - math.fsum(lower[i][h]*lower[j][h] for h in range(j))
            if i == j:
                if residual <= 0:
                    raise ValueError("ridge is too small for a numerically stable solve")
                lower[i][j] = math.sqrt(residual)
            else:
                lower[i][j] = residual / lower[j][j]
    y, w = [0.]*size, [0.]*size
    for i in range(size):
        y[i] = (rhs[i] - math.fsum(lower[i][j]*y[j] for j in range(i))) / lower[i][i]
    for i in reversed(range(size)):
        w[i] = (y[i] - math.fsum(lower[j][i]*w[j] for j in range(i+1, size))) / lower[i][i]
    return score_vector(w, size, "ridge coefficients")


def _action_set(actions):
    if set(actions) not in ({"S", "T"}, {"S", "T", "I"}):
        raise ValueError("expected S/T or S/T/I actions")


def fit_router(pairs_path, qrels_path, action_paths, output_path, *, role="train",
               gain="linear", k=10, ridge=1.0, eta=0.0):
    """Estimate E[nDCG(a)-nDCG(S)|observables] with train-only ridge regression."""
    if role != "train":
        raise ValueError("router fit requires role='train'")
    _metric_config(gain, k)
    ridge = number(ridge, "ridge")
    if ridge <= 0:
        raise ValueError("ridge must be positive")
    eta = _nonnegative(eta, "eta")
    _distinct_output(output_path, [pairs_path, qrels_path, *action_paths.values()])
    bundle, pairs_hash, actions, hashes = _inputs(pairs_path, action_paths)
    _action_set(actions)
    qrels, qrels_hash = _snapshot(qrels_path)
    positions = _positions(bundle)
    train = sorted(q for q, role_name in bundle["roles"].items() if role_name == "train")
    if not train:
        raise ValueError("bundle has no train queries")
    rows = [_features(bundle, positions[q], actions["S"]) for q in train]
    means = [fmean(column) for column in zip(*rows)]
    scales = []
    for mean, column in zip(means, zip(*rows)):
        # hypot avoids squaring large values directly.
        scale = number(math.hypot(*(v - mean for v in column)) / math.sqrt(len(train)), "feature scale")
        scales.append(scale or 1.0)
    standardized = [_standardize(row, means, scales) for row in rows]
    columns = list(zip(*standardized))
    gram = [[math.fsum(x*y for x, y in zip(left, right)) + (ridge if i == j else 0.0)
             for j, right in enumerate(columns)] for i, left in enumerate(columns)]
    outcomes = {a: [] for a in actions}
    incompatible_ids = _incompatible_label_ids(bundle)
    for q in train:
        grades = _labels(qrels, q, incompatible_ids)
        for a, cache in actions.items():
            ranking = _ranking(bundle, positions[q], cache)
            outcomes[a].append(_metrics(ranking, bundle.get("units", {}), grades, gain, k)["ndcg"])
    models = {}
    for a in sorted(actions.keys() - {"S"}):
        targets = [y - s for y, s in zip(outcomes[a], outcomes["S"])]
        intercept = fmean(targets)
        rhs = [math.fsum(x*(y-intercept) for x, y in zip(col, targets)) for col in columns]
        models[a] = {"intercept": intercept, "weights": _solve(gram, rhs),
                     "mean_train_cost_ms": fmean(actions[a]["cost_ms"][q] for q in train)}
    router = {
        "schema_version": 1, "role": role, "dataset": bundle["dataset"], "unit": _unit(bundle),
        "gain": gain, "k": k, "ridge": ridge, "eta": eta, "feature_names": list(FEATURES),
        "means": means, "scales": scales, "models": models, "model_identities": _identities(actions),
        "train_query_ids": train, "train_query_groups": sorted({bundle["query_groups"][q] for q in train}),
        "train_doc_ids": sorted({bundle["doc_ids"][bundle["pairs"][i][1]] for q in train for i in positions[q]}),
        "pairs_sha256": pairs_hash, "qrels_sha256": qrels_hash,
        "action_sha256": hashes,
    }
    write_json(output_path, router)
    return router


def _check_router(bundle, actions, router):
    _action_set(actions)
    if not isinstance(router, dict) or router.get("schema_version") != 1 or router.get("role") != "train":
        raise ValueError("invalid fitted train router")
    if router.get("model_identities") != _identities(actions):
        raise ValueError("action/model identity mismatch with fitted router")
    if router.get("dataset") != bundle["dataset"] or router.get("unit") != _unit(bundle):
        raise ValueError("router dataset or unit mismatch")
    held_out = {q for q, role in bundle["roles"].items() if role != "train"}
    held_groups = {bundle["query_groups"][q] for q in held_out}
    held_docs = {bundle["doc_ids"][page] for q, page in bundle["pairs"] if q in held_out}
    for field, identities in (("train_query_ids", held_out), ("train_query_groups", held_groups),
                              ("train_doc_ids", held_docs)):
        seen = router.get(field)
        if not isinstance(seen, list) or not seen or not all(isinstance(key, str) for key in seen):
            raise ValueError(f"router missing valid {field}")
        if identities.intersection(seen):
            raise ValueError(f"held-out pool overlaps fitted {field}")
    if router.get("feature_names") != list(FEATURES):
        raise ValueError("unsupported router feature schema")
    _metric_config(router.get("gain"), router.get("k"))
    _nonnegative(router.get("eta"), "eta")
    score_vector(router.get("means"), len(FEATURES), "means")
    if any(v <= 0 for v in score_vector(router.get("scales"), len(FEATURES), "scales")):
        raise ValueError("router feature scales must be positive")
    models = router.get("models")
    if not isinstance(models, dict) or models.keys() != actions.keys() - {"S"}:
        raise ValueError("router models must match available heavy actions")
    for coefficients in models.values():
        if not isinstance(coefficients, dict):
            raise ValueError("invalid router coefficients")
        score_vector(coefficients.get("weights"), len(FEATURES), "weights")
        number(coefficients.get("intercept"), "intercept")
        _nonnegative(coefficients.get("mean_train_cost_ms"), "mean_train_cost_ms")


def _decide(bundle, positions, student, router):
    values = _standardize(_features(bundle, positions, student), router["means"], router["scales"])
    choice, best = "S", 0.0
    # Deterministic utility ties retain S, then T, then I.
    for a in ("T", "I"):
        if a in router["models"]:
            model = router["models"][a]
            prediction = math.fsum(x*w for x, w in zip(values, model["weights"])) + model["intercept"]
            utility = number(prediction - router["eta"]*model["mean_train_cost_ms"], "utility")
            if utility > best:
                choice, best = a, utility
    return choice


def select_actions(bundle, actions, router):
    """Return one action per query. File callers use route to bind exact pair bytes."""
    validate_bundle(bundle)
    _action_set(actions)
    digest = actions["S"].get("pairs_sha256")
    for a, cache in actions.items():
        validate_action(cache, bundle, digest)
        if a != cache["action"]:
            raise ValueError(f"action key {a} conflicts with cache")
    _check_router(bundle, actions, router)
    return {q: _decide(bundle, indices, actions["S"], router) for q, indices in _positions(bundle).items()}


def route(pairs_path, action_paths, router_path, output_path):
    """Apply a fitted router and join full rankings from exact offline cache snapshots."""
    _distinct_output(output_path, [pairs_path, router_path, *action_paths.values()])
    bundle, pairs_hash, actions, hashes = _inputs(pairs_path, action_paths)
    raw = Path(router_path).read_bytes()
    router = decode_json(raw, router_path)
    _check_router(bundle, actions, router)
    queries = {}
    for q, pos in _positions(bundle).items():
        started = perf_counter_ns()
        choice = _decide(bundle, pos, actions["S"], router)
        elapsed = (perf_counter_ns() - started)/1_000_000
        queries[q] = {"action": choice, "router_ms": elapsed, "ranking": _ranking(bundle, pos, actions[choice])}
    artifact = {
        "schema_version": 1, "pairs_sha256": pairs_hash, "action_sha256": hashes,
        "router_sha256": sha256(raw).hexdigest(), "router_json": raw.decode("utf-8"),
        "router_device": "cpu", "router_hardware": platform.processor() or None,
        "router_timing_kind": "measured", "router_timing_scope": "features_and_decision_per_query",
        "queries": queries,
    }
    write_json(output_path, artifact)
    return artifact


def _verify_route(artifact, bundle, pairs_hash, actions, hashes, positions, gain, k):
    if artifact.get("schema_version") != 1 or artifact.get("pairs_sha256") != pairs_hash:
        raise ValueError("invalid route schema or pairs hash")
    if artifact.get("action_sha256") != hashes:
        raise ValueError("route action cache hashes do not match")
    source = artifact.get("router_json")
    if not isinstance(source, str) or sha256(source.encode()).hexdigest() != artifact.get("router_sha256"):
        raise ValueError("route router hash does not match embedded fitted artifact")
    router = decode_json(source.encode(), "route.router_json")
    _check_router(bundle, actions, router)
    if (gain, k) != (router["gain"], router["k"]):
        raise ValueError("evaluation gain and cutoff differ from fitted router objective")
    rows = artifact.get("queries")
    if artifact.get("router_timing_kind") != "measured" or not isinstance(rows, dict) or rows.keys() != positions.keys():
        raise ValueError("route requires measured router timings and exact query coverage")
    for q, pos in positions.items():
        row = rows[q]
        if not isinstance(row, dict):
            raise ValueError(f"route query {q!r} requires a decision")
        action = _decide(bundle, pos, actions["S"], router)
        if row.get("action") != action or row.get("ranking") != _ranking(bundle, pos, actions[action]):
            raise ValueError(f"route action or ranking mismatch for query {q!r}")
        _nonnegative(row.get("router_ms"), "router_ms")
