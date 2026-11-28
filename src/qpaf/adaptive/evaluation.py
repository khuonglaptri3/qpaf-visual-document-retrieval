"""Evaluate immutable action-cache replays and compare paired query outcomes."""

import csv
from collections import Counter, defaultdict
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from random import Random
from statistics import fmean

from qpaf.jev.contracts import (
    atomic_write, decode_json, encode_json, number, positive_int, text_id, write_json,
)
from .contracts import ACTIONS, ROLES, TIMING_FIELDS, timing_context, _is_sha256, _is_checkpoint_revision, validate_action, validate_bundle


IDENTITY_FIELDS = (
    "model_id", "revision", "synthetic", "backend", "readout", "max_length",
    "precision", "prompt_sha256", "scoring_spec_sha256",
)
METRICS = ("ndcg", "recall", "mrr", "candidate_recall")
FIXED_POLICIES = ("direct-S", "direct-T", "direct-I", "cascade-T", "cascade-I")
METRIC_PROTOCOL = "ndcg-recall-mrr-at-k/v1"


def _snapshot(path):
    raw = Path(path).read_bytes()
    return decode_json(raw, path), sha256(raw).hexdigest()


def _inputs(pairs_path, action_paths):
    bundle, pairs_hash = _snapshot(pairs_path)
    validate_bundle(bundle)
    if not isinstance(action_paths, dict) or not action_paths or set(action_paths) - set(ACTIONS):
        raise ValueError("action_paths must map S, T or I to action cache files")
    caches, hashes = {}, {}
    for name, path in action_paths.items():
        cache, digest = _snapshot(path)
        validate_action(cache, bundle, pairs_hash)
        if cache["action"] != name:
            raise ValueError(f"action {name} does not match cache action {cache['action']}")
        caches[name], hashes[name] = cache, digest
    return bundle, pairs_hash, caches, hashes


def _distinct_output(output, inputs):
    if Path(output).resolve() in {Path(path).resolve() for path in inputs}:
        raise ValueError(f"output would overwrite an input: {output}")


def _identities(caches):
    return {a: {key: cache["manifest"][key] for key in IDENTITY_FIELDS if key in cache["manifest"]}
            for a, cache in caches.items()}


def _positions(bundle):
    positions = defaultdict(list)
    for index, (query, _) in enumerate(bundle["pairs"]):
        positions[query].append(index)
    return positions


def _ranking(bundle, positions, cache):
    # Python's stable sort retains the original per-query candidate order on ties.
    order = sorted(positions, key=cache["scores"].__getitem__, reverse=True)
    return [{"page_id": bundle["pairs"][i][1], "score": cache["scores"][i]} for i in order]


def _metric_config(gain, k):
    positive_int(k, "k")
    if gain not in ("linear", "exponential"):
        raise ValueError("gain must be linear or exponential")


def _unit(bundle):
    return "mapped" if any(p != u for p, u in bundle.get("units", {}).items()) else "page"


def _incompatible_label_ids(bundle):
    if bundle["dataset"].strip().casefold() == "vimdoc" and "units" not in bundle:
        raise ValueError("ViMDoc requires explicit page-to-document units")
    if _unit(bundle) == "mapped":
        return (bundle["pages"].keys() | bundle["units"].keys()) - set(bundle["units"].values())
    return set(bundle["doc_ids"].values()) - bundle["pages"].keys()


def _labels(qrels, query, incompatible_ids):
    if not isinstance(qrels, dict) or not isinstance(qrels.get(query), dict):
        raise ValueError(f"missing or invalid qrels for query {query!r}")
    grades = {}
    for unit, value in qrels[query].items():
        if not text_id(unit):
            raise ValueError("qrels require nonempty label-unit IDs")
        if unit in incompatible_ids:
            raise ValueError(f"judgment {unit!r} for {query!r} is incompatible with the evaluation units")
        grade = number(value, f"qrels[{query!r}][{unit!r}]")
        if grade < 0:
            raise ValueError("qrels grades must be nonnegative")
        if grade:
            grades[unit] = grade
    return grades


def _metrics(ranking, units, grades, gain, k):
    # Deduplicate units before truncating, keeping each unit's highest-ranked page.
    ordered = list(dict.fromkeys(units.get(row["page_id"], row["page_id"]) for row in ranking))
    top = ordered[:k]
    if not grades:
        return dict.fromkeys(METRICS, 0.0)
    largest = max(grades.values())

    def weight(grade):
        if gain == "linear":
            return grade / largest
        # Scale all gains by the same positive constant to handle large grades.
        return 2.0 ** (grade - largest) * -math.expm1(-math.log(2) * grade)

    def dcg(values):
        return math.fsum(weight(v) / math.log2(i + 2) for i, v in enumerate(values))

    ideal = sorted(grades.values(), reverse=True)[:k]
    return {
        "ndcg": dcg(grades.get(u, 0) for u in top) / dcg(ideal),
        "recall": sum(u in grades for u in top) / len(grades),
        "mrr": next((1 / i for i, u in enumerate(top, 1) if u in grades), 0.0),
        "candidate_recall": sum(u in grades for u in ordered) / len(grades),
    }


def _clusters(bundle, positions, queries):
    """Join transitive query-family and document overlaps in the evaluated role."""
    parents = {q: q for q in queries}

    def root(q):
        while q != parents[q]:
            parents[q] = parents[parents[q]]
            q = parents[q]
        return q

    owners = {}
    for q in queries:
        keys = {("doc", bundle["doc_ids"][bundle["pairs"][i][1]]) for i in positions[q]}
        keys.add(("family", bundle["query_groups"][q]))
        for key in keys:
            other = owners.setdefault(key, q)
            parents[root(other)] = root(q)
    groups = defaultdict(list)
    for q in queries:
        groups[root(q)].append(q)
    clusters = {}
    for members in groups.values():
        clusters.update(dict.fromkeys(members, min(members)))
    return clusters


def _nonnegative(value, field):
    value = number(value, field)
    if value < 0:
        raise ValueError(f"{field} must be nonnegative")
    return value


def evaluate_run(pairs_path, qrels_path, action_paths, output_dir, *, run_id,
                 role="development", gain="linear", k=10, shared_ms=0.0, policy=None):
    """Write report.json for one frozen role. Cost is an offline replay per query."""
    _metric_config(gain, k)
    shared_ms = _nonnegative(shared_ms, "shared_ms")
    if role not in ROLES or not text_id(run_id):
        raise ValueError("evaluate_run requires a supported role and nonempty run_id")
    bundle, pairs_hash, caches, hashes = _inputs(pairs_path, action_paths)
    qrels, qrels_hash = _snapshot(qrels_path)
    output = Path(output_dir) / "report.json"
    _distinct_output(output, [pairs_path, qrels_path, *action_paths.values()])
    positions = _positions(bundle)
    queries = sorted(q for q, assigned in bundle["roles"].items() if assigned == role)
    if not queries:
        raise ValueError(f"no queries for role {role!r}")
    clusters = _clusters(bundle, positions, queries)
    router_hash = None
    if isinstance(policy, dict):
        from .routing import _verify_route
        _verify_route(policy, bundle, pairs_hash, caches, hashes, positions, gain, k)
        name, router_hash = "routed", policy["router_sha256"]
    else:
        name = "direct-S" if policy is None else policy
        if name not in FIXED_POLICIES:
            raise ValueError(f"unsupported policy {name!r}")
        required = {name[-1]} | ({"S"} if name.startswith("cascade") else set())
        if missing := required - caches.keys():
            raise ValueError(f"missing required action: {sorted(missing)}")

    rows = {}
    incompatible_ids = _incompatible_label_ids(bundle)
    for q in queries:
        if name == "routed":
            decision = policy["queries"][q]
            action, router_ms, ranking = decision["action"], decision["router_ms"], decision["ranking"]
        else:
            action, router_ms = name[-1], 0.0
            ranking = _ranking(bundle, positions[q], caches[action])
        charged = ["S", action] if action != "S" and name in ("routed", "cascade-T", "cascade-I") else [action]
        costs = {a: caches[a]["cost_ms"][q] for a in charged}
        # shared_ms is an explicitly supplied additive constant, not an observed timer.
        timing = "assumed" if shared_ms or any(caches[a]["manifest"]["timing_kind"] == "assumed"
                                              for a in charged) else "measured"
        rows[q] = {
            **_metrics(ranking, bundle.get("units", {}), _labels(qrels, q, incompatible_ids), gain, k),
            "query_group": bundle["query_groups"][q], "cluster": clusters[q], "action": action,
            "action_ms": costs, "router_ms": router_ms, "shared_ms": shared_ms,
            "cost_ms": math.fsum([*costs.values(), shared_ms, router_ms]), "timing_kind": timing,
        }
    contexts = {a: timing_context(cache["manifest"]) for a, cache in caches.items()}
    if name == "routed":
        contexts["router"] = timing_context({field: policy.get(f"router_{field}") for field in TIMING_FIELDS})
    report = {
        "timing_context": contexts,
        "schema_version": 1, "run_id": run_id, "policy": name, "protocol": {
            "dataset": bundle["dataset"], "synthetic": bundle.get("synthetic", False),
            "pairs_sha256": pairs_hash, "qrels_sha256": qrels_hash, "role": role,
            "unit": _unit(bundle), "gain": gain, "k": k, "shared_ms": shared_ms,
            "metric": METRIC_PROTOCOL,
        },
        "model_identities": _identities(caches), "action_sha256": hashes, "router_sha256": router_hash,
        "action_timing_kind": {a: cache["manifest"]["timing_kind"] for a, cache in caches.items()},
        "cost_scope": "offline_replay", "query_count": len(rows), "per_query": rows,
    }
    write_json(output, report)
    return report


def _paired_interval(groups, deltas, samples, seed):
    if len(groups) < 2:
        return None
    totals = [(math.fsum(deltas[q] for q in members), len(members)) for members in groups]
    rng, values = Random(seed), []
    for _ in range(samples):
        selected = rng.choices(totals, k=len(totals))
        values.append(math.fsum(total for total, _ in selected) / sum(n for _, n in selected))
    values.sort()
    # Empirical equal-tailed percentile interval (inverse empirical CDF).
    return [values[math.ceil(p*samples)-1] for p in (0.025, 0.975)]


def _charged_contexts(report):
    components = {action for row in report["per_query"].values() for action in row["action_ms"]}
    if report["policy"] == "routed":
        components.add("router")
    # Schema-1 reports predating timing provenance retain their quality measurements.
    contexts = report.get("timing_context", {})
    return {key: timing_context(contexts.get(key, {})) for key in sorted(components)}


def _cost_comparison(report, ref):
    if any(row["timing_kind"] == "assumed" for run in (report, ref) for row in run["per_query"].values()):
        return "incomparable: assumed cost"
    by_run = [_charged_contexts(run) for run in (report, ref)]
    unknown = {"unknown", "unspecified", "unavailable", "n/a", "none"}
    if any(value is None or value.strip().casefold() in unknown
           for components in by_run for context in components.values() for value in context.values()):
        return "incomparable: unknown context"
    # Compare scorer measurement boundaries across charged actions. The router has
    # its own decision timer, comparable to the corresponding timer in another route.
    for router in (False, True):
        contexts = [context for components in by_run for key, context in components.items()
                    if (key == "router") == router]
        if contexts and any(context != contexts[0] for context in contexts[1:]):
            return "incomparable: different contexts"
    return "comparable replay"


def _summary_row(report, ref, groups, samples, seed):
    rows = report["per_query"]
    delta = {q: rows[q]["ndcg"] - ref["per_query"][q]["ndcg"] for q in rows}
    counts = Counter(row["action"] for row in rows.values())
    return {
        "run_id": report["run_id"], "policy": report["policy"], "query_count": len(rows),
        **{m: fmean(row[m] for row in rows.values()) for m in METRICS},
        "delta_ndcg": fmean(delta.values()), "delta_ndcg_ci95": _paired_interval(groups, delta, samples, seed),
        "positive_harm": fmean(max(0.0, -v) for v in delta.values()),
        "cluster_count": len(groups),
        "interval_status": "estimable" if len(groups) > 1 else "uninformative (single cluster)",
        "student_coverage": counts["S"] / len(rows),
        "action_frequency": {a: counts[a]/len(rows) for a in ACTIONS},
        "cost_comparison_to_reference": _cost_comparison(report, ref),
        "timing_context": _charged_contexts(report),
        "mean_cost_ms": fmean(row["cost_ms"] for row in rows.values()),
        "timing_kind": "assumed" if any(r["timing_kind"] == "assumed" for r in rows.values()) else "measured",
        "model_identities": report["model_identities"],
    }


def _tables(output, rows):
    fields = list(rows[0])
    csv_text = io.StringIO(newline="")
    writer = csv.writer(csv_text)
    writer.writerow(fields)
    headings = "| " + " | ".join(fields) + " |"
    lines = ["# Paired evaluation", "", "Costs use offline replay. Positive harm is empirical.", "",
             headings, "| " + " | ".join("---" for _ in fields) + " |"]
    for row in rows:
        cells = [json.dumps(row[key], ensure_ascii=False, sort_keys=True) if isinstance(row[key], (dict, list))
                 else str(row[key]) if row[key] is not None else "" for key in fields]
        writer.writerow(cells)
        lines.append("| " + " | ".join(cell.replace("|", r"\|").replace("\n", " ") for cell in cells) + " |")
    atomic_write(output / "aggregate.csv", csv_text.getvalue().encode())
    atomic_write(output / "aggregate.md", ("\n".join(lines)+"\n").encode())


def _report_protocol(report):
    protocol = report.get("protocol")
    if not isinstance(protocol, dict) or not text_id(protocol.get("dataset")):
        raise ValueError("report requires dataset protocol")
    if (type(protocol.get("synthetic")) is not bool or protocol.get("role") not in ROLES
            or protocol.get("unit") not in ("page", "mapped") or protocol.get("metric") != METRIC_PROTOCOL
            or not all(_is_sha256(protocol.get(key)) for key in ("pairs_sha256", "qrels_sha256"))):
        raise ValueError("invalid evaluation protocol")
    _metric_config(protocol.get("gain"), protocol.get("k"))
    _nonnegative(protocol.get("shared_ms"), "protocol.shared_ms")
    return protocol


def _report_models(report, protocol):
    identities = report.get("model_identities")
    hashes, timings = report.get("action_sha256"), report.get("action_timing_kind")
    if (not isinstance(identities, dict) or not identities or identities.keys() - set(ACTIONS)
            or not isinstance(hashes, dict) or hashes.keys() != identities.keys()
            or not isinstance(timings, dict) or timings.keys() != identities.keys()):
        raise ValueError("inconsistent action identity, hash or timing coverage")
    if "timing_context" in report:
        contexts = report["timing_context"]
        components = set(identities) | ({"router"} if report["policy"] == "routed" else set())
        if not isinstance(contexts, dict) or contexts.keys() != components:
            raise ValueError("invalid timing context coverage")
        for context in contexts.values():
            if not isinstance(context, dict):
                raise ValueError("invalid timing context")
            timing_context(context)
    for a, identity in identities.items():
        if (not isinstance(identity, dict) or identity.get("synthetic") is not protocol["synthetic"]
                or not all(text_id(identity.get(key)) for key in ("model_id", "revision"))
                or not _is_sha256(hashes[a]) or timings[a] not in ("measured", "assumed")):
            raise ValueError(f"invalid action metadata for {a}")
        if identity.get("backend") == "external" and not (
                _is_checkpoint_revision(identity["revision"]) and _is_sha256(identity.get("scoring_spec_sha256"))):
            raise ValueError(f"unbound external scorer identity for {a}")


def _report_query(q, row, rows, report, protocol):
    if (not text_id(q) or not isinstance(row, dict) or not text_id(row.get("query_group"))
            or not text_id(row.get("cluster")) or row["cluster"] not in rows):
        raise ValueError(f"invalid group or cluster for query {q!r}")
    for metric in METRICS:
        if not 0 <= number(row.get(metric), metric) <= 1:
            raise ValueError(f"out-of-range {metric} for {q!r}")
    policy, action = report["policy"], row.get("action")
    if action not in ACTIONS or action not in report["model_identities"] or (
            policy != "routed" and action != policy[-1]):
        raise ValueError(f"inconsistent action for {q!r}")
    charged = {action}
    if policy == "routed" or policy.startswith("cascade"):
        charged.add("S")
    action_ms = row.get("action_ms")
    if not isinstance(action_ms, dict) or action_ms.keys() != charged or charged - report["action_timing_kind"].keys():
        raise ValueError(f"missing or unexpected action costs for {q!r}")
    costs = [_nonnegative(value, "action_ms") for value in action_ms.values()]
    router_ms = _nonnegative(row.get("router_ms"), "router_ms")
    shared_ms = _nonnegative(row.get("shared_ms"), "shared_ms")
    if (shared_ms != protocol["shared_ms"] or (policy != "routed" and router_ms != 0)
            or _nonnegative(row.get("cost_ms"), "cost_ms") != math.fsum(costs + [shared_ms, router_ms])):
        raise ValueError(f"inconsistent replay cost for {q!r}")
    assumed = shared_ms > 0 or any(report["action_timing_kind"][a] == "assumed" for a in charged)
    if row.get("timing_kind") != ("assumed" if assumed else "measured"):
        raise ValueError(f"inconsistent timing_kind for {q!r}")


def _validate_report(report):
    if (not isinstance(report, dict) or type(report.get("schema_version")) is not int
            or report["schema_version"] != 1 or not text_id(report.get("run_id"))
            or report.get("cost_scope") != "offline_replay"):
        raise ValueError("invalid evaluation report schema")
    policy = report.get("policy")
    if policy not in (*FIXED_POLICIES, "routed") or "router_sha256" not in report:
        raise ValueError("invalid report policy")
    if (policy == "routed" and not _is_sha256(report["router_sha256"])) or (
            policy != "routed" and report["router_sha256"] is not None):
        raise ValueError("inconsistent router identity")
    protocol = _report_protocol(report)
    _report_models(report, protocol)
    if policy == "routed" and not {"S", "T"} <= report["model_identities"].keys():
        raise ValueError("routed evaluation requires student and teacher identities")
    rows = report.get("per_query")
    if not isinstance(rows, dict) or not rows:
        raise ValueError("report requires per-query results")
    # Earlier schema-1 reports encoded their count through the per_query mapping.
    count = report.get("query_count", len(rows))
    if type(count) is not int or count != len(rows):
        raise ValueError("query_count does not match per_query")
    for q, row in rows.items():
        _report_query(q, row, rows, report, protocol)
    for q, row in rows.items():
        representative = row["cluster"]
        if rows[representative]["cluster"] != representative or representative > q:
            raise ValueError(f"inconsistent cluster membership for {q!r}")


def aggregate_reports(report_paths, output_dir, *, reference, bootstrap_samples=1000, seed=42,
                      comparison="routing"):
    """Aggregate compatible replays and bootstrap paired nDCG differences by component."""
    positive_int(bootstrap_samples, "bootstrap_samples")
    if type(seed) is not int or comparison not in ("routing", "training"):
        raise ValueError("expected integer seed and comparison routing or training")
    paths = list(report_paths)
    output = Path(output_dir)
    for ext in ("json", "csv", "md"):
        _distinct_output(output / f"aggregate.{ext}", paths)
    reports, hashes = {}, {}
    for path in paths:
        report, digest = _snapshot(path)
        _validate_report(report)
        name = report["run_id"]
        if name in reports:
            raise ValueError(f"duplicate run_id {name!r}")
        reports[name], hashes[name] = report, digest
    if reference not in reports:
        raise ValueError(f"reference {reference!r} missing")
    ref = reports[reference]
    groups = defaultdict(list)
    for q, row in sorted(ref["per_query"].items()):
        groups[row["cluster"]].append(q)
    if not groups:
        raise ValueError("empty query set")
    for report in reports.values():
        if report["protocol"] != ref["protocol"] or report["per_query"].keys() != ref["per_query"].keys():
            raise ValueError("reports differ in protocol, hashes or query set")
        for q, row in report["per_query"].items():
            if any(row[key] != ref["per_query"][q][key] for key in ("query_group", "cluster")):
                raise ValueError(f"query grouping mismatch for {q}")
        if comparison == "training" and report["policy"] != "direct-S":
            raise ValueError("training comparison requires direct-S policies")
        if comparison == "routing" and report["model_identities"].get("S") != ref["model_identities"].get("S"):
            raise ValueError("incompatible student identity for routing comparison")
    result = {
        "schema_version": 1, "comparison": comparison, "reference": reference, "protocol": ref["protocol"],
        "report_sha256": hashes, "cost_scope": "offline_replay", "harm_scope": "empirical",
        "bootstrap": {"method": "paired_component_percentile", "cluster_count": len(groups),
                      "informative": len(groups) > 1, "samples": bootstrap_samples, "seed": seed},
        "rows": [_summary_row(r, ref, list(groups.values()), bootstrap_samples, seed) for r in reports.values()],
    }
    encoded = encode_json(result)
    _tables(output, result["rows"])
    atomic_write(output / "aggregate.json", encoded)
    return result
