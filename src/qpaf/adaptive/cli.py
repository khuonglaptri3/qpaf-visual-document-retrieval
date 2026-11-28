"""Command-line tools for preparing, training, and replaying adaptive rerankers."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp

from qpaf.jev.contracts import decode_json, number, positive_int, read_json, write_json

from .contracts import ACTIONS, ROLES, validate_action
from .data import STRATEGIES, demo_bundle, prepare, training_groups
from .evaluation import FIXED_POLICIES, aggregate_reports, evaluate_run
from .routing import fit_router, route
from .scoring import import_action, score_action
from .training import train_encoder


ROOT = Path(__file__).resolve().parents[3]
TASKS = ROOT / "docs/reports/tasks"
DEMO_OUTPUT_ROOT = TASKS / "adaptive-reranker-team-kit-20261128/evidence/runs"
DEMO_DEFAULTS = {
    "role": "development", "gain": "linear", "k": 4, "seed": 42,
    "ridge": 1.0, "eta": 0.0, "include_image": True,
}
GAINS = ("linear", "exponential")


def _export_groups(pairs, qrels, teacher, out, *, size, strategy, seed):
    if out.resolve() in {path.resolve() for path in (pairs, qrels, teacher)}:
        raise ValueError("training group output must differ from input files")
    pair_bytes = pairs.read_bytes()
    teacher_bytes = teacher.read_bytes()
    bundle = decode_json(pair_bytes, pairs)
    cache = decode_json(teacher_bytes, teacher)
    validate_action(cache, bundle, sha256(pair_bytes).hexdigest())
    groups = training_groups(bundle, read_json(qrels), cache, size=size, strategy=strategy, seed=seed)
    groups["teacher_cache_sha256"] = sha256(teacher_bytes).hexdigest()
    groups["size"] = size
    groups["seed"] = seed
    write_json(out, groups)
    return out


def _prepare(args):
    prepare(args.pairs, args.documents, args.groups, args.roles, args.out)
    return args.out / "pairs.json"


def _export_train(args):
    return _export_groups(args.pairs, args.qrels, args.teacher, args.out,
                          size=args.size, strategy=args.strategy, seed=args.seed)


def _train(args):
    train_encoder(
        args.groups, args.model, args.out, revision=args.revision, epochs=args.epochs,
        learning_rate=args.learning_rate, temperature=args.temperature, pair_weight=args.pair_weight,
        seed=args.seed, max_length=args.max_length, device=args.device, objective=args.objective,
    )
    return args.out


def _score(args):
    score_action(args.pairs, args.out, action=args.action, backend=args.backend,
                 model_path=args.model, revision=args.revision, device=args.device, max_length=args.max_length)
    return args.out


def _import_action(args):
    import_action(args.pairs, args.raw, args.out, scoring_spec_path=args.scoring_spec, action=args.action, model_id=args.model_id,
                  revision=args.revision, timing_kind=args.timing_kind)
    return args.out


def _actions(args):
    paths = {"S": args.student, "T": args.teacher, "I": args.image}
    return {action: path for action, path in paths.items() if path is not None}


def _evaluate(args):
    policy = args.policy
    if args.route is not None:
        if (args.out / "report.json").resolve() == args.route.resolve():
            raise ValueError("report output must differ from route input")
        policy = read_json(args.route)
        if not isinstance(policy, dict):
            raise ValueError("route input must be a JSON object")
    evaluate_run(args.pairs, args.qrels, _actions(args), args.out, run_id=args.run_id,
                 role=args.role, gain=args.gain, k=args.k, shared_ms=args.shared_ms, policy=policy)
    return args.out / "report.json"


def _fit(args):
    fit_router(args.pairs, args.qrels, _actions(args), args.out, gain=args.gain, k=args.k,
               ridge=args.ridge, eta=args.eta)
    return args.out


def _route(args):
    route(args.pairs, _actions(args), args.router, args.out)
    return args.out


def _aggregate(args):
    aggregate_reports(args.reports, args.out, reference=args.reference, comparison=args.comparison,
                      bootstrap_samples=args.bootstrap_samples, seed=args.seed)
    return args.out / "aggregate.json"


def _demo_import_image(pairs, output):
    spec_file = output / "image-scoring-spec.json"
    write_json(spec_file, {
        "synthetic": True, "scorer": "hand-authored scores", "prompt": None,
        "render": "1-pixel PPM fixture", "preprocessing": None, "readout": "assumed ranking score",
    })
    pairs_bytes = pairs.read_bytes()
    bundle = decode_json(pairs_bytes, pairs)
    frozen = {
        "pairs_sha256": sha256(pairs_bytes).hexdigest(),
        "scoring_spec_sha256": sha256(spec_file.read_bytes()).hexdigest(),
    }
    images = output / "images"
    images.mkdir()
    digests = {}
    for page in bundle["pages"]:
        image = b"P6\n1 1\n255\n" + sha256(page.encode()).digest()[:3]
        (images / f"{page}.ppm").write_bytes(image)
        digests[page] = sha256(image).hexdigest()
    scores = [0.2, 0.3, 0.95, 0.1] * len(bundle["queries"])
    raw = output / "I-raw.json"
    write_json(raw, {
        **frozen,
        "scores": [[*pair, score] for pair, score in zip(bundle["pairs"], scores, strict=True)],
        "cost_ms": dict.fromkeys(bundle["queries"], 25.0),
        "images_sha256": digests,
    })
    cache = output / "I.json"
    import_action(pairs, raw, cache, scoring_spec_path=spec_file, action="I", model_id="synthetic-demo-I",
                  revision=sha256(b"adaptive synthetic image score fixture v1").hexdigest(), timing_kind="assumed")
    return cache


def run_demo(config, output=None, *, output_root=DEMO_OUTPUT_ROOT):
    """Replay a synthetic pool with assumed caches and the production router/evaluator."""
    if type(config["include_image"]) is not bool:
        raise ValueError("include_image: expected true or false")
    role, gain, k = config["role"], config["gain"], config["k"]
    if role not in ROLES or gain not in GAINS:
        raise ValueError("demo requires a supported role and gain")
    positive_int(k, "k")
    if type(config["seed"]) is not int:
        raise ValueError("seed: expected an integer")
    if number(config["ridge"], "ridge") <= 0 or number(config["eta"], "eta") < 0:
        raise ValueError("demo ridge must be positive and eta must be nonnegative")
    if output is None:
        output_root.mkdir(parents=True, exist_ok=True)
        output = Path(mkdtemp(prefix="demo-", dir=output_root))
    else:
        output = output.resolve()
        output.mkdir(parents=True, exist_ok=False)

    bundle, labels = demo_bundle()
    pairs, qrels = output / "pairs.json", output / "qrels.json"
    write_json(pairs, bundle)
    write_json(qrels, labels)
    digest = sha256(pairs.read_bytes()).hexdigest()
    action_paths = {}
    for action, scores, cost in (
        ("S", bundle["base_scores"], 2.0),
        ("T", [0.8, 0.3, 0.7, 0.1] * len(bundle["queries"]), 8.0),
    ):
        path = output / f"{action}.json"
        cache = {
            "schema_version": 1, "action": action, "pairs_sha256": digest,
            "scores": scores, "cost_ms": dict.fromkeys(bundle["queries"], cost),
            "manifest": {
                "model_id": f"synthetic-demo-{action}", "revision": "fixture-v1",
                "backend": "synthetic_fixture", "synthetic": True, "timing_kind": "assumed",
            },
        }
        validate_action(cache, bundle, digest)
        write_json(path, cache)
        action_paths[action] = path

    _export_groups(pairs, qrels, action_paths["T"], output / "training-groups.json",
                   size=3, strategy="sibling", seed=config["seed"])
    policies = ["direct-S", "direct-T", "cascade-T"]
    if config["include_image"]:
        action_paths["I"] = _demo_import_image(pairs, output)
        policies.extend(("direct-I", "cascade-I"))
    router_file, route_file = output / "router.json", output / "route.json"
    fit_router(pairs, qrels, action_paths, router_file, gain=gain, k=k, ridge=config["ridge"], eta=config["eta"])
    decisions = route(pairs, action_paths, router_file, route_file)
    reports = []
    for run_id in (*policies, "routed"):
        report_dir = output / "reports" / run_id
        evaluate_run(pairs, qrels, action_paths, report_dir, run_id=run_id, role=role, gain=gain, k=k,
                     policy=decisions if run_id == "routed" else run_id)
        reports.append(report_dir / "report.json")
    aggregate_reports(reports, output / "aggregate", reference="direct-S", seed=config["seed"])
    write_json(output / "config.json", config)
    return output


def _demo(args):
    config = {name: getattr(args, name) for name in DEMO_DEFAULTS}
    return run_demo(config, args.out)


def _path_arguments(parser, *names):
    for name in names:
        parser.add_argument(f"--{name}", type=Path, required=True)


def _action_arguments(parser, *, required=False):
    parser.add_argument("--student", type=Path, required=required, help="action S cache")
    parser.add_argument("--teacher", type=Path, required=required, help="action T cache")
    parser.add_argument("--image", type=Path, help="optional action I cache")


def _metric_arguments(parser, *, k=10):
    parser.add_argument("--gain", choices=GAINS, default="linear")
    parser.add_argument("--k", type=int, default=k, help="ranking cutoff")


def _router_arguments(parser):
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--eta", type=float, default=0.0, help="cost penalty in nDCG units per millisecond")


def _model_arguments(parser, *, required=False):
    parser.add_argument("--model", required=required, help="local full checkpoint or pinned HF model ID")
    parser.add_argument("--revision", help="full Hugging Face commit SHA or local checkpoint digest")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-length", type=int, default=512)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)

    def add(name, handler, help_text):
        sub = commands.add_parser(name, help=help_text, description=help_text)
        sub.set_defaults(handler=handler)
        return sub

    sub = add("prepare", _prepare, "Join and validate pair/document/group/role files")
    _path_arguments(sub, "pairs", "documents", "groups", "roles", "out")

    sub = add("export-train", _export_train, "Export train-only groups from a byte-bound teacher cache")
    _path_arguments(sub, "pairs", "qrels", "teacher", "out")
    sub.add_argument("--strategy", choices=STRATEGIES, default="sibling")
    sub.add_argument("--size", type=int, default=20)
    sub.add_argument("--seed", type=int, default=42)

    sub = add("train", _train, "Fine-tune and save a full sequence-classification checkpoint")
    _path_arguments(sub, "groups", "out")
    _model_arguments(sub, required=True)
    sub.add_argument("--objective", choices=("gold", "kd"), default="kd")
    sub.add_argument("--epochs", type=int, default=1)
    sub.add_argument("--learning-rate", type=float, default=2e-5)
    sub.add_argument("--temperature", type=float, default=1.0)
    sub.add_argument("--pair-weight", type=float, default=0.0)
    sub.add_argument("--seed", type=int, default=42)

    sub = add("score", _score, "Score a student or text teacher and measure per-query cost")
    _path_arguments(sub, "pairs", "out")
    _model_arguments(sub)
    sub.add_argument("--action", choices=("S", "T"), required=True)
    sub.add_argument("--backend", choices=("encoder", "bge", "qwen"), required=True)

    sub = add("import-action", _import_action, "Bind complete external scorer results to a pair pool")
    _path_arguments(sub, "pairs", "raw", "scoring-spec", "out")
    sub.add_argument("--action", choices=ACTIONS, required=True)
    sub.add_argument("--model-id", required=True)
    sub.add_argument("--revision", required=True)
    sub.add_argument("--timing-kind", choices=("measured", "assumed"), required=True)

    sub = add("evaluate", _evaluate, "Replay one role and write a per-query report")
    _path_arguments(sub, "pairs", "qrels", "out")
    _action_arguments(sub)
    _metric_arguments(sub)
    sub.add_argument("--role", choices=ROLES, default="development")
    sub.add_argument("--run-id", required=True)
    sub.add_argument("--shared-ms", type=float, default=0.0, help="optional assumed shared per-query cost")
    policy = sub.add_mutually_exclusive_group()
    policy.add_argument("--policy", choices=FIXED_POLICIES, help="fixed policy (default: direct-S)")
    policy.add_argument("--route", type=Path, help="replay a route.json artifact")

    sub = add("fit-router", _fit, "Fit an expected-gain router from train-role outcomes")
    _path_arguments(sub, "pairs", "qrels", "out")
    _action_arguments(sub, required=True)
    _metric_arguments(sub)
    _router_arguments(sub)

    sub = add("route", _route, "Route query outcomes to full rankings from bound action caches")
    _path_arguments(sub, "pairs", "router", "out")
    _action_arguments(sub, required=True)

    sub = add("aggregate", _aggregate, "Compare compatible reports with paired component bootstrap")
    sub.add_argument("--reports", type=Path, nargs="+", required=True)
    _path_arguments(sub, "out")
    sub.add_argument("--reference", required=True, help="run_id of the comparison baseline")
    sub.add_argument("--comparison", choices=("routing", "training"), default="routing")
    sub.add_argument("--bootstrap-samples", type=int, default=1000)
    sub.add_argument("--seed", type=int, default=42)

    sub = add("demo", _demo, "Run a download-free synthetic study with assumed action caches")
    sub.add_argument("--out", type=Path, help="new output directory (default: a unique task evidence run)")
    _metric_arguments(sub, k=DEMO_DEFAULTS["k"])
    _router_arguments(sub)
    sub.add_argument("--role", choices=ROLES, default=DEMO_DEFAULTS["role"])
    sub.add_argument("--seed", type=int, default=DEMO_DEFAULTS["seed"])
    sub.add_argument("--text-only", dest="include_image", action="store_false",
                     help="demo with S/T only")
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        output = args.handler(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
