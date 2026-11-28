"""Load an owner's validated demo protocol and run the shared offline smoke workflow."""

import argparse
from pathlib import Path

from qpaf.jev.contracts import read_json, text_id

from .cli import DEMO_DEFAULTS, ROOT, run_demo


def main(owner, argv=None):
    parser = argparse.ArgumentParser(description=f"{owner.capitalize()} adaptive study synthetic demo")
    parser.add_argument("--config", type=Path, default=ROOT / f"configs/adaptive/{owner}.json",
                        help="owner JSON with demo protocol and output root")
    parser.add_argument("--out", type=Path, help="new output directory, overriding the configured default root")
    args = parser.parse_args(argv)
    try:
        config = read_json(args.config)
        if not isinstance(config, dict):
            raise ValueError("owner config must be a JSON object")
        required = set(DEMO_DEFAULTS) | {"owner", "output_root"}
        missing, unknown = required - config.keys(), config.keys() - required
        if missing or unknown:
            raise ValueError(f"owner config missing fields {sorted(missing)}, unknown fields {sorted(unknown)}")
        if config["owner"] != owner or not text_id(config["output_root"]):
            raise ValueError(f"owner config requires owner={owner!r} and a nonempty output_root")
        output = run_demo(config, args.out, output_root=ROOT / config["output_root"])
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(output)
    return 0
