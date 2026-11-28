"""Run each owner demo from a clean tracked-file export without site packages."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import mkdtemp


ROOT = Path(__file__).resolve().parents[5]
EVIDENCE = Path(__file__).resolve().parent
BRANCHES = {
    "phat": "research/adaptive-phat-data",
    "thanh": "research/adaptive-thanh-evaluation",
    "khuong": "research/adaptive-khuong-training-routing",
}


def run(args, cwd, env=None):
    result = subprocess.run(args, cwd=cwd, env=env, capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=120)
    if result.returncode:
        raise RuntimeError(f"{args}: exit {result.returncode}\n{result.stdout}\n{result.stderr}")
    return result.stdout


records = []
for owner, branch in BRANCHES.items():
    commit = run(["git", "rev-parse", branch], ROOT).strip()
    export = Path(mkdtemp(prefix=f"adaptive-clean-{owner}-"))
    archive = export / "source.tar"
    run(["git", "archive", "--format=tar", "--output", str(archive), commit,
         "src", "scripts", "configs/adaptive", "requirements/adaptive-models.txt"], ROOT)
    with tarfile.open(archive) as stream:
        stream.extractall(export, filter="data")
    out = export / "synthetic-run"
    command = [sys.executable, "-S", f"scripts/run_adaptive_{owner}.py", "--out", str(out)]
    env = {**os.environ, "PYTHONPATH": str(export / "src"), "PYTHONUTF8": "1"}
    help_command = [sys.executable, "-S", f"scripts/run_adaptive_{owner}.py", "--help"]
    run(help_command, export, env)
    stdout = run(command, export, env)
    pairs = json.loads((out / "pairs.json").read_text(encoding="utf-8"))
    digest = sha256((out / "pairs.json").read_bytes()).hexdigest()
    if set(pairs["roles"].values()) != {"train", "development", "calibration", "test"}:
        raise ValueError(f"{owner}: missing demo roles")
    for action in ("S", "T", "I"):
        cache = json.loads((out / f"{action}.json").read_text(encoding="utf-8"))
        if cache["pairs_sha256"] != digest or cache["manifest"]["synthetic"] is not True:
            raise ValueError(f"{owner}: invalid {action} provenance")
    routes = json.loads((out / "route.json").read_text(encoding="utf-8"))["queries"]
    chosen = {row["action"] for row in routes.values()}
    aggregate = json.loads((out / "aggregate/aggregate.json").read_text(encoding="utf-8"))
    if not {"S", "I"}.issubset(chosen) or len(aggregate["rows"]) != 6:
        raise ValueError(f"{owner}: incomplete three-action demo")
    records.append({"owner": owner, "branch": branch, "commit": commit,
                    "archive_sha256": sha256(archive.read_bytes()).hexdigest(),
                    "export": str(export), "command": command, "exit_code": 0,
                    "site_packages_disabled": True, "synthetic": True,
                    "policies": len(aggregate["rows"]), "selected_actions": sorted(chosen),
                    "stdout": stdout})
(EVIDENCE / "clean-exports.json").write_text(
    json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"exports": len(records), "passed": True, "site_packages_disabled": True}))
