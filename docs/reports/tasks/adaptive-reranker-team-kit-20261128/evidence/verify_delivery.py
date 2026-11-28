"""Check task layout, local Markdown links, and content hashes at handoff."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[5]
TASKS = ROOT / "docs/reports/tasks"
NAMES = ["adaptive-reranker-team-kit-20261128"] + [
    f"adaptive-{owner}-handoff-20261128" for owner in ("phat", "thanh", "khuong")
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-hashes", action="store_true")
    parser.add_argument("--tracked-links", action="store_true")
    options = parser.parse_args()
    errors, files = [], set()
    tracked = set()
    if options.tracked_links:
        listing = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True,
                                 capture_output=True).stdout.decode("utf-8")
        tracked = {name.replace("\\", "/") for name in listing.split("\0") if name}
    for name in NAMES:
        task = TASKS / name
        actual = {p.name for p in task.iterdir()} if task.is_dir() else set()
        if actual != {"README.md", "evidence", "superpowers"}:
            errors.append(f"{name}: invalid root layout {sorted(actual)}")
        planning = task / "superpowers"
        actual = {p.name for p in planning.iterdir()} if planning.is_dir() else set()
        if actual != {"spec.md", "plan.md"}:
            errors.append(f"{name}: invalid planning layout {sorted(actual)}")
        files.update(p for p in task.rglob("*") if p.is_file() and p.suffix != ".diff")
    for path in sorted(files):
        if path.suffix != ".md":
            continue
        content = path.read_text(encoding="utf-8-sig")
        for target in re.findall(r"\[[^\]]*\]\(([^\n)]+)\)", content):
            target = target.strip().strip("<>").split("#", 1)[0]
            if not target or re.match(r"^[a-z]+://|^mailto:", target, flags=re.I):
                continue
            destination = (path.parent / target).resolve()
            if not destination.exists():
                errors.append(f"{path.relative_to(ROOT)}: missing link {target}")
            elif options.tracked_links:
                try:
                    name = destination.relative_to(ROOT).as_posix()
                except ValueError:
                    errors.append(f"{path.relative_to(ROOT)}: nonportable link {target}")
                    continue
                if name not in tracked and not (destination.is_dir() and any(
                        entry.startswith(name + "/") for entry in tracked)):
                    errors.append(f"{path.relative_to(ROOT)}: untracked link {target}")
    for pattern in ("src/qpaf/adaptive/*.py", "tests/test_adaptive*.py",
                    "scripts/*adaptive*.py", "configs/adaptive/*.json",
                    "requirements/adaptive-models.txt", ".gitattributes", "docs/README.md"):
        files.update(ROOT.glob(pattern))
    manifest = Path(__file__).with_name("sha256.json")
    files.discard(manifest)
    files.discard(Path(__file__).with_name("delivery-verification.json"))
    hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p.read_bytes()).hexdigest()
              for p in sorted(files) if "__pycache__" not in p.parts}
    if options.tracked_links:
        errors.extend(f"untracked delivery artifact: {name}" for name in hashes if name not in tracked)
    if options.write_hashes and not errors:
        manifest.write_text(json.dumps(hashes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif manifest.exists():
        recorded = json.loads(manifest.read_text(encoding="utf-8"))
        for name, digest in recorded.items():
            path = ROOT / name
            if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
                errors.append(f"hash mismatch: {name}")
    print(json.dumps({"files": len(hashes), "errors": errors}, ensure_ascii=False, indent=2))
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
