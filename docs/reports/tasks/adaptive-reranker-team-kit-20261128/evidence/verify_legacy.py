"""Compare existing-suite errors against the recorded pre-implementation baseline."""
import json
from pathlib import Path
import re
import unittest


EVIDENCE = Path(__file__).resolve().parent


def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item


suite = unittest.TestSuite(test for test in flatten(unittest.defaultTestLoader.discover("tests"))
                           if "test_adaptive" not in test.id())
result = unittest.TextTestRunner(verbosity=2).run(suite)
raw = (EVIDENCE / "baseline-repo.log").read_bytes()
baseline = raw.decode("utf-16" if raw.startswith(b"\xff\xfe") else "utf-8-sig")
baseline_ids = set()
for match in re.finditer(r"^ERROR: (.*?)\n-{20,}", baseline, flags=re.M | re.S):
    label = " ".join(match.group(1).split())
    identity = re.search(r"\(([^()]*)\)\s*$", label)
    if identity:
        baseline_ids.add(identity.group(1))
current_ids = {test.id() for test, _ in result.errors}
summary = {
    "tests": result.testsRun,
    "errors": sorted(current_ids),
    "failures": [test.id() for test, _ in result.failures],
    "skips": [{"id": test.id(), "reason": reason} for test, reason in result.skipped],
    "baseline_error_count": len(baseline_ids),
    "new_errors": sorted(current_ids - baseline_ids),
    "resolved_errors": sorted(baseline_ids - current_ids),
}
(EVIDENCE / "legacy-comparison.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({key: value for key, value in summary.items() if key not in ("errors", "skips")}, indent=2))
raise SystemExit(bool(summary["new_errors"] or summary["failures"] or len(baseline_ids) != 49))
