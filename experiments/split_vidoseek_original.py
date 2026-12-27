"""Original ViDoSeek split (70/15/15 by query ID)."""

import argparse
import hashlib
import json
from pathlib import Path


def create_deterministic_splits(query_ids: list[str], seed: int = 2026) -> dict[str, list[str]]:
    """Reproduce the original split without using document IDs or relevance labels."""
    if any(not isinstance(qid, str) or not qid or qid != qid.strip() or "\n" in qid
           or "\r" in qid for qid in query_ids):
        raise ValueError("Query IDs must be nonempty single-line strings")
    if len(set(query_ids)) != len(query_ids):
        raise ValueError("Duplicate query IDs")

    def split_key(qid: str) -> tuple[bytes, str]:
        token = f"vidoseek_v1:{seed}:{qid}".encode("utf-8")
        return hashlib.sha256(token).digest(), qid

    ranked = sorted(query_ids, key=split_key)
    train_end = round(0.70 * len(ranked))
    val_end = train_end + round(0.15 * len(ranked))
    return {
        "train": sorted(ranked[:train_end]),
        "val": sorted(ranked[train_end:val_end]),
        "test": sorted(ranked[val_end:]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vidoseek_json", type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    data = json.loads(args.vidoseek_json.read_text(encoding="utf-8"))
    query_ids = [item["uid"] for item in data["examples"]]
    splits = create_deterministic_splits(query_ids, seed=args.seed)
    print(json.dumps(splits, indent=2))


if __name__ == "__main__":
    main()
