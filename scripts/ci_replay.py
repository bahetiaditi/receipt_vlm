"""Replay test (C28; runs in CI on every push, no GPU, no data download).

    python scripts/ci_replay.py            # compare with results/golden/replay_expected.json
    python scripts/ci_replay.py --write    # (re)write the expected file; only on purpose

The served model's committed outputs on the 50 golden receipts go through the decoder,
the C17 checks (with their committed settings) and the scorer, as the API does
(rvlm.eval.golden). Any change in status, review reasons, true/false positives or exact
matches fails, and the differences are printed receipt by receipt.
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    from rvlm.config import load_config
    from rvlm.eval import golden
    from rvlm.validate.layer import Settings

    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config()
    root = cfg.resolve(".")
    settings = Settings.load(cfg.resolve(cfg.rules.settings_file))
    expected_file = root / golden.GOLDEN_DIR / "replay_expected.json"
    if not (root / golden.GOLDEN_DIR / "labels.jsonl").exists():
        print(f"{golden.GOLDEN_DIR}/labels.jsonl missing: scripts/smoke_c28.py local writes it")
        return 1
    got = golden.replay(root, settings, cfg.eval.item_match_min_name_sim)
    print(f"replay: {got['n']} golden receipts, F1 {got['f1']}, exact {got['exact']}, "
          f"statuses {got['statuses']}")  # fmt: skip
    if args.write:
        expected_file.write_text(json.dumps(got, indent=1) + "\n")
        print(f"wrote {expected_file}")
        return 0
    if not expected_file.exists():
        print(f"{expected_file} missing: run with --write once, on purpose")
        return 1
    diff = golden.diff_replay(json.loads(expected_file.read_text()), got)
    if diff:
        print(f"REPLAY FAILED: {len(diff)} differences from {expected_file.name}")
        for line in diff[:40]:
            print("  " + line)
        return 1
    print("REPLAY OK: identical to the committed expectation")
    return 0


if __name__ == "__main__":
    sys.exit(main())
