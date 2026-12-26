"""The golden set, the replay test and the accuracy gate (C28; REFERENCE 8.6).

Golden set: 50 CORD validation receipts, drawn once with a fixed seed. Their labels are
committed in results/golden (CORD v2 is CC BY 4.0), so CI can score without downloading
the dataset. Validation only: the test set was used once (C19).

Replay test: the served model's committed outputs on those receipts (vLLM, merged model,
R4, free decoding: results/c16) go through the decoder, the C17 checks and the scorer,
exactly as the API does. The result must equal results/golden/replay_expected.json, so a
change to parsing, rules or scoring that alters any receipt fails CI without a GPU.

Accuracy gate: a model behind an endpoint (or a predictions file) is scored on the golden
set; a release is blocked if its F1 falls more than GATE_MAX_DROP_POINTS below the last
release recorded in results/releases.json.
"""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime
from pathlib import Path

GOLDEN_N, GOLDEN_SEED = 50, 0
GATE_MAX_DROP_POINTS = 1.0
SERVED_PREDS = Path("results/c16/preds_f_json_free_r4.jsonl")  # served condition, validation
GOLDEN_DIR = Path("results/golden")
RELEASES = Path("results/releases.json")
LICENCE = """\
# Golden set

50 receipts from the CORD v2 validation split ({revision}), drawn with
`random.Random({seed}).sample(sorted(validation ids), {n})` (rvlm.eval.golden.select_ids).
`labels.jsonl` holds their labels in the project's canonical form.

CORD v2 is released by Clova AI under CC BY 4.0: https://github.com/clovaai/cord
(Park et al., "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing", 2019).
The labels here are converted (canonical field order, list fixes; see rvlm.data.schema).
"""


def select_ids(val_ids: list[str], n: int = GOLDEN_N, seed: int = GOLDEN_SEED) -> list[str]:
    return sorted(random.Random(seed).sample(sorted(val_ids), n))


def save_golden(out: Path, records: list, revision: str | None) -> list[str]:
    """records: CORD validation records (receipt_id, label)."""
    by_id = {r.receipt_id: r for r in records}
    ids = select_ids(list(by_id))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "labels.jsonl").open("w") as f:
        for rid in ids:
            f.write(json.dumps({"id": rid, "label": by_id[rid].label}) + "\n")
    (out / "README.md").write_text(LICENCE.format(revision=revision or "revision not pinned",
                                                  seed=GOLDEN_SEED, n=GOLDEN_N))  # fmt: skip
    return ids


def load_golden(golden_dir: Path) -> dict[str, dict]:
    rows = [json.loads(x) for x in (golden_dir / "labels.jsonl").read_text().splitlines() if x]
    return {r["id"]: r["label"] for r in rows}


def status_of(receipt: dict | None, settings) -> tuple[str, list[str]]:
    """The API's status for one decoded receipt (rvlm.serving.app.Service.extract)."""
    from rvlm.validate.layer import route, run_checks

    if receipt is None:
        return "failed", ["parse"]
    decision, reasons = route(run_checks(receipt, settings.tolerances), settings.active)
    return ("accepted" if decision == "auto" else "needs_review"), reasons


def evaluate(receipts: dict[str, dict | None], labels: dict[str, dict], settings,
             min_sim: float) -> dict:  # fmt: skip
    """Score and route predicted receipts (None = no answer or unparseable)."""
    from rvlm.eval.score import score_receipt
    from rvlm.eval.stats import micro_f1

    rows = []
    for rid in sorted(labels):
        receipt = receipts.get(rid)
        s = score_receipt(receipt, labels[rid], min_sim)
        status, reasons = status_of(receipt, settings)
        rows.append({"id": rid, "status": status, "reasons": reasons, "tp": s.counts.tp,
                     "fp": s.counts.fp, "fn": s.counts.fn, "exact": s.exact})  # fmt: skip
    statuses: dict[str, int] = {}
    for r in rows:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    return {"n": len(rows), "f1": round(micro_f1(rows), 4),
            "exact": round(sum(r["exact"] for r in rows) / len(rows), 4),
            "statuses": dict(sorted(statuses.items())), "rows": rows}  # fmt: skip


def decode_texts(texts: dict[str, str | None]) -> dict[str, dict | None]:
    from rvlm.formats.codecs import JsonCodec

    codec = JsonCodec()
    return {rid: (codec.decode(t).receipt if t is not None else None) for rid, t in texts.items()}


def replay(root: Path, settings, min_sim: float) -> dict:
    """The committed served outputs on the golden set, through decoder, checks, scorer."""
    labels = load_golden(root / GOLDEN_DIR)
    rows = [json.loads(x) for x in (root / SERVED_PREDS).read_text().splitlines() if x]
    texts = {r["id"]: r.get("text") for r in rows if r["id"] in labels}
    missing = sorted(set(labels) - set(texts))
    if missing:
        raise ValueError(f"served predictions lack golden receipts: {missing[:5]}")
    return evaluate(decode_texts(texts), labels, settings, min_sim)


def diff_replay(expected: dict, got: dict) -> list[str]:
    """Human-readable differences, receipt by receipt; empty when identical."""
    out = []
    if expected["f1"] != got["f1"]:
        out.append(f"F1 {expected['f1']} -> {got['f1']}")
    exp = {r["id"]: r for r in expected["rows"]}
    for r in got["rows"]:
        e = exp.get(r["id"])
        if e is None:
            out.append(f"{r['id']}: not in the expected file")
            continue
        changed = {k: (e[k], r[k]) for k in ("status", "reasons", "tp", "fp", "fn", "exact")
                   if e[k] != r[k]}  # fmt: skip
        if changed:
            out.append(
                f"{r['id']}: " + ", ".join(f"{k} {a} -> {b}" for k, (a, b) in changed.items())
            )
    for rid in sorted(set(exp) - {r["id"] for r in got["rows"]}):
        out.append(f"{rid}: missing")
    return out


def load_releases(path: Path) -> list[dict]:
    return json.loads(path.read_text())["releases"] if path.exists() else []


def gate(f1: float, releases: list[dict], max_drop: float = GATE_MAX_DROP_POINTS) -> dict:
    """Blocked when F1 is more than ``max_drop`` points below the last release's."""
    if not releases:
        return {"passed": True, "reason": "no earlier release", "last": None, "min_f1": None}
    last = releases[-1]
    floor = round(last["golden"]["f1"] - max_drop / 100, 4)
    ok = f1 >= floor
    drop = round(100 * (last["golden"]["f1"] - f1), 2)
    return {"passed": ok, "last": last["version"], "last_f1": last["golden"]["f1"],
            "min_f1": floor, "drop_points": drop,
            "reason": "within the allowed drop" if ok else f"F1 {drop} points below "
                      f"{last['version']} (allowed {max_drop})"}  # fmt: skip


def record_release(path: Path, version: str, result: dict, model: str, endpoint: str,
                   commit: str, verdict: dict) -> dict:  # fmt: skip
    releases = load_releases(path)
    if any(r["version"] == version for r in releases):
        raise ValueError(f"release {version} already recorded")
    entry = {"version": version, "date": datetime.now(UTC).isoformat(timespec="seconds"),
             "commit": commit, "model": model, "endpoint": endpoint,
             "golden": {k: result[k] for k in ("n", "f1", "exact", "statuses")},
             "gate": {k: verdict[k] for k in ("passed", "reason", "last", "min_f1")}}  # fmt: skip
    path.write_text(json.dumps({"releases": [*releases, entry]}, indent=2) + "\n")
    return entry
