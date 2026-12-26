"""Figures for the write-up (C29), every number read from committed results.

Charts need only results/; the case studies also need the CORD test photos and labels
(scripts/make_figures.py downloads them at the pinned revision). Static PNGs, light
background: one categorical blue for the system the figure is about, orange for the
second series, gray for context; axis text in gray, values in near-black.
"""

from __future__ import annotations

import json
from pathlib import Path

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b4b4b4"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DPI = 150


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "legend.frameon": False, "legend.labelcolor": INK2,
    })  # fmt: skip
    return plt


def _titles(fig, title: str, subtitle: str) -> None:
    """Title and subtitle at fixed distances (inches) from the top, whatever the height."""
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.08 / h, title, ha="left", va="top", fontsize=13, color=INK,
             weight="bold")  # fmt: skip
    fig.text(0.01, 1 - 0.40 / h, subtitle, ha="left", va="top", fontsize=9.5, color=INK2)


def _top(fig, inches: float = 0.95) -> float:
    return 1 - inches / fig.get_figheight()


def _load(res: Path, *parts: str) -> dict:
    return json.loads(res.joinpath(*parts).read_text())


def _save(fig, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return out


# ---- data ------------------------------------------------------------------------------
def baselines_data(res: Path) -> list[tuple[str, float, tuple[float, float] | None, bool]]:
    v = _load(res, "c21", "verdicts.json")
    rows = {r["name"]: r for r in _load(res, "c19", "summary.json")["rows"]}
    seeds = v["f_json"]["seeds"]
    return [
        ("OCR text into the 2B model (B2)", rows["b2"]["f1"], None, False),
        ("Qwen3-VL-2B zero-shot (B0)", rows["b0_json"]["f1"], None, False),
        ("Qwen3-VL-4B zero-shot (B1)", rows["b1"]["f1"], None, False),
        ("Qwen3-VL-2B fine-tuned, QLoRA (ours)", v["f_json"]["f1_seed_averaged"],
         (seeds["min"], seeds["max"]), True),
    ]  # fmt: skip


def resolution_data(res: Path) -> list[dict]:
    return _load(res, "c21", "verdicts.json")["claim3"]["levels"]


def formats_data(res: Path) -> dict:
    rows = {r["name"]: r for r in _load(res, "c19", "summary.json")["rows"]}
    pick = {"zero-shot": ("b0_json", "b0_toon"), "fine-tuned": ("f_json_s0", "f_toon_s0")}
    return {stage: {"json": rows[j], "toon": rows[t]} for stage, (j, t) in pick.items()}


def routing_data(res: Path, root: Path) -> dict:
    """Served condition on test (seed 1, R4): accepted/review x right/wrong."""
    from rvlm.eval.golden import decode_texts, status_of
    from rvlm.validate.layer import Settings

    settings = Settings.load(root / "results" / "c17" / "rule_settings.json")
    rows = [json.loads(x) for x in (res / "c19" / "preds_f_json_s1_r4.jsonl").read_text()
            .splitlines() if x]  # fmt: skip
    receipts = decode_texts({r["id"]: r.get("text") for r in rows})
    out = {"accepted": {"right": 0, "wrong": 0}, "review": {"right": 0, "wrong": 0}}
    for r in rows:
        status, _ = status_of(receipts[r["id"]], settings)
        side = "accepted" if status == "accepted" else "review"
        out[side]["right" if r["f1"] >= 1.0 else "wrong"] += 1
    return out


def load_data(res: Path) -> dict:
    return _load(res, "c26", "summary.json")["scenarios"]


def data_curve(res: Path) -> list[tuple[int, float]]:
    pts = [(n, _load(res, "c18", f"a5_n{n}.json")["f1"]) for n in (100, 200, 400)]
    return [*pts, (800, _load(res, "c13", "f_json_s1.json")["f1"])]


# ---- charts ----------------------------------------------------------------------------
def fig_baselines(res: Path, out: Path) -> Path:
    plt = _plt()
    data = baselines_data(res)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    fig.subplots_adjust(left=0.36, right=0.93, top=_top(fig), bottom=0.16)
    ys = range(len(data))
    for y, (_name, f1, rng, ours) in zip(ys, data, strict=True):
        ax.barh(y, f1, height=0.42, color=BLUE if ours else GRAY)
        if rng:
            ax.plot(rng, [y, y], color=INK, linewidth=1.5)
        ax.text(max(f1, rng[1] if rng else 0) + 0.012, y, f"{f1:.2f}", va="center",
                color=INK, fontsize=10, weight="bold" if ours else "normal")  # fmt: skip
    ax.set_yticks(list(ys), [d[0] for d in data], color=INK)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Field-level F1 (micro)")
    ax.grid(axis="y", visible=False)
    _titles(fig, "Fine-tuning the 2B model beats a model twice its size",
            "CORD v2 test set, 100 receipts. Ours: mean of 3 training seeds; the black line "
            "spans the seeds.")  # fmt: skip
    return _save(fig, out)


def fig_resolution(res: Path, out: Path, served: str = "R4") -> Path:
    plt = _plt()
    lv = resolution_data(res)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    fig.subplots_adjust(left=0.09, right=0.97, top=_top(fig), bottom=0.15)
    xs, ys = [p["visual_tokens"] for p in lv], [p["f1"] for p in lv]
    ax.plot(xs, ys, color=BLUE, linewidth=2, marker="o", markersize=7,
            markeredgecolor="white", markeredgewidth=2)  # fmt: skip
    for p in lv:
        lab = f"{p['name']}  {p['f1']:.3f}" + ("  (served)" if p["name"] == served else "")
        below = p["name"] in ("R1", served)
        ax.annotate(lab, (p["visual_tokens"], p["f1"]), textcoords="offset points",
                    xytext=(8 if p["name"] == served else 0, -16 if below else 9),
                    ha="left" if p["name"] == served else "center", fontsize=9,
                    color=INK, weight="bold" if p["name"] == served else "normal")  # fmt: skip
    ax.set_xlabel("Visual tokens per receipt (mean)")
    ax.set_ylabel("Field-level F1")
    ax.set_ylim(min(ys) - 0.04, max(ys) + 0.04)
    ax.set_xlim(150, 1180)
    r1 = next(p for p in lv if p["name"] == "R1")
    s = next(p for p in lv if p["name"] == served)
    cut, loss = 1 - s["visual_tokens"] / r1["visual_tokens"], 100 * (r1["f1"] - s["f1"])
    _titles(fig, f"{cut:.0%} fewer visual tokens cost {loss:.1f} F1 points",
            "Fine-tuned model (seed 1) on CORD test at five image resolutions, R1 (largest) to "
            "R5.")  # fmt: skip
    return _save(fig, out)


def fig_formats(res: Path, out: Path) -> Path:
    import numpy as np

    plt = _plt()
    d = formats_data(res)
    stages = list(d)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.9))
    fig.subplots_adjust(left=0.07, right=0.98, top=_top(fig), bottom=0.17, wspace=0.28)
    x = np.arange(len(stages))
    for ax, key, label, fmt in ((a, "f1", "Field-level F1", "{:.2f}"),
                                (b, "mean_output_tokens", "Output tokens per receipt (mean)",
                                 "{:.0f}")):  # fmt: skip
        for i, (f, color) in enumerate((("json", BLUE), ("toon", ORANGE))):
            vals = [d[s][f][key] for s in stages]
            bars = ax.bar(x + (i - 0.5) * 0.3, vals, width=0.28, color=color,
                          label=f.upper(), edgecolor="white", linewidth=2)  # fmt: skip
            for rect, v in zip(bars, vals, strict=True):
                ax.text(rect.get_x() + rect.get_width() / 2, v, fmt.format(v), ha="center",
                        va="bottom", fontsize=9, color=INK)  # fmt: skip
        ax.set_xticks(x, stages, color=INK)
        ax.set_ylabel(label)
        ax.grid(axis="x", visible=False)
    a.set_ylim(0, 1)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2,
               bbox_to_anchor=(0.98, 1 - 0.36 / fig.get_figheight()))  # fmt: skip
    zs = d["zero-shot"]["toon"]["parse_failure_rate"]
    top = d["zero-shot"]["toon"]["f1"] + 0.05
    a.annotate(f"TOON: {zs:.0%} of outputs\nunparseable", (0.15, top), xytext=(0.15, 0.78),
               ha="center", fontsize=8.5, color=INK2,
               arrowprops={"arrowstyle": "-", "color": AXIS, "linewidth": 1})  # fmt: skip
    _titles(
        fig,
        "After fine-tuning, TOON is no shorter than JSON and less accurate",
        "CORD test, 100 receipts; fine-tuned bars compare the same training seed (0).",
    )
    return _save(fig, out)


def fig_review(res: Path, root: Path, out: Path) -> Path:
    plt = _plt()
    d = routing_data(res, root)
    fig, ax = plt.subplots(figsize=(8, 2.9))
    fig.subplots_adjust(left=0.24, right=0.97, top=_top(fig, 1.15), bottom=0.2)
    rows = [("Sent to review", d["review"]), ("Accepted automatically", d["accepted"])]
    for y, (_name, c) in enumerate(rows):
        left = 0
        for part, color in (("wrong", ORANGE), ("right", BLUE)):
            n = c[part]
            if n:
                ax.barh(y, n, left=left, height=0.42, color=color, edgecolor="white",
                        linewidth=2)  # fmt: skip
                if n >= 4:  # a label fits inside; smaller parts are labelled after the bar
                    ax.text(left + n / 2, y, str(n), ha="center", va="center", color="white",
                            fontsize=10, weight="bold")  # fmt: skip
                else:
                    ax.text(left + n + 0.8, y, f"{n} right", ha="left", va="center",
                            color=INK, fontsize=9)  # fmt: skip
            left += n
    ax.set_yticks([0, 1], [r[0] for r in rows], color=INK)
    ax.set_xlabel("Receipts (CORD test, served model)")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=ORANGE, label="wrong (any field differs)"),
                       Patch(color=BLUE, label="exactly right")], loc="lower right",
              bbox_to_anchor=(1, 1.0), ncol=2, fontsize=9)  # fmt: skip
    wrong = d["review"]["wrong"] + d["accepted"]["wrong"]
    rev = d["review"]["wrong"] + d["review"]["right"]
    _titles(fig, f"The checks are precise: {d['review']['wrong']} of {rev} flagged receipts "
                 "are wrong",
            f"But they catch {d['review']['wrong']} of {wrong} wrong receipts; most errors are "
            "a missed or extra field that breaks no sum.")  # fmt: skip
    return _save(fig, out)


def fig_load(res: Path, out: Path) -> Path:
    plt = _plt()
    sc = load_data(res)
    users = sorted({m["users"] for m in sc.values()})
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.9))
    fig.subplots_adjust(left=0.07, right=0.98, top=_top(fig), bottom=0.16, wspace=0.28)
    for ax, key, label in ((a, "throughput_rps", "Receipts per second"),
                           (b, "p50_s", "Median latency (s)")):  # fmt: skip
        for f, color in (("json", BLUE), ("toon", ORANGE)):
            ys = [sc[f"{f}_u{u}"][key] for u in users]
            ax.plot(users, ys, color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", markeredgewidth=2, label=f.upper())  # fmt: skip
            ax.annotate(f"{ys[-1]:.1f}", (users[-1], ys[-1]), textcoords="offset points",
                        xytext=(6, -3), fontsize=9, color=INK)  # fmt: skip
        ax.set_xscale("log", base=2)
        ax.set_xticks(users, [str(u) for u in users])
        ax.set_xlabel("Requests in flight (Locust users)")
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
        ax.set_xlim(0.8, 45)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2,
               bbox_to_anchor=(0.98, 1 - 0.36 / fig.get_figheight()))  # fmt: skip
    j32 = sc["json_u32"]
    _titles(fig, f"One T4 serves {j32['throughput_rps']:.1f} receipts a second, "
                 f"${j32['cost_per_1000_usd']['gpu_only']:.2f} per 1,000",
            "vLLM on a Modal T4, one container; JSON vs the TOON adapter, 100 s per "
            "scenario.")  # fmt: skip
    return _save(fig, out)


def fig_data(res: Path, out: Path) -> Path:
    plt = _plt()
    pts = data_curve(res)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    fig.subplots_adjust(left=0.09, right=0.97, top=_top(fig), bottom=0.16)
    xs, ys = zip(*pts, strict=True)
    ax.plot(xs, ys, color=BLUE, linewidth=2, marker="o", markersize=7,
            markeredgecolor="white", markeredgewidth=2)  # fmt: skip
    for x, y in pts:
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, -16),
                    ha="center", fontsize=9, color=INK)  # fmt: skip
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(xs), [str(x) for x in xs])
    ax.set_xlabel("Training receipts")
    ax.set_ylabel("Field-level F1")
    ax.set_ylim(min(ys) - 0.06, 0.95)
    _titles(fig, "Accuracy is still rising at 800 training receipts",
            "Same recipe (QLoRA, seed 1), nested subsets of CORD train; CORD validation, "
            "100 receipts.")  # fmt: skip
    return _save(fig, out)


CHARTS = {
    "fig1_baselines.png": "fig_baselines", "fig2_resolution.png": "fig_resolution",
    "fig3_formats.png": "fig_formats", "fig4_review.png": "fig_review",
    "fig5_load.png": "fig_load", "fig6_data.png": "fig_data",
}  # fmt: skip


def make_charts(res: Path, root: Path, out: Path) -> list[Path]:
    made = []
    for name, fn in CHARTS.items():
        f = globals()[fn]
        made.append(f(res, root, out / name) if fn == "fig_review" else f(res, out / name))
    return made


# ---- case studies ----------------------------------------------------------------------
TOTAL_CHECKS = ("subtotal_plus_charges_is_total", "items_sum_to_subtotal",
                "cash_minus_total_is_change")  # fmt: skip
CASES = {
    "case1_clean.png": "clean", "case2_toon_win.png": "toon_win",
    "case3_flagged_total.png": "flagged_total", "case4_missed_error.png": "missed",
}  # fmt: skip


def _rows(res: Path, name: str) -> dict[str, dict]:
    path = res / "c19" / f"preds_{name}.jsonl"
    return {r["id"]: r for r in (json.loads(x) for x in path.read_text().splitlines() if x)}


def select_cases(res: Path, root: Path) -> dict[str, dict]:
    """Four test receipts, chosen by rule from committed outputs (no labels needed):
    clean = accepted and exact with the most fields; toon_win = a receipt F-TOON gets
    exactly right and F-JSON (same seed 0) does not, the largest gap; flagged_total = sent
    to review by a sum check and wrong, the lowest F1; missed = accepted automatically yet
    wrong, the lowest F1."""
    from rvlm.eval.golden import decode_texts, status_of
    from rvlm.validate.layer import Settings

    settings = Settings.load(root / "results" / "c17" / "rule_settings.json")
    served = _rows(res, "f_json_s1_r4")
    receipts = decode_texts({k: r.get("text") for k, r in served.items()})
    st = {k: status_of(receipts[k], settings) for k in served}
    clean = max((k for k, r in served.items() if r["f1"] >= 1 and st[k][0] == "accepted"),
                key=lambda k: (served[k]["tp"], k))  # fmt: skip
    flagged = min((k for k, r in served.items() if r["f1"] < 1 and st[k][0] == "needs_review"
                   and set(st[k][1]) & set(TOTAL_CHECKS)),
                  key=lambda k: (served[k]["f1"], k))  # fmt: skip
    missed = min((k for k, r in served.items() if r["f1"] < 1 and st[k][0] == "accepted"),
                 key=lambda k: (served[k]["f1"], k))  # fmt: skip
    js, ts = _rows(res, "f_json_s0"), _rows(res, "f_toon_s0")
    both = [k for k in js if k in ts]
    exact = [k for k in both if ts[k]["f1"] >= 1 > js[k]["f1"]] or both  # TOON exact if any
    toon = max(exact, key=lambda k: (ts[k]["f1"] - js[k]["f1"], k))
    return {
        "clean": {"id": clean, "run": "f_json_s1_r4", "codec": "json"},
        "toon_win": {"id": toon, "run": "f_toon_s0", "codec": "toon", "vs": "f_json_s0",
                     "vs_f1": js[toon]["f1"], "f1": ts[toon]["f1"],
                     "n_toon_exact_wins": sum(ts[k]["f1"] >= 1 > js[k]["f1"] for k in both),
                     "n_json_exact_wins": sum(js[k]["f1"] >= 1 > ts[k]["f1"] for k in both)},
        "flagged_total": {"id": flagged, "run": "f_json_s1_r4", "codec": "json",
                          "reasons": st[flagged][1]},
        "missed": {"id": missed, "run": "f_json_s1_r4", "codec": "json"},
    }  # fmt: skip


def compare_lines(pred: dict | None, gold: dict) -> tuple[list, list]:
    """(label lines, model lines) as (path, value, ok): a model line is ok when the label
    has the same field with the same normalised value; a label line when the model has it."""
    from collections import Counter

    from rvlm.data.schema import field_name, iter_leaves
    from rvlm.eval.normalise import normalise

    def keyed(r):
        return [(p, v, (field_name(p), normalise(field_name(p), v))) for p, v in iter_leaves(r)]

    g, m = keyed(gold), keyed(pred or {})
    left, right = Counter(k for *_, k in m), Counter(k for *_, k in g)
    gl, ml = [], []
    for p, v, k in g:
        ok = left[k] > 0
        left[k] -= ok
        gl.append((p, v, ok))
    for p, v, k in m:
        ok = right[k] > 0
        right[k] -= ok
        ml.append((p, v, ok))
    return gl, ml


def _visible(lines: list, max_lines: int) -> list:
    """At most ``max_lines`` rows: every line that differs (as many as fit), then matching
    lines, in reading order. None marks a gap; a final ("more", n, n_bad) row counts what
    did not fit."""
    if len(lines) <= max_lines:
        return list(lines)
    bad = [i for i, (*_, ok) in enumerate(lines) if not ok]
    room = max(0, max_lines - len(bad) - 2)
    keep = set(bad) | {i for i, (*_, ok) in enumerate(lines) if ok and i < room}
    out, last, shown = [], -1, set()
    for i in sorted(keep):
        if len(out) + (i != last + 1) >= max_lines - 1:
            break
        if i != last + 1:
            out.append(None)
        out.append(lines[i])
        shown.add(i)
        last = i
    rest = [lines[i] for i in range(len(lines)) if i not in shown]
    if rest:
        out.append(("more", len(rest), sum(not ok for *_, ok in rest)))
    return out


def _text_column(ax, title: str, lines: list, max_lines: int = 23) -> None:
    ax.set_axis_off()
    ax.text(0, 1, title, transform=ax.transAxes, va="top", fontsize=10, color=INK,
            weight="bold")  # fmt: skip
    for i, line in enumerate(_visible(lines, max_lines)):
        y = 0.95 - i * 0.037
        if line is None:
            ax.text(0.06, y, "...", transform=ax.transAxes, va="top", fontsize=8.5, color=INK2)
            continue
        if line[0] == "more":
            msg = f"... {line[1]} more lines not shown, {line[2]} of them without a match"
            ax.text(0.06, y, msg, transform=ax.transAxes, va="top", fontsize=8.5, color=INK2)
            continue
        p, v, ok = line
        ax.text(0, y, "  " if ok else "✗ ", transform=ax.transAxes, va="top", fontsize=8.5,
                color=ORANGE, family="DejaVu Sans Mono", weight="bold")  # fmt: skip
        ax.text(0.06, y, f"{p:<22.22} {str(v)[:22]}", transform=ax.transAxes, va="top",
                fontsize=8.5, color=INK if ok else ORANGE, family="DejaVu Sans Mono")  # fmt: skip


def render_case(image_bytes: bytes, gold: dict, pred: dict | None, checks: list, title: str,
                subtitle: str, out: Path) -> Path:  # fmt: skip
    import io

    from PIL import Image, ImageOps

    plt = _plt()
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    img.thumbnail((900, 1400))
    fig = plt.figure(figsize=(12, 6.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 1.1, 1.1], left=0.01, right=0.99,
                          top=_top(fig, 0.85), bottom=0.1, wspace=0.05)  # fmt: skip
    a = fig.add_subplot(gs[0])
    a.imshow(img)
    a.set_axis_off()
    gl, ml = compare_lines(pred, gold)
    _text_column(fig.add_subplot(gs[1]), "Hand label (CORD)", gl)
    head = "Model output" if pred else "Model output (unparseable)"
    _text_column(fig.add_subplot(gs[2]), head, ml)
    failed = [f"{c['check']} ({'routes to review' if c.get('routes') else 'advisory'})"
              for c in checks if c["outcome"] == "fail"]  # fmt: skip
    note = ("Checks that failed: " + ", ".join(failed) + "; the others passed or did not apply."
            if failed else "Every check passed or did not apply.")  # fmt: skip
    fig.text(0.01, 0.05, note, fontsize=8.5, color=INK2)
    fig.text(0.01, 0.015, "✗ = no matching value in the other column (\"...\" = matching lines "
             "left out). Photo and label: CORD v2, CC BY 4.0.", fontsize=8, color=INK2)  # fmt: skip
    _titles(fig, title, subtitle)
    return _save(fig, out)


def case_checks(receipt: dict | None, settings) -> list[dict]:
    from rvlm.validate.layer import run_checks

    return [{"check": c.check, "outcome": c.outcome.value, "routes": c.check in settings.active}
            for c in run_checks(receipt, settings.tolerances)]  # fmt: skip


def make_cases(res: Path, root: Path, out: Path, records: dict) -> dict[str, dict]:
    """records: CORD test records by id (image_bytes, label)."""
    from rvlm.config import load_config
    from rvlm.eval.score import score_receipt
    from rvlm.formats.codecs import codec_from_config
    from rvlm.validate.layer import Settings

    cfg = load_config()
    settings = Settings.load(root / "results" / "c17" / "rule_settings.json")
    chosen = select_cases(res, root)
    codecs = {f: codec_from_config(f, cfg.formats) for f in ("json", "toon")}
    words = {
        "clean": ("A clean receipt: every field right, accepted automatically",
                  "Served model (seed 1, R4) on CORD test {id}: {tp} fields, all match the "
                  "hand label; every check passes."),
        "toon_win": ("Where TOON beat JSON: one of the few",
                     "CORD test {id}: the TOON model (seed 0) gets it exactly right, the JSON "
                     "model of the same seed scores F1 {vs_f1:.2f}. Over the test set TOON lost."),
        "flagged_total": ("A wrong extraction the sum checks caught",
                          "CORD test {id}, served model: sent to review by {reasons}; F1 "
                          "{f1:.2f} against the hand label."),
        "missed": ("A wrong extraction the checks missed",
                   "CORD test {id}, served model: accepted automatically, yet F1 {f1:.2f}; "
                   "nothing it got wrong breaks a sum."),
    }  # fmt: skip
    made = {}
    for fname, key in CASES.items():
        c = chosen[key]
        row = _rows(res, c["run"])[c["id"]]
        pred = codecs[c["codec"]].decode(row["text"]).receipt if row.get("text") else None
        rec = records[c["id"]]
        s = score_receipt(pred, rec.label, cfg.eval.item_match_min_name_sim)
        fill = {"id": c["id"], "tp": s.counts.tp, "f1": s.counts.f1,
                "vs_f1": c.get("vs_f1", 0.0),
                "reasons": " and ".join(c.get("reasons", [])).replace("_", " ")}  # fmt: skip
        title, sub = words[key]
        render_case(rec.image_bytes, rec.label, pred, case_checks(pred, settings), title,
                    sub.format(**fill), out / fname)  # fmt: skip
        made[fname] = {**c, "f1_rescored": round(s.counts.f1, 4)}
    return made


def captions(res: Path, root: Path, cases: dict | None = None) -> dict[str, str]:
    """One caption per figure, readable on its own; numbers from the committed results."""
    v = _load(res, "c21", "verdicts.json")
    c1, c3, c4 = v["claim1"], v["claim3"], v["claim4"]["served_configuration"]
    b1 = v["f_json_vs_b1"]
    lv = {p["name"]: p for p in c3["levels"]}
    d = formats_data(res)
    sc = load_data(res)
    curve = dict(data_curve(res))
    out = {
        "fig1_baselines.png":
            f"Field-level F1 on the CORD v2 test set (100 receipts). Fine-tuning Qwen3-VL-2B "
            f"with QLoRA on 800 receipts lifts F1 by {100 * c1['f_json_minus_b0']['diff']:.1f} "
            f"points over "
            f"the same model zero-shot (95% interval {100 * c1['ci_lo_vs_b0']:.1f} to "
            f"{100 * c1['f_json_minus_b0']['hi']:.1f}) and by {100 * b1['diff']:.1f} points "
            f"over Qwen3-VL-4B zero-shot; feeding the 2B model OCR text instead of the image "
            f"does worse than the image alone. Mean of 3 seeds, range "
            f"{v['f_json']['seeds']['min']:.3f} to {v['f_json']['seeds']['max']:.3f}.",
        "fig2_resolution.png":
            f"F1 of the fine-tuned model (seed 1) on CORD test as images shrink from R1 "
            f"({lv['R1']['visual_tokens']:.0f} visual tokens on average) to R5 "
            f"({lv['R5']['visual_tokens']:.0f}). F1 is flat from R1 to R3; the served level, R4 "
            f"({lv['R4']['visual_tokens']:.0f} tokens), costs {c3['loss_points']['R4']:.1f} "
            f"points, more than the 2-point bar set before the test run, so claim 3 is "
            f"inconclusive. R4 was chosen on validation, where it lost 1.3 points.",
        "fig3_formats.png":
            f"JSON against TOON as the output format, CORD test. Zero-shot, TOON scores higher "
            f"({d['zero-shot']['toon']['f1']:.2f} against {d['zero-shot']['json']['f1']:.2f}) "
            f"but {d['zero-shot']['toon']['parse_failure_rate']:.0%} of its outputs do not parse, "
            f"and zero-shot JSON is long mainly because the model fills unprinted fields with "
            f"placeholder zeros. Fine-tuned on the same "
            f"labels, the TOON model writes slightly more tokens than the JSON model "
            f"({d['fine-tuned']['toon']['mean_output_tokens']:.0f} against "
            f"{d['fine-tuned']['json']['mean_output_tokens']:.0f}) and scores "
            f"{100 * (d['fine-tuned']['json']['f1'] - d['fine-tuned']['toon']['f1']):.1f} "
            f"points lower: claim 2b is falsified.",
        "fig4_review.png":
            f"The validation layer on the served model's 100 CORD test receipts. "
            f"{c4['review']} are sent to review, "
            f"{c4['review'] - round(c4['precision'] * c4['review'])} of them in fact right "
            f"(precision {c4['precision']:.2f}); of the "
            f"{c4['wrong']} receipts with any wrong field, the checks catch "
            f"{round(c4['recall'] * c4['wrong'])} (recall {c4['recall']:.2f}). The checks "
            f"test sums and formats, so a missed or invented field that breaks no sum passes.",
        "fig5_load.png":
            f"Load test of the deployed API (vLLM on one Modal T4, closed loop, 100 s per "
            f"scenario after a 20 s warm-up). Throughput grows from "
            f"{sc['json_u1']['throughput_rps']:.2f} receipts/s with one request in flight to "
            f"{sc['json_u32']['throughput_rps']:.2f} with 32, while median latency rises from "
            f"{sc['json_u1']['p50_s']:.1f} s to {sc['json_u32']['p50_s']:.1f} s; GPU cost per "
            f"1,000 receipts falls from ${sc['json_u1']['cost_per_1000_usd']['gpu_only']:.2f} "
            f"to ${sc['json_u32']['cost_per_1000_usd']['gpu_only']:.2f}. The TOON adapter is "
            f"slower at every level.",
        "fig6_data.png":
            f"F1 on CORD validation for the same training recipe on nested subsets of the "
            f"training set: {curve[100]:.3f} with 100 receipts, {curve[400]:.3f} with 400, "
            f"{curve[800]:.3f} with all 800. The curve has not flattened, so more labelled "
            f"receipts would likely help.",
    }  # fmt: skip
    for name, c in (cases or {}).items():
        out[name] = {
            "case1_clean.png": f"A test receipt ({c['id']}) the served model extracts exactly; "
            "every check passes and it is accepted without review.",
            "case2_toon_win.png": f"One of {c.get('n_toon_exact_wins')} test receipts "
            f"({c['id']}) the TOON model gets exactly right and the JSON model of the same "
            f"seed does not; the opposite happens on {c.get('n_json_exact_wins')}.",
            "case3_flagged_total.png": f"A wrong extraction ({c['id']}, F1 "
            f"{c['f1_rescored']:.2f}) the sum checks send to review: "
            "the items no longer add up to the subtotal.",
            "case4_missed_error.png": f"The served model's lowest-scoring receipt among those "
            f"accepted automatically ({c['id']}, F1 "
            f"{c['f1_rescored']:.2f}): its errors break no sum, so "
            "no check fires. This is the failure mode behind the "
            "low recall in Figure 4.",
        }[name]
    return out


def readme(caps: dict[str, str]) -> str:
    lines = ["# Figures", "",
             "Made by `python scripts/make_figures.py` from the committed results; every number "
             "is read from results/. Case-study photos and labels: CORD v2 (Clova AI, CC BY 4.0).",
             ""]  # fmt: skip
    for name, cap in caps.items():
        lines += [f"## {name}", "", f"![{name}]({name})", "", cap, ""]
    return "\n".join(lines)
