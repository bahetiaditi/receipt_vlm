"""The Grafana dashboard (C23), built in code so tests can check every query.

``python -m rvlm.serving.dashboard`` writes deploy/grafana/dashboards/rvlm.json; a test
checks the committed file equals this output and that every query names a metric the
API exports (rvlm.serving.metrics.NAMES). The C23 smoke then runs each query against the
live Prometheus.
"""

from __future__ import annotations

import json
import re
import sys

from rvlm.config import REPO_ROOT

UID = "rvlm-overview"
DS = {"type": "prometheus", "uid": "prometheus"}
PATH = REPO_ROOT / "deploy" / "grafana" / "dashboards" / "rvlm.json"
DONE = 'status=~"accepted|needs_review|failed"'


def _panel(pid, title, kind, x, y, w, h, targets, unit=None, desc="", extra=None):
    p = {
        "id": pid, "type": kind, "title": title, "description": desc, "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": [{"refId": chr(65 + i), "datasource": DS, "expr": e, "legendFormat": lg}
                    for i, (e, lg) in enumerate(targets)],
        "fieldConfig": {"defaults": {"unit": unit} if unit else {}, "overrides": []},
        "options": {},
    }  # fmt: skip
    if kind in ("stat", "bargauge"):
        # One neutral colour: Grafana's default thresholds paint any count above 80 red,
        # which reads as an alarm on a plain request total (seen in the C23 screenshot).
        p["fieldConfig"]["defaults"]["color"] = {"mode": "fixed", "fixedColor": "blue"}
    if kind == "timeseries":
        p["fieldConfig"]["defaults"]["custom"] = {"lineWidth": 2, "fillOpacity": 10}
        p["options"] = {"legend": {"displayMode": "list", "placement": "bottom"},
                        "tooltip": {"mode": "multi"}}  # fmt: skip
    if extra:
        p.update(extra)
    return p


def dashboard() -> dict:
    q = "histogram_quantile({q}, sum by (le) (rate(rvlm_request_seconds_bucket[1m])))"
    panels = [
        # Row 1: the headline numbers
        _panel(1, "Requests (last hour)", "stat", 0, 0, 4, 4,
               [(f"round(sum(increase(rvlm_requests_total{{{DONE}}}[1h])))", "")],
               desc="Requests answered, excluding rejected uploads."),
        _panel(2, "Sent to review", "stat", 4, 0, 4, 4,
               [('sum(rate(rvlm_requests_total{status="needs_review"}[5m])) / '
                 f"sum(rate(rvlm_requests_total{{{DONE}}}[5m]))", "")], unit="percentunit",
               desc="Share routed to a person because an active check failed (C17)."),
        _panel(3, "p95 latency", "stat", 8, 0, 4, 4, [(q.format(q=0.95), "")], unit="s",
               desc="End to end, from upload to answer."),
        _panel(4, "Parse failures (5 min)", "stat", 12, 0, 4, 4,
               [("round(sum(increase(rvlm_parse_failures_total[5m])))", "")],
               desc="Outputs that did not decode; each gets one constrained retry."),
        _panel(5, "Backend errors (5 min)", "stat", 16, 0, 4, 4,
               [("round(sum(increase(rvlm_backend_errors_total[5m])))", "")]),
        _panel(6, "Model", "stat", 20, 0, 4, 4,
               [("max by (model_version, backend) (rvlm_model_info)", "{{model_version}}")],
               extra={"options": {"textMode": "name", "colorMode": "none",
                                  "text": {"valueSize": 16}}}),
        # Row 2: traffic and latency
        _panel(7, "Requests per second by status", "timeseries", 0, 4, 12, 8,
               [("sum by (status) (rate(rvlm_requests_total[1m]))", "{{status}}")],
               unit="reqps"),
        _panel(8, "Latency", "timeseries", 12, 4, 12, 8,
               [(q.format(q=0.5), "p50"), (q.format(q=0.95), "p95"), (q.format(q=0.99), "p99"),
                ("histogram_quantile(0.95, sum by (le) (rate(rvlm_model_seconds_bucket[1m])))",
                 "model p95")], unit="s",
               desc="End-to-end quantiles, and the backend call alone."),
        # Row 3: tokens and the validation layer
        _panel(9, "Tokens per request", "timeseries", 0, 12, 12, 8,
               [("rate(rvlm_visual_tokens_sum[1m]) / rate(rvlm_visual_tokens_count[1m])",
                 "visual"),
                ("sum(rate(rvlm_output_tokens_sum[1m])) / sum(rate(rvlm_output_tokens_count[1m]))",
                 "output")],
               desc="Visual tokens are fixed by the serving resolution (R4)."),
        _panel(10, "Failed checks by check (15 min)", "bargauge", 12, 12, 12, 8,
               [("round(sum by (check) (increase(rvlm_rule_failures_total[15m])))", "{{check}}")],
               desc="Which checks fail; only active checks route to review (C17).",
               extra={"options": {"orientation": "horizontal", "displayMode": "basic"}}),
        _panel(11, "Retries per minute by kind", "timeseries", 0, 20, 24, 6,
               [("sum by (kind) (rate(rvlm_retries_total[5m])) * 60", "{{kind}}")]),
    ]  # fmt: skip
    return {
        "uid": UID, "title": "receipt_vlm: extraction service", "tags": ["receipt_vlm"],
        "schemaVersion": 39, "version": 2, "editable": False, "timezone": "browser",
        "time": {"from": "now-15m", "to": "now"}, "refresh": "5s",
        "panels": panels, "templating": {"list": []}, "annotations": {"list": []},
    }  # fmt: skip


def queries(d: dict) -> list[str]:
    return [t["expr"] for p in d["panels"] for t in p["targets"]]


def metric_names(expr: str) -> set[str]:
    """Metric families a query reads (histogram suffixes removed)."""
    return {re.sub(r"_(bucket|sum|count)$", "", m) for m in re.findall(r"\brvlm_[a-z_]+", expr)}


def main() -> int:
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.write_text(json.dumps(dashboard(), indent=1) + "\n")
    print(f"wrote {PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
