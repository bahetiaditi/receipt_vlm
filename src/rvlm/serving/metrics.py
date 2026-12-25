"""Prometheus metrics (REFERENCE 8.5). One registry per app, so tests do not collide."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

# Seconds: a mock call takes milliseconds, a T4 about 1 s, a CPU Space tens of seconds.
LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128)
TOKEN_BUCKETS = (32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048)

NAMES = (
    "rvlm_requests_total", "rvlm_request_seconds", "rvlm_model_seconds",
    "rvlm_visual_tokens", "rvlm_output_tokens", "rvlm_parse_failures_total",
    "rvlm_retries_total", "rvlm_rule_failures_total", "rvlm_backend_errors_total",
    "rvlm_model_info",
)  # fmt: skip


class Metrics:
    def __init__(self):
        self.registry = r = CollectorRegistry()
        self.requests = Counter("rvlm_requests", "Extraction requests by outcome",
                                ["status", "format"], registry=r)  # fmt: skip
        self.request_seconds = Histogram("rvlm_request_seconds", "End-to-end latency",
                                         buckets=LATENCY_BUCKETS, registry=r)  # fmt: skip
        self.model_seconds = Histogram("rvlm_model_seconds", "Backend call latency",
                                       ["format"], buckets=LATENCY_BUCKETS, registry=r)  # fmt: skip
        self.visual_tokens = Histogram("rvlm_visual_tokens", "Visual tokens per image",
                                       buckets=TOKEN_BUCKETS, registry=r)  # fmt: skip
        self.output_tokens = Histogram("rvlm_output_tokens", "Output tokens per call",
                                       ["format"], buckets=TOKEN_BUCKETS, registry=r)  # fmt: skip
        self.parse_failures = Counter("rvlm_parse_failures", "Outputs that did not decode",
                                      ["format"], registry=r)  # fmt: skip
        self.retries = Counter("rvlm_retries", "Retries after a parse failure", ["kind"],
                               registry=r)  # fmt: skip
        self.rule_failures = Counter("rvlm_rule_failures", "Failed checks, by check",
                                     ["check"], registry=r)  # fmt: skip
        self.backend_errors = Counter("rvlm_backend_errors", "Backend calls that failed",
                                      registry=r)  # fmt: skip
        self.model_info = Gauge("rvlm_model_info", "Served model (value 1)",
                                ["model_version", "backend"], registry=r)  # fmt: skip
