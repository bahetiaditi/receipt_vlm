"""FastAPI service (REFERENCE 8.1-8.5, 8.8).

POST /v1/extract   multipart ``file`` (JPEG or PNG, at most max_upload_mb), optional
                   ``format`` (json | toon) and ``constrained`` (bool)
GET  /healthz      the process is up
GET  /readyz       the backend answers
GET  /metrics      Prometheus

One request: check type and size -> decode, apply EXIF rotation -> resize exactly as in
evaluation (rvlm.infer.backends.fit_image at the serving resolution, vision
serving_max_pixels) -> backend -> decode (JSON or TOON to the canonical receipt) -> on a
parse failure retry once (JSON: constrained decoding; TOON: in JSON) -> checks and
review routing with the settings C17 measured on gold labels (rvlm.validate.layer).

Status: ``accepted`` (every active check passed), ``needs_review`` (an active check
failed; ``review_reasons`` lists them), ``failed`` (no readable receipt after the retry).
An accepted receipt on which no arithmetic check could run (for example only a total was
read) is marked ``unverified``: the routing rules measured in C17 stay as they are, but the
caller can see that nothing was cross-checked. ``verified_by`` lists the arithmetic checks
that ran and passed.

Images are processed in memory and never stored; logs carry only the image's SHA-256.
Uploads larger than the limit are refused from the Content-Length header, or as soon as
the streamed body passes the limit, before the image is parsed; multipart uploads are
held in memory up to that limit instead of Starlette's default 1 MB spool to disk.
"""

import hashlib
import io
import logging
import os
import time
from dataclasses import dataclass
from typing import Annotated

from PIL import Image, ImageOps, UnidentifiedImageError

from rvlm.config import Config, load_config
from rvlm.formats.codecs import codec_from_config
from rvlm.infer.backends import GenRequest, fit_image
from rvlm.infer.prompts import load_prompt
from rvlm.serving.backends import Backends
from rvlm.serving.metrics import Metrics
from rvlm.serving.settings import ServingSettings, load_settings
from rvlm.validate.arith import Outcome
from rvlm.validate.layer import ARITH, Settings, route, run_checks
from rvlm.vision.tokens import visual_tokens

log = logging.getLogger("rvlm.serving")
ALLOWED = {"JPEG": "image/jpeg", "PNG": "image/png"}
FORMATS = ("json", "toon")
# Room for the multipart envelope and the form fields around the image.
FORM_OVERHEAD = 64 * 1024


class RequestError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


@dataclass
class Service:
    cfg: Config
    s: ServingSettings
    backends: Backends
    rules: Settings
    metrics: Metrics

    def __post_init__(self):
        self.spec = self.cfg.vision.spec(self.cfg.vision.serving_max_pixels)
        self.prompts = {f: load_prompt(getattr(self.cfg.training, f"prompt_{f}"))
                        for f in ("json", "toon")}  # fmt: skip
        self.codecs = {f: codec_from_config(f, self.cfg.formats) for f in ("json", "toon")}
        d = self.cfg.deploy
        self.model_version = f"{self.s.models['json']}@{d.adapter_tag}:{d.adapter_sha}"
        self.metrics.model_info.labels(self.model_version, self.backends.describe()).set(1)

    # ---- input ----------------------------------------------------------------------
    def load_image(self, data: bytes) -> Image.Image:
        if len(data) > self.s.max_upload_mb * 1024 * 1024:
            raise RequestError(413, f"file larger than {self.s.max_upload_mb} MB")
        try:
            with Image.open(io.BytesIO(data)) as im:
                if im.format not in ALLOWED:
                    raise RequestError(415, f"unsupported image type {im.format}; send JPEG or PNG")
                if im.width * im.height > self.s.max_image_pixels:
                    raise RequestError(413, f"image has {im.width * im.height} pixels, more "
                                            f"than {self.s.max_image_pixels}")  # fmt: skip
                return ImageOps.exif_transpose(im).convert("RGB")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise RequestError(415, f"not a readable image: {type(exc).__name__}") from exc

    # ---- one backend call -------------------------------------------------------------
    def call(self, key: str, image, fmt: str, constrained: bool):
        backend = self.backends.get(fmt, constrained)
        prompt, _ = self.prompts[fmt]
        t0 = time.perf_counter()
        res = backend.generate([GenRequest(key, image, prompt, self.s.max_new_tokens)])[0]
        self.metrics.model_seconds.labels(fmt).observe(time.perf_counter() - t0)
        if res.error is not None or res.text is None:
            self.metrics.backend_errors.inc()
            raise RequestError(502, f"backend error: {res.error}")
        if res.output_tokens is not None:
            self.metrics.output_tokens.labels(fmt).observe(res.output_tokens)
        decoded = self.codecs[fmt].decode(res.text)
        if decoded.receipt is None:
            self.metrics.parse_failures.labels(fmt).inc()
        return decoded, res

    def extract(self, data: bytes, fmt: str | None = None, constrained: bool | None = None):
        t0 = time.perf_counter()
        fmt = fmt or self.s.default_format
        status = "failed"
        try:
            if fmt not in FORMATS or not self.s.models.get(fmt):
                raise RequestError(400, f"format {fmt!r} is not served here")
            constrained = self.s.constrained if constrained is None else constrained
            if constrained and fmt != "json":
                raise RequestError(400, "constrained decoding is available for JSON only")
            if constrained and not self.backends.supports_constrained:
                raise RequestError(400, "constrained decoding is not available on this deployment")
            sha = hashlib.sha256(data).hexdigest()
            image = fit_image(self.load_image(data), self.spec)
            vt = visual_tokens(image.height, image.width, self.spec)
            self.metrics.visual_tokens.observe(vt)
            log.info("extract image=%s format=%s constrained=%s", sha[:16], fmt, constrained)

            decoded, res = self.call(sha, image, fmt, constrained)
            calls, retry = [res], None
            if decoded.receipt is None:
                if fmt == "toon":
                    retry = "json_fallback"
                    decoded, res = self.call(f"{sha}:retry", image, "json", constrained=False)
                elif (not constrained and self.s.retry_constrained
                      and self.backends.supports_constrained):  # fmt: skip
                    retry = "constrained"
                    decoded, res = self.call(f"{sha}:retry", image, "json", constrained=True)
                if retry:
                    self.metrics.retries.labels(retry).inc()
                    calls.append(res)

            checks = run_checks(decoded.receipt, self.rules.tolerances)
            for c in checks:
                if c.outcome is Outcome.FAIL:
                    self.metrics.rule_failures.labels(c.check).inc()
            if decoded.receipt is None:
                status, reasons = "failed", ["parse"]
            else:
                decision, reasons = route(checks, self.rules.active)
                status = "accepted" if decision == "auto" else "needs_review"
            verified = [c.check for c in checks if c.check in ARITH and c.outcome is Outcome.PASS]
            ms = round(1000 * (time.perf_counter() - t0), 1)
            body = {
                "status": status,
                "receipt": decoded.receipt,
                "review_reasons": reasons,
                "unverified": status == "accepted" and not verified,
                "verified_by": verified if decoded.receipt is not None else [],
                "checks": [{"check": c.check, "outcome": c.outcome.value, "detail": c.detail,
                            "routes": c.check in self.rules.active} for c in checks],
                "format": fmt,
                "constrained": constrained or retry == "constrained",
                "retry": retry,
                "error": decoded.error if decoded.receipt is None else None,
                "model_version": self.model_version,
                "image_sha256": sha,
                "usage": {"visual_tokens": vt,
                          "prompt_tokens": sum(c.prompt_tokens or 0 for c in calls) or None,
                          "output_tokens": sum(c.output_tokens or 0 for c in calls) or None,
                          "model_ms": round(1000 * sum(c.latency_s or 0 for c in calls), 1),
                          "latency_ms": ms},
            }  # fmt: skip
            return 200, body
        except RequestError as exc:
            status = "rejected" if exc.status < 500 else "failed"
            return exc.status, {"status": status, "detail": exc.detail}
        finally:
            # A label value per client-supplied string would grow the series without bound.
            label = fmt if fmt in FORMATS else "invalid"
            self.metrics.requests.labels(status if status else "failed", label).inc()
            self.metrics.request_seconds.observe(time.perf_counter() - t0)


def build_service(cfg: Config | None = None, s: ServingSettings | None = None,
                  replay=None, local=None) -> Service:  # fmt: skip
    cfg = cfg or load_config()
    s = s or load_settings()
    if s.backend == "mock" and replay is None and local is None:
        from rvlm.serving.backends import ReplayBackend

        path = os.environ.get("RVLM_REPLAY_FILE")
        if not path:
            raise RuntimeError("backend 'mock' needs RVLM_REPLAY_FILE (image sha256 -> output)")
        replay = ReplayBackend.from_file(path)
    backends = Backends(s, api_key=os.environ.get(s.backend_key_env), replay=replay, local=local)
    rules = Settings.load(cfg.resolve(cfg.rules.settings_file))
    return Service(cfg, s, backends, rules, Metrics())


class _BodyLimit:
    """ASGI middleware: refuse request bodies over ``max_bytes`` before they are parsed."""

    def __init__(self, app, max_bytes: int):
        self.app, self.max_bytes = app, max_bytes

    async def _refuse(self, send):
        body = b'{"status":"rejected","detail":"request body too large"}'
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode())]})  # fmt: skip
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        length = dict(scope.get("headers") or []).get(b"content-length", b"")
        if length.isdigit() and int(length) > self.max_bytes:
            return await self._refuse(send)
        seen, started = 0, False

        async def limited_receive():
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > self.max_bytes:
                    raise _too_large_type()(413, "request body too large")
            return message

        async def tracking_send(message):
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _TooLarge:
            if not started:
                await self._refuse(send)


class _TooLarge(Exception):
    """Raised from the wrapped ``receive``; it subclasses Starlette's HTTPException below so
    that FastAPI's body parsing re-raises it instead of turning it into a 400."""


_TOO_LARGE = None


def _too_large_type():
    # Built lazily: the module imports without FastAPI (the Space and tests use Service).
    global _TOO_LARGE
    if _TOO_LARGE is None:
        from starlette.exceptions import HTTPException

        _TOO_LARGE = type("TooLarge", (_TooLarge, HTTPException), {})
    return _TOO_LARGE


def create_app(service: Service | None = None):
    from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
    from fastapi.concurrency import run_in_threadpool
    from fastapi.responses import JSONResponse, PlainTextResponse
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
    from starlette.formparsers import MultiPartParser

    svc = service or build_service()
    limit = svc.s.max_upload_mb * 1024 * 1024 + FORM_OVERHEAD
    # Starlette spools uploads over 1 MB to a temporary file; keep them in memory instead
    # (the body limit below bounds how much that can be).
    MultiPartParser.spool_max_size = max(MultiPartParser.spool_max_size, limit)
    app = FastAPI(title="receipt_vlm", version=svc.model_version)
    app.add_middleware(_BodyLimit, max_bytes=limit)
    app.state.service = svc
    required_key = os.environ.get(svc.s.api_key_env)

    def check_key(x_api_key: Annotated[str | None, Header()] = None):
        if required_key and x_api_key != required_key:
            raise HTTPException(401, "missing or wrong X-API-Key")

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz():
        ok = svc.backends.ready()
        return JSONResponse({"ready": ok, "backend": svc.backends.describe(),
                             "model_version": svc.model_version},
                            status_code=200 if ok else 503)  # fmt: skip

    @app.get("/metrics")
    def metrics():
        return PlainTextResponse(generate_latest(svc.metrics.registry),
                                 media_type=CONTENT_TYPE_LATEST)  # fmt: skip

    @app.post("/v1/extract", dependencies=[Depends(check_key)])
    async def extract(file: Annotated[UploadFile, File()],
                      format: Annotated[str | None, Form()] = None,
                      constrained: Annotated[bool | None, Form()] = None):  # fmt: skip
        data = await file.read()
        # The backend call blocks; run it off the event loop so requests overlap.
        code, body = await run_in_threadpool(svc.extract, data, format, constrained)
        return JSONResponse(body, status_code=code)

    return app
