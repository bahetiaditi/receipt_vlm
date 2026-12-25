"""Steady replay traffic for the local stack (C23), so the dashboard has something to show.

``python -m rvlm.serving.loadgen --url http://api:8080 --images /replay/images --rate 2``

Posts the images in a fixed shuffled order, forever (or ``--count`` requests), at about
``--rate`` requests per second, and prints a status tally every 30 seconds.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from collections import Counter
from pathlib import Path

from rvlm.serving.client import post_image


def wait_healthy(url: str, timeout_s: float = 120) -> bool:
    import urllib.request

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url.rstrip('/')}/healthz", timeout=3):
                return True
        except OSError:
            time.sleep(1)
    return False


def run(url: str, images: list[Path], rate: float, count: int | None = None, seed: int = 0,
        report_every_s: float = 30, log=print) -> Counter:  # fmt: skip
    order = sorted(images)
    random.Random(seed).shuffle(order)
    tally, sent, last = Counter(), 0, time.monotonic()
    while count is None or sent < count:
        for path in order:
            if count is not None and sent >= count:
                break
            t0 = time.monotonic()
            try:
                code, body, _ = post_image(url, path.read_bytes())
                tally[body.get("status", str(code))] += 1
            except OSError as exc:
                tally[f"error:{type(exc).__name__}"] += 1
            sent += 1
            if time.monotonic() - last >= report_every_s:
                log(f"loadgen: {sent} sent, {dict(tally)}", flush=True)
                last = time.monotonic()
            time.sleep(max(0.0, 1 / rate - (time.monotonic() - t0)))
    return tally


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--images", required=True, type=Path)
    p.add_argument("--rate", type=float, default=2.0)
    p.add_argument("--count", type=int)
    a = p.parse_args()
    images = [x for x in a.images.iterdir() if x.suffix.lower() in (".jpg", ".jpeg", ".png")]
    if not images or not wait_healthy(a.url):
        print(f"loadgen: no images in {a.images} or API not healthy at {a.url}")
        return 1
    print(f"loadgen: {len(images)} images -> {a.url} at {a.rate}/s", flush=True)
    tally = run(a.url, images, a.rate, a.count)
    print(f"loadgen: done {dict(tally)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
