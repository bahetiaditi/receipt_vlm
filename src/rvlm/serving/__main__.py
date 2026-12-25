"""Run the API: ``python -m rvlm.serving [--replay outputs.json] [--port 8080]``.

Without --replay it talks to the OpenAI-compatible server at ``base_url``
(configs/serving.yaml, or RVLM_BASE_URL). With --replay it answers from recorded model
outputs (image sha256 -> text), so the service runs with no model.
"""

from __future__ import annotations

import argparse
import logging


def main() -> None:
    import uvicorn

    from rvlm.serving.app import build_service, create_app
    from rvlm.serving.backends import ReplayBackend
    from rvlm.serving.settings import load_settings

    p = argparse.ArgumentParser()
    p.add_argument("--replay", help="JSON file {image sha256: model output}")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    s = load_settings()
    replay = ReplayBackend.from_file(a.replay) if a.replay else None
    app = create_app(build_service(s=s, replay=replay))
    uvicorn.run(app, host=a.host or s.host, port=a.port or s.port, log_level="info")


if __name__ == "__main__":
    main()
