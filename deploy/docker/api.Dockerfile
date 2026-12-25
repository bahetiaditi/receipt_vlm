# The API image (C23). Same image runs the API and the replay traffic generator.
# Build from the repo root:  docker build -f deploy/docker/api.Dockerfile -t receipt-vlm-api .
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # rvlm finds configs/ and results/ relative to its source tree (REPO_ROOT), so the
    # package runs from /app/src instead of being installed into site-packages.
    PYTHONPATH=/app/src

WORKDIR /app

# Dependencies first, so code changes do not reinstall them. Exact versions: the same
# locks the tests ran against.
COPY requirements.txt requirements-serve.txt ./
RUN pip install -r requirements.txt -r requirements-serve.txt

COPY configs ./configs
COPY src ./src
# The only result the API needs: check tolerances and which checks route, from C17.
COPY results/c17/rule_settings.json ./results/c17/rule_settings.json

RUN useradd --uid 10001 --no-create-home app
USER app

EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3)"

CMD ["python", "-m", "rvlm.serving"]
