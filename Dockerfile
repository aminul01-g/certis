# CPU-only image: the whole system runs without a GPU, which is the point —
# a guarantee you can only afford on an A100 is not a deployment guarantee.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

# Torch CPU wheel from the official index; the rest from PyPI.
RUN pip install --upgrade pip uv && \
    uv pip install --system --index-url https://download.pytorch.org/whl/cpu \
        "torch==2.6.0" && \
    uv pip install --system .

COPY scripts ./scripts
COPY artifacts ./artifacts
COPY results ./results

# A fresh clone has no index (it is gitignored because it is 69 MB of derived
# data). Build it during the image build so `docker run` works from a clean
# checkout, not only from the author's working tree.
RUN if [ ! -f artifacts/index/meta.json ]; then \
        python -m scripts.build_dataset && python -m scripts.build_index; \
    fi

# Warm the model cache at build time so the first request is not a 400 MB
# download, and so a cold container start stays inside a liveness probe.
RUN python - <<'PY'
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
from sentence_transformers import SentenceTransformer
AutoTokenizer.from_pretrained("deepset/roberta-base-squad2")
AutoModelForQuestionAnswering.from_pretrained("deepset/roberta-base-squad2")
SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
PY

ENV CERTIS_HOST=0.0.0.0 \
    CERTIS_PORT=7860 \
    PYTHONPATH=/app/src \
    CERTIS_DATA_DIR=/app/data \
    CERTIS_ARTIFACTS_DIR=/app/artifacts \
    CERTIS_RESULTS_DIR=/app/results \
    CERTIS_JSON_LOGS=true \
    CERTIS_RATE_LIMIT_PER_MINUTE=30

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://localhost:7860/readyz || exit 1

CMD ["uvicorn", "certis.api.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1", "--timeout-keep-alive", "30"]
