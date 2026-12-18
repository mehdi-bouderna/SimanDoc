FROM ghcr.io/astral-sh/uv:0.12.19 AS uv
FROM python:3.12-slim

COPY --from=uv /uv /usr/local/bin/uv

ENV UV_PROJECT_ENVIRONMENT=/opt/maintidoc-venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PATH="/opt/maintidoc-venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/state/huggingface \
    LLAMA_INDEX_CACHE_DIR=/state/llama_index \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    LANGCHAIN_TRACING_V2=false \
    LANGSMITH_TRACING=false

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./

# Embeddings and reranking run on CPU (CUDA_VISIBLE_DEVICES="" in rag_worker.py).
# Default TORCH_CPU=1 avoids ~5 GB of unused Linux CUDA wheels while keeping locked versions.
ARG TORCH_CPU=1
RUN set -eu; \
    if [ "$TORCH_CPU" = "1" ]; then \
        uv venv "$UV_PROJECT_ENVIRONMENT" --python 3.12; \
        uv export --locked --no-dev --no-hashes --no-annotate --no-header --no-emit-project > /tmp/locked.txt; \
        TORCH_VER="$(sed -n 's/^torch==\([^ ;]*\).*/\1/p' /tmp/locked.txt | head -n 1)"; \
        grep -Ev '^(torch==|triton==|cuda-|nvidia-)' /tmp/locked.txt > /tmp/requirements.txt; \
        uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --no-cache --no-deps \
            --index-url https://download.pytorch.org/whl/cpu "torch==${TORCH_VER}+cpu"; \
        uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --no-cache --no-deps \
            -r /tmp/requirements.txt; \
        rm -f /tmp/locked.txt /tmp/requirements.txt; \
    else \
        uv sync --locked --no-dev --no-install-project --no-cache; \
    fi

# Copy static corpus and set permissions before app code so code edits never duplicate data layers.
COPY data/ data/
RUN useradd --uid 10001 --create-home maintidoc \
    && install -d -o maintidoc -g maintidoc /state /state/huggingface /state/llama_index \
    && chown -R maintidoc:maintidoc /app/data/qdrant_db

COPY src/ src/
RUN uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --no-cache --no-deps -e .
COPY scripts/ scripts/

USER maintidoc
EXPOSE 8501

CMD ["/opt/maintidoc-venv/bin/python", "-m", "streamlit", "run", "scripts/app_streamlit.py", "--server.address=0.0.0.0", "--browser.gatherUsageStats=false"]
