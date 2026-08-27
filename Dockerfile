FROM python:3.11-slim

# uv from the official image — single binary, 10-30x faster than pip
COPY --from=ghcr.io/astral-sh/uv:0.5.6 /uv /uvx /bin/

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN uv pip install --system --no-cache -r requirements.txt

# Pre-download the embedding model so the first retrieval call is instant.
ENV HF_HOME=/models
RUN python -c "from sentence_transformers import SentenceTransformer; \
    SentenceTransformer('BAAI/llm-embedder')"

COPY src/ ./src/
COPY alembic.ini .
COPY pyproject.toml .

EXPOSE 8000
