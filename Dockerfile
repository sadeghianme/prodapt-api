FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
  && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock* ./

RUN uv venv /opt/venv
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:$PATH"
ENV UV_PROJECT_ENVIRONMENT=/opt/venv

ENV CHROMA_PATH=/app/data/chroma
ENV COLLECTION_NAME=products

RUN uv sync --frozen || uv sync

RUN python -c "import uvicorn; print('uvicorn ok:', uvicorn.__version__)"

COPY app ./app
COPY data/chroma ./data/chroma

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]