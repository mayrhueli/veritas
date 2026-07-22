FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
COPY veritas/   veritas/
COPY veritas/interfaces/ interfaces/
COPY config/    config/

RUN pip install --no-cache-dir -e "."

HEALTHCHECK --interval=20s --timeout=5s --retries=5 --start-period=30s \
    CMD curl -f http://localhost:8002/health || exit 1

EXPOSE 8002
CMD ["uvicorn", "veritas.api:app", "--host", "0.0.0.0", "--port", "8002"]
