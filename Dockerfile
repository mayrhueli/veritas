FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY veritas/ veritas/
RUN pip install --no-cache-dir .

HEALTHCHECK --interval=20s --timeout=5s --retries=5 --start-period=30s \
    CMD python -c "import urllib.request as r; r.urlopen('http://localhost:8002/health')"

EXPOSE 8002
CMD ["uvicorn", "veritas.api:app", "--host", "0.0.0.0", "--port", "8002"]