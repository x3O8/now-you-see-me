FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CV3_RELEASE_DIR=/app/release \
    CV3_FROZEN_MANIFEST=/app/release/frozen.json \
    CV3_DB_PATH=/data/cv3.db \
    CV3_ORT_THREADS=2 \
    CV3_MAX_CONCURRENCY=2

WORKDIR /app

COPY requirements-runtime.in /app/requirements-runtime.in
RUN pip install --no-cache-dir -r /app/requirements-runtime.in

COPY core /app/core
COPY service /app/service
COPY release /app/release
RUN python /app/release/fetch_weights.py --prepare

RUN mkdir -p /data && useradd --create-home --shell /bin/sh appuser \
    && chown -R appuser:appuser /app /data

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --retries=6 --start-period=15s \
    CMD python -c "import urllib.request, sys; r = urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3); sys.exit(0 if r.status == 200 else 1)"

CMD ["uvicorn", "service.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
