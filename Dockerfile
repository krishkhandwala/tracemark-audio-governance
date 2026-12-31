FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 ffmpeg && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src

# Install lean runtime dependencies for fast cloud container builds
RUN pip install --no-cache-dir \
    numpy soundfile scipy typer cryptography fastapi pydantic-settings \
    python-multipart "uvicorn[standard]" httpx psycopg[binary] boto3 \
    && pip install --no-cache-dir -e . --no-deps

ENV TRACEMARK_WATERMARK_ENGINE=dsp
ENV TRACEMARK_STORAGE_ROOT=/data/objects
ENV TRACEMARK_DATABASE_PATH=/data/tracemark.db
ENV PORT=8000

EXPOSE 8000

CMD ["sh", "-c", "uvicorn tracemark.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
