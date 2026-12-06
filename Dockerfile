FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir -e .

ENV TRACEMARK_WATERMARK_ENGINE=dsp
ENV TRACEMARK_STORAGE_ROOT=/data/objects
ENV TRACEMARK_DATABASE_PATH=/data/tracemark.db

EXPOSE 8000

CMD ["uvicorn", "tracemark.api:app", "--host", "0.0.0.0", "--port", "8000"]
