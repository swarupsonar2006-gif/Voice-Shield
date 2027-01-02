FROM python:3.12-slim

WORKDIR /app

# Install runtime audio libs (libsndfile for soundfile, ffmpeg optional for compressed codecs)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/backend/requirements.txt

COPY ml/scripts /app/ml/scripts
COPY backend/app /app/backend/app

ENV PYTHONPATH=/app/backend
ENV HOST=0.0.0.0
ENV PORT=8000

EXPOSE 8000

# Mount pretrained models at runtime:
#   docker run -p 8000:8000 -v $(pwd)/ml/models:/app/ml/models voice-shield-api
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
