FROM python:3.12-slim

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        espeak-ng \
        git \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY server.py .

# Pre-download the model and a default voice on build so startup is fast
RUN python -c "\
from kokoro import KPipeline; \
p = KPipeline(lang_code='a', repo_id='hexgrad/Kokoro-82M'); \
p.load_voice('af_heart'); \
print('Model and default voice cached.')"

EXPOSE 8000

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
