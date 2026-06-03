FROM python:3.11-slim

WORKDIR /app

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libxcb1 \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Expose API port
EXPOSE 8000

RUN chmod +x scripts/docker_entrypoint.sh pipeline/run.sh

# Load Phase 3 demo data on startup, then serve the API
CMD ["scripts/docker_entrypoint.sh"]
