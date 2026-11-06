# Multi-stage lightweight Docker image for production
FROM python:3.11-slim

# Prevent Python from writing .pyc and buffer output
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python requirements
COPY Backend/requirements.txt ./Backend/requirements.txt
RUN pip install --no-cache-dir -r ./Backend/requirements.txt

# Copy the entire project (Backend, Frontend, ML models)
COPY . .

# Expose dynamic application port
EXPOSE 8000

# Run FastAPI server
CMD ["sh", "-c", "uvicorn main:app --app-dir Backend --host 0.0.0.0 --port ${PORT:-8000}"]

