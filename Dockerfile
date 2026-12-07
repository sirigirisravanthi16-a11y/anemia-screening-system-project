FROM python:3.13-slim

WORKDIR /app

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python deps
COPY requirements_render.txt .
RUN pip install --no-cache-dir -r requirements_render.txt

# Copy source code, model, and metadata
COPY src/ ./src/
COPY results/final_model.joblib ./results/final_model.joblib
COPY results/web_inference/ ./results/web_inference/
COPY frontend/ ./frontend/

EXPOSE 10000

CMD ["uvicorn", "api.main:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "10000", "--proxy-headers", "--forwarded-allow-ips", "*"]
