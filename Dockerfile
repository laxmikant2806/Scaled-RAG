# Production RAG System
# Multi-stage build for optimized image size

# --- Base Stage ---
FROM python:3.11-slim as base

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# --- Builder Stage ---
FROM base as builder

# Install Python dependencies
COPY requirements.txt .
RUN pip install --user -r requirements.txt

# --- Production Stage ---
FROM base as production

# Copy installed packages from builder
COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH

# Copy application code
COPY . .

# Create non-root user
RUN useradd -m -u 1000 raguser && \
    chown -R raguser:raguser /app
USER raguser

# Create directories
RUN mkdir -p /app/data /app/logs

# Expose ports
EXPOSE 8000 9090

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]


# --- Development Stage ---
FROM base as development

COPY requirements.txt .
RUN pip install -r requirements.txt

# Install dev dependencies
RUN pip install pytest pytest-asyncio pytest-cov black isort flake8 mypy

COPY . .

# Create directories
RUN mkdir -p /app/data /app/logs

EXPOSE 8000 9090

CMD ["python", "main.py"]


# --- GPU Stage (CUDA support) ---
FROM nvidia/cuda:12.1-runtime-ubuntu22.04 as gpu

# Set environment
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# Install Python 3.11
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3.11-dev \
    python3-pip \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.11 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 && \
    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install PyTorch with CUDA
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu121

COPY . .

# Create directories
RUN mkdir -p /app/data /app/logs

EXPOSE 8000 9090

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
