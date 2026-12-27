FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3-pip \
    git \
    g++ \
    nodejs \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/bilge9b-code-tuning

COPY requirements.txt requirements-lock.txt ./
RUN python3.11 -m pip install --upgrade pip \
    && python3.11 -m pip install -r requirements.txt pytest

COPY . .

# Default command runs CPU-only sanity verification (compileall, pytest, provenance)
CMD ["bash", "-lc", "python3.11 -m compileall -q src && pytest -q && python3.11 src/provenance.py --verify"]
