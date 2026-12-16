# Dockerfile
# ESTÁGIO 1: BUILDER - Compila dependências, instala pacote
FROM nvidia/cuda:12.4.1-devel-ubuntu24.04 AS builder

ARG PYTHON_VERSION=3.11
ARG UV_VERSION=0.6.4

# Instalar UV
COPY --from=ghcr.io/astral-sh/uv:${UV_VERSION} /uv /usr/local/bin/uv

# Configurar UV
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_SYSTEM_PYTHON=1

# Instalar Python 3.11
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3.11-dev \
    build-essential git curl \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.11 /usr/bin/python \
    && ln -sf /usr/bin/python3.11 /usr/bin/python3

# Criar venv e instalar dependências (cache layer separado)
WORKDIR /app
COPY pyproject.toml uv.lock ./
ENV VIRTUAL_ENV=/opt/venv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
RUN uv venv --python python3.11 /opt/venv \
    && uv sync --frozen --all-extras --no-install-project

# ---------------------------------------------------------
# ESTÁGIO 2: RUNTIME - Imagem final mínima
# ---------------------------------------------------------
FROM nvidia/cuda:12.4.1-runtime-ubuntu24.04 AS runtime

ENV VIRTUAL_ENV=/opt/venv \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    TORCH_CUDNN_V8_API_ENABLED=1 \
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
    TOKENIZERS_PARALLELISM=false

# Instalar dependências runtime mínimas
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 libglib2.0-0 libsm6 libxext6 libxrender-dev libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.11 /usr/bin/python \
    && ln -sf /usr/bin/python3.11 /usr/bin/python3 \
    && useradd --create-home --shell /bin/bash appuser

# Copiar UV do builder
COPY --from=builder /usr/local/bin/uv /usr/local/bin/uv

# Copiar venv do builder
COPY --from=builder /opt/venv /opt/venv

# Copiar código da aplicação
WORKDIR /app
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser scripts/ ./scripts/
COPY --chown=appuser:appuser configs/ ./configs/
COPY --chown=appuser:appuser pyproject.toml uv.lock ./

# Instalar pacote em modo editável
RUN /usr/local/bin/uv pip install -e . --no-deps

USER appuser

# Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import torch; print('OK')" || exit 1

# Entry point padrão
ENTRYPOINT ["python", "-m", "scripts.train"]
CMD ["--help"]