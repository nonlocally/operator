# syntax=docker/dockerfile:1.7
# Curated, non-root GPU training & sampling service image (`nlop-train`) for
# running `nlop-service --engine torch` and batch `nlop-*` workflows inside
# Propagator (`--read-only` rootfs) or local GPU containers.
#
# Reproducible digest-pinned build examples:
#   docker build -f deploy/nlop-train.Dockerfile \
#     --build-arg BASE_IMAGE=pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime@sha256:<digest> \
#     -t nlop-train:cu128 .
#
#   docker build -f deploy/nlop-train.Dockerfile \
#     --build-arg BASE_IMAGE=pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime@sha256:<digest> \
#     -t nlop-train:cu124 .

ARG BASE_IMAGE=pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime
FROM ${BASE_IMAGE}

ARG NLOP_UID=10001
ARG NLOP_GID=10001
ARG INSTALL_EXTRAS=train

LABEL org.opencontainers.image.title="nlop-train" \
      org.opencontainers.image.description="Nonlocally Operator LoRA training and sampling service image" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.source="https://github.com/nonlocally/operator"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    WANDB_DISABLE_CODE=true \
    WANDB_DISABLE_GIT=true \
    XDG_CACHE_HOME=/tmp/.cache \
    HF_HOME=/tmp/hf \
    TORCH_HOME=/tmp/torch \
    TRITON_CACHE_DIR=/tmp/triton \
    NLOP_CHECKPOINT_DIR=/workspace/checkpoints \
    NLOP_UDS_PATH=/run/nlprop/service.sock

# Create dedicated non-root user and Propagator writable mountpoints (/workspace, /output, /run/nlprop).
RUN groupadd --gid "${NLOP_GID}" --system nlop \
    && useradd --uid "${NLOP_UID}" --gid "${NLOP_GID}" --system --create-home --home-dir /home/nlop --shell /usr/sbin/nologin nlop \
    && install -d -m 0700 -o "${NLOP_UID}" -g "${NLOP_GID}" /run/nlprop \
    && install -d -m 0700 -o "${NLOP_UID}" -g "${NLOP_GID}" /workspace \
    && install -d -m 0700 -o "${NLOP_UID}" -g "${NLOP_GID}" /workspace/checkpoints \
    && install -d -m 0700 -o "${NLOP_UID}" -g "${NLOP_GID}" /output \
    && install -d -m 0755 -o "${NLOP_UID}" -g "${NLOP_GID}" /opt/nlop

WORKDIR /opt/nlop

# Copy only packaging metadata and package source for reproducible installs.
COPY --chown=${NLOP_UID}:${NLOP_GID} pyproject.toml LICENSE README.md ./
COPY --chown=${NLOP_UID}:${NLOP_GID} src ./src

# Install nonlocally-operator with GPU training extras without pulling duplicate torch wheels
# when the base image already provides CUDA PyTorch.
RUN python3 -m pip install --no-cache-dir ".[${INSTALL_EXTRAS}]" \
    && python3 -c "import nlop, nlop.service.torch_engine"

USER ${NLOP_UID}:${NLOP_GID}

# No hard ENTRYPOINT so Propagator can invoke either the default `nlop-service`
# session command or batch workflows (`nlop-sft`, `nlop-rl`, `nlop-node-grpo`).
CMD ["nlop-service", "--uds-path", "/run/nlprop/service.sock", "--checkpoint-dir", "/workspace/checkpoints", "--engine", "torch"]
