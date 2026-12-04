# syntax=docker/dockerfile:1
# Reproducible environment for count-my-baseball.
# Base: PyTorch 2.7.1 + CUDA 12.6 (cu126 wheels still ship sm_50..sm_90, so Pascal TITAN Xp works;
# cu128+ wheels dropped Maxwell/Pascal/Volta - do not bump the base casually).
FROM pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime

ARG USERNAME=dev
ARG UID=1000
ARG GID=1000
ARG INSTALL_TEX=1

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/workspace/.cache/huggingface \
    TORCH_HOME=/workspace/.cache/torch

# System packages (+ optional TeX Live for building the CVPR paper inside the container)
RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl ca-certificates build-essential sudo libglib2.0-0 libgl1 \
    && if [ "$INSTALL_TEX" = "1" ]; then apt-get install -y --no-install-recommends \
        texlive-latex-base texlive-latex-recommended texlive-latex-extra \
        texlive-fonts-recommended texlive-bibtex-extra texlive-science latexmk ; fi \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && rm /tmp/requirements.txt

# Non-root user matching the host uid/gid so bind-mounted files keep their ownership.
RUN groupadd -g ${GID} ${USERNAME} \
    && useradd -m -u ${UID} -g ${GID} -s /bin/bash ${USERNAME} \
    && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
    && mkdir -p /workspace && chown ${UID}:${GID} /workspace

USER ${USERNAME}
WORKDIR /workspace
ENV PATH=/home/${USERNAME}/.local/bin:${PATH}
CMD ["/bin/bash"]
