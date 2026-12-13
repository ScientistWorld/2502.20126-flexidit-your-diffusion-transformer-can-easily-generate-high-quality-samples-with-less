#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# Use: uv pip install --system <packages>

set -e

# torch / torchvision: model, sampler, FID Inception backbone
# pytorch-fid: the standard FID Inception network definition (weights are
#   fetched by scripts/download.sh and loaded from data/downloads/)
uv pip install --system \
  torch==2.4.1 torchvision==0.19.1 numpy==1.26.4 scipy==1.13.1 pillow==10.4.0 pytorch-fid==0.3.0
