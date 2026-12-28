#!/usr/bin/env bash
# ==============================================================================
# A-SUM (Automatic Scene Understanding Map) Environment Setup Script
#
# Creates a reproducible Conda environment verified for Linux (x86_64) + CUDA 12.x
# with SAM3, IOPaint (MAT), Ovis2-8B (flash-attn), and Jasper embeddings.
#
# Usage:
#   bash setup_env.sh                         # Creates conda env named "asum" (Python 3.11)
#   bash setup_env.sh --name my_asum          # Custom env name
#   bash setup_env.sh --prefix /data/envs/asum # Custom env path (recommended if home disk is small)
#   bash setup_env.sh --python 3.12           # Use Python 3.12 instead of 3.11
#   bash setup_env.sh --skip-flash-attn       # Skip flash-attn (only if using OpenAI for Step 5)
#   bash setup_env.sh --force                 # Overwrite existing environment
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SAM3_DIR="${SCRIPT_DIR}/Src/sam3"

ENV_NAME="asum"
ENV_PREFIX=""
PYTHON_VERSION="3.11"
SKIP_FLASH_ATTN=0
FORCE_RECREATE=0

print_usage() {
    cat <<EOF
Usage: bash setup_env.sh [OPTIONS]

Options:
  --name NAME          Name of the Conda environment to create (default: asum)
  --prefix PATH        Install the Conda environment at a custom directory path
                       (useful on shared servers with limited home directory space;
                       overrides --name)
  --python 3.11|3.12   Python version to install (default: 3.11; recommended because
                       Pillow 9.5.0 has prebuilt wheels for 3.11 with no C compiler needed)
  --skip-flash-attn    Skip installing flash-attn (only choose this if you will NOT use
                       the local Ovis2 model in Step 5 and will use OpenAI API instead)
  --force              Remove and recreate the target environment if it already exists
  -h, --help           Show this help message and exit

Examples:
  bash setup_env.sh
  bash setup_env.sh --prefix /data/myuser/conda_envs/asum
  bash setup_env.sh --name asum_py312 --python 3.12
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --name)
            [[ $# -ge 2 ]] || { echo "Error: --name requires a value."; exit 1; }
            ENV_NAME="$2"
            shift 2
            ;;
        --prefix)
            [[ $# -ge 2 ]] || { echo "Error: --prefix requires a path."; exit 1; }
            ENV_PREFIX="$2"
            shift 2
            ;;
        --python)
            [[ $# -ge 2 ]] || { echo "Error: --python requires 3.11 or 3.12."; exit 1; }
            PYTHON_VERSION="$2"
            shift 2
            ;;
        --skip-flash-attn)
            SKIP_FLASH_ATTN=1
            shift
            ;;
        --force)
            FORCE_RECREATE=1
            shift
            ;;
        -h|--help)
            print_usage
            exit 0
            ;;
        *)
            echo "Error: Unknown option '$1'"
            echo ""
            print_usage
            exit 1
            ;;
    esac
done

# ------------------------------------------------------------------------------
# Preflight checks
# ------------------------------------------------------------------------------
echo "========================================================================"
echo "  A-SUM Environment Setup"
echo "========================================================================"

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
if [[ "${OS_NAME}" != "Linux" || "${ARCH_NAME}" != "x86_64" ]]; then
    echo "Error: This setup script is verified for Linux x86_64 only."
    echo "Detected: ${OS_NAME} (${ARCH_NAME})."
    echo "Note: SAM3 depends on 'decord' and Ovis2 depends on Linux CUDA 'flash-attn' wheels."
    exit 1
fi

case "${PYTHON_VERSION}" in
    3.11)
        PY_TAG="cp311"
        ;;
    3.12)
        PY_TAG="cp312"
        ;;
    *)
        echo "Error: Unsupported --python '${PYTHON_VERSION}'. Please use 3.11 (recommended) or 3.12."
        exit 1
        ;;
esac

if [[ ! -f "${SAM3_DIR}/pyproject.toml" ]]; then
    echo "Error: Could not find bundled SAM3 package at: ${SAM3_DIR}"
    echo "Please keep setup_env.sh inside the ASUM_source_code root directory."
    exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "Error: 'conda' command not found."
    echo "Please install Miniconda first: https://docs.anaconda.com/miniconda/"
    echo "Then restart your terminal and run this script again."
    exit 1
fi

CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh"

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "[Info] Detected NVIDIA GPU(s):"
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | sed 's/^/       /'
    if [[ "${SKIP_FLASH_ATTN}" -eq 0 ]]; then
        MAX_VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sort -nr | head -n 1)"
        if [[ -n "${MAX_VRAM_MB}" && "${MAX_VRAM_MB}" -lt 20000 ]]; then
            echo "[Warning] Max GPU VRAM is ${MAX_VRAM_MB} MiB. Local Ovis2-8B typically requires ~18-24 GB VRAM."
            echo "          You can still finish setup, and switch Step 5 to OpenAI API if you hit out-of-memory errors."
        fi
    fi
else
    echo "[Warning] 'nvidia-smi' not found on this machine (this is normal on HPC login nodes)."
    echo "          Make sure you run A-SUM on a node with an NVIDIA CUDA GPU."
fi

# Determine target conda env specifier
if [[ -n "${ENV_PREFIX}" ]]; then
    TARGET_DISPLAY="${ENV_PREFIX}"
    ACTIVATE_CMD="conda activate ${ENV_PREFIX}"
    if [[ -d "${ENV_PREFIX}" ]]; then
        if [[ "${FORCE_RECREATE}" -eq 1 ]]; then
            echo "[Info] Removing existing environment at ${ENV_PREFIX} (--force)..."
            conda env remove -y -p "${ENV_PREFIX}" || rm -rf "${ENV_PREFIX}"
        else
            echo "Error: Directory already exists: ${ENV_PREFIX}"
            echo "Pass --force to overwrite it, or choose a different --prefix path."
            exit 1
        fi
    fi
else
    TARGET_DISPLAY="${ENV_NAME}"
    ACTIVATE_CMD="conda activate ${ENV_NAME}"
    if conda env list | awk '{print $1}' | grep -Fxq "${ENV_NAME}"; then
        if [[ "${FORCE_RECREATE}" -eq 1 ]]; then
            echo "[Info] Removing existing environment '${ENV_NAME}' (--force)..."
            conda env remove -y -n "${ENV_NAME}"
        else
            echo "Error: Conda environment '${ENV_NAME}' already exists."
            echo "Pass --force to overwrite it, or choose a different name with --name <other_name>."
            exit 1
        fi
    fi
fi

echo ""
echo "Configuration:"
echo "  Target environment : ${TARGET_DISPLAY}"
echo "  Python version     : ${PYTHON_VERSION}"
echo "  Install flash-attn : $([[ "${SKIP_FLASH_ATTN}" -eq 0 ]] && echo "Yes (for local Ovis2-8B)" || echo "No (--skip-flash-attn)")"
echo "  SAM3 path          : ${SAM3_DIR}"
echo "========================================================================"
echo ""

# ------------------------------------------------------------------------------
# Step 1: Create and activate Conda environment
# ------------------------------------------------------------------------------
echo "[Step 1/7] Creating Conda environment (Python ${PYTHON_VERSION})..."
if [[ -n "${ENV_PREFIX}" ]]; then
    conda create -y -p "${ENV_PREFIX}" "python=${PYTHON_VERSION}"
    conda activate "${ENV_PREFIX}"
else
    conda create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}"
    conda activate "${ENV_NAME}"
fi

# ------------------------------------------------------------------------------
# Step 2: Pin setuptools<81 (SAM3 imports pkg_resources, removed in setuptools>=82)
# ------------------------------------------------------------------------------
echo ""
echo "[Step 2/7] Pinning setuptools<81 for SAM3 compatibility..."
pip install "setuptools<81" wheel

# ------------------------------------------------------------------------------
# Step 3: Install PyTorch 2.6.0 + torchvision 0.21.0 (CUDA 12.4)
# ------------------------------------------------------------------------------
echo ""
echo "[Step 3/7] Installing PyTorch 2.6.0 + torchvision 0.21.0 (CUDA 12.4)..."
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# ------------------------------------------------------------------------------
# Step 4: Install IOPaint 1.6.0 FIRST (pins huggingface-hub==0.25.2 & Pillow==9.5.0)
# ------------------------------------------------------------------------------
echo ""
echo "[Step 4/7] Installing IOPaint 1.6.0 (for Step 4 object removal inpainting)..."
pip install iopaint==1.6.0

# ------------------------------------------------------------------------------
# Step 5: Install core pipeline dependencies with compatible version pins
# ------------------------------------------------------------------------------
echo ""
echo "[Step 5/7] Installing compatible transformers, sentence-transformers, and core packages..."
pip install \
    "transformers==4.48.3" \
    "huggingface-hub==0.25.2" \
    "sentence-transformers==4.1.0" \
    "numpy<2" \
    opencv-python \
    pandas \
    scikit-learn \
    tqdm \
    jsonlines \
    natsort \
    openai

# ------------------------------------------------------------------------------
# Step 6: Install bundled SAM3 + its hidden runtime dependencies (decord, pycocotools)
# ------------------------------------------------------------------------------
echo ""
echo "[Step 6/7] Installing bundled SAM3 and its runtime dependencies (decord, pycocotools)..."
pip install -e "${SAM3_DIR}"
pip install decord pycocotools

# ------------------------------------------------------------------------------
# Step 7: Install prebuilt flash-attn 2.7.4.post1 wheel (required for local Ovis2-8B)
# Note: 2.8.3.post2 cxx11abiFALSE wheel has an upstream ABI symbol mismatch bug;
#       2.7.4.post1 is verified compatible with torch 2.6.0+cu124.
# ------------------------------------------------------------------------------
echo ""
if [[ "${SKIP_FLASH_ATTN}" -eq 0 ]]; then
    echo "[Step 7/7] Installing prebuilt flash-attn 2.7.4.post1 wheel for ${PY_TAG} + torch2.6 + cu12..."
    FLASH_ATTN_URL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1%2Bcu12torch2.6cxx11abiFALSE-${PY_TAG}-${PY_TAG}-linux_x86_64.whl"
    pip install "${FLASH_ATTN_URL}"
else
    echo "[Step 7/7] Skipping flash-attn installation (--skip-flash-attn)."
fi

# ------------------------------------------------------------------------------
# Verification
# ------------------------------------------------------------------------------
echo ""
echo "========================================================================"
echo "  Verifying installation..."
echo "========================================================================"

python - "${SKIP_FLASH_ATTN}" <<'PYEOF'
import sys

skip_flash_attn = (sys.argv[1] == "1")

import pkg_resources
import torch
import torchvision
import numpy as np
import cv2
import pandas as pd
import sklearn
import transformers
import huggingface_hub
import sentence_transformers
import openai
import jsonlines
import natsort
import decord
import pycocotools
import sam3
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
import iopaint

print(f"  Python                : {sys.version.split()[0]}")
print(f"  torch                 : {torch.__version__} (CUDA available: {torch.cuda.is_available()})")
print(f"  torchvision           : {torchvision.__version__}")
print(f"  numpy                 : {np.__version__}")
print(f"  transformers          : {transformers.__version__}")
print(f"  huggingface_hub       : {huggingface_hub.__version__}")
print(f"  sentence_transformers : {sentence_transformers.__version__}")
print(f"  sam3                  : {sam3.__file__}")

if not skip_flash_attn:
    import flash_attn
    import flash_attn_2_cuda
    print(f"  flash_attn            : {flash_attn.__version__} (CUDA extension OK)")
else:
    print("  flash_attn            : skipped")

print("  All Python imports succeeded!")
PYEOF

# Verify iopaint CLI loads cleanly (catches flash_attn / diffusers / transformers ABI issues)
iopaint --help >/dev/null
echo "  iopaint CLI           : OK"

# Check for pip dependency conflicts (filter known harmless manylinux2010 tag notice for decord)
PIP_CHECK_OUT="$(pip check 2>&1 || true)"
REAL_CONFLICTS="$(echo "${PIP_CHECK_OUT}" | grep -v "No broken requirements found." | grep -v "decord 0.6.0 is not supported on this platform" | sed '/^[[:space:]]*$/d' || true)"
if [[ -n "${REAL_CONFLICTS}" ]]; then
    echo ""
    echo "[Warning] pip check reported dependency warnings:"
    echo "${REAL_CONFLICTS}"
else
    echo "  pip dependency check  : OK (no conflicts)"
fi

echo ""
echo "========================================================================"
echo "  A-SUM environment setup complete!"
echo "========================================================================"
echo ""
echo "Next steps before running A-SUM:"
echo "  1. Activate the environment:"
echo "       ${ACTIVATE_CMD}"
echo ""
echo "  2. Log in to HuggingFace (required for SAM3 weights; first request access at"
echo "     https://huggingface.co/facebook/sam3 ):"
echo "       huggingface-cli login"
echo ""
echo "  3. Set your OpenAI API key:"
echo "       export OPENAI_API_KEY=\"sk-your-key-here\""
echo ""
echo "  4. Run the bundled 1-image test:"
echo "       cd \"${SCRIPT_DIR}/Src\""
echo "       python auto_SUM.py"
echo "========================================================================"
