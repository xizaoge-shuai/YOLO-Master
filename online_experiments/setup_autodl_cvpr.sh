#!/usr/bin/env bash
# Configure an isolated environment without changing SSH authentication or running training.
set -Eeuo pipefail
umask 022
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
TRANSFER="$DATA_ROOT/transfer"
REPO="$DATA_ROOT/YOLO-Master"
CONDA_ROOT="${CONDA_ROOT:-/root/miniconda3}"
CONDA_CHANNEL="${CVPR_CONDA_CHANNEL:-https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge}"
PYPI_INDEX="${CVPR_PYPI_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
TORCH_INDEX="${CVPR_TORCH_INDEX:-https://mirror.sjtu.edu.cn/pytorch-wheels/cu130/}"
SOURCE_BRANCH="${CVPR_SOURCE_BRANCH:-research/paper-baselines-20261107}"
PYTHON="$CONDA_ROOT/envs/yolomaster/bin/python"
mkdir -p "$TRANSFER" "$DATA_ROOT/cache/huggingface" "$DATA_ROOT/datasets" "$DATA_ROOT/tmp"
exec > >(tee -a "$TRANSFER/setup.log") 2>&1
trap 'printf "FAILED line=%s exit=%s\n" "$LINENO" "$?" > "$TRANSFER/setup-status.txt"' ERR
printf 'RUNNING bootstrap\n' > "$TRANSFER/setup-status.txt"
default_proxy=""
if [[ "$SOURCE_BRANCH" == research/paper-baselines-20261107 ]]; then
    default_proxy=http://127.0.0.1:17897
fi
export http_proxy="${http_proxy:-${HTTP_PROXY:-$default_proxy}}"
export https_proxy="${https_proxy:-${HTTPS_PROXY:-$http_proxy}}"
export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
export NO_PROXY=localhost,127.0.0.1,::1 PYTHONNOUSERSITE=1 PIP_NO_CACHE_DIR=1
export HF_HOME="$DATA_ROOT/cache/huggingface" MPLCONFIGDIR="$DATA_ROOT/cache/matplotlib" TZ=Asia/Shanghai
export TMPDIR="$DATA_ROOT/tmp" CONDA_PKGS_DIRS="$DATA_ROOT/cache/conda-pkgs"

direct() {
    env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
        -u all_proxy -u ALL_PROXY NO_PROXY='*' no_proxy='*' "$@"
}

curl -fLsS --retry 3 --connect-timeout 15 --max-time 60 \
    https://github.com/xizaoge-shuai/YOLO-Master -o /dev/null
if [[ ! -x "$CONDA_ROOT/bin/conda" ]]; then
    if [[ -e "$CONDA_ROOT" ]]; then
        printf 'Refusing to overwrite incomplete existing environment: %s\n' "$CONDA_ROOT" >&2
        exit 2
    fi
    installer="$TRANSFER/Miniconda3-py310_26.9.4-0-Linux-x86_64.sh"
    direct curl -fL --retry 4 --retry-delay 3 --connect-timeout 20 --max-time 1800 -C - \
        https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-py310_26.9.4-0-Linux-x86_64.sh \
        -o "$installer"
    printf '258005644606ee77d2ed31bcff9dd14975885f601a1fd55d06e4628d0a047f89  %s\n' "$installer" \
        | sha256sum -c -
    bash "$installer" -b -p "$CONDA_ROOT"
fi
if [[ ! -x "$PYTHON" ]]; then
    printf 'RUNNING create_conda_environment\n' > "$TRANSFER/setup-status.txt"
    direct "$CONDA_ROOT/bin/conda" create -y -n yolomaster --override-channels \
        -c "$CONDA_CHANNEL" python=3.10.20 pip
fi
printf 'RUNNING clone_code\n' > "$TRANSFER/setup-status.txt"
if [[ ! -d "$REPO/.git" ]]; then
    if [[ -e "$REPO" ]]; then
        printf 'Refusing to overwrite existing non-git directory: %s\n' "$REPO" >&2
        exit 3
    fi
    git clone --depth 1 --single-branch --branch "$SOURCE_BRANCH" \
        https://github.com/xizaoge-shuai/YOLO-Master.git "$REPO"
    if [[ "$SOURCE_BRANCH" == research/paper-baselines-20261107 ]]; then
        git -C "$REPO" switch -c research/autodl-migration-20261109
    fi
fi
git -C "$REPO" rev-parse HEAD > "$TRANSFER/source-base-commit.txt"
printf 'RUNNING install_torch\n' > "$TRANSFER/setup-status.txt"
direct "$PYTHON" -m pip install --index-url "$PYPI_INDEX" --upgrade pip setuptools wheel
direct "$PYTHON" -m pip install --index-url "$TORCH_INDEX" --extra-index-url "$PYPI_INDEX" \
    'torch==2.13.0+cu130' 'torchvision==0.28.0+cu130'
printf 'RUNNING install_project_dependencies\n' > "$TRANSFER/setup-status.txt"
direct "$PYTHON" -m pip install --index-url "$PYPI_INDEX" \
    'numpy==2.2.6' 'scipy==1.15.3' 'transformers==5.15.1' \
    opencv-python-headless pillow pandas matplotlib pyyaml requests tqdm psutil \
    pycocotools scikit-learn huggingface_hub safetensors ultralytics-thop polars lap ruff codespell
direct "$PYTHON" -m pip install --index-url "$PYPI_INDEX" --no-deps -e "$REPO"
cat > "$TRANSFER/env.sh" <<EOF
export PATH="$CONDA_ROOT/envs/yolomaster/bin:$CONDA_ROOT/bin:\$PATH"
export PYTHONNOUSERSITE=1
export HF_HOME="$HF_HOME"
export MPLCONFIGDIR="$MPLCONFIGDIR"
export TZ=Asia/Shanghai
export NO_PROXY=localhost,127.0.0.1,::1
EOF
printf 'export http_proxy=%q\nexport https_proxy=%q\nexport HTTP_PROXY=%q\nexport HTTPS_PROXY=%q\n' \
    "$http_proxy" "$https_proxy" "$HTTP_PROXY" "$HTTPS_PROXY" >> "$TRANSFER/env.sh"
"$PYTHON" -m pip freeze > "$TRANSFER/pip-freeze.txt"
"$PYTHON" - "$TRANSFER/environment.json" <<'PY'
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path
import torch
record = {
    "python": platform.python_version(), "torch": torch.__version__, "cuda_build": torch.version.cuda,
    "packages": {name: importlib.metadata.version(name) for name in
                 ("numpy", "scipy", "transformers", "torchvision", "pycocotools")},
    "gpu_inventory": subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True).strip(),
    "verification": "imports and GPU inventory only; no model forward, training or subset evaluation",
}
assert record["python"] == "3.10.20"
assert record["torch"].startswith("2.13.0")
assert record["cuda_build"] == "13.0"
Path(sys.argv[1]).write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record))
PY
printf 'SUCCEEDED environment_and_code\n' > "$TRANSFER/setup-status.txt"
