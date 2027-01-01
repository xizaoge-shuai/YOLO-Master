#!/usr/bin/env bash
set -Eeuo pipefail

base="${DATA_ROOT:-/root/autodl-tmp}"
transfer="$base/transfer"
repo="$base/YOLO-Master"
dataset="$base/datasets/voc0712"
job="$repo/runs/paper/crossdataset/job-autodl-voc-baselines-20303"
branch=research/autodl-voc-baselines-20303

mkdir -p "$transfer" "$job" "$base/tmp"
exec 9>"$transfer/voc-baselines.lock"
flock -n 9 || { echo 'VOC baseline queue is already running.' >&2; exit 1; }

status() { printf '%s\n' "$*" > "$job/status.txt"; }
trap 'code=$?; status "FAILED exit=$code phase=$phase line=$LINENO"' ERR
phase=environment
status "RUNNING $phase"
source "$transfer/env.sh"
export TMPDIR="$base/tmp" CUDA_VISIBLE_DEVICES=0
cd "$repo"
if [[ $(git branch --show-current) != "$branch" ]]; then
    if git show-ref --verify --quiet "refs/heads/$branch"; then
        git switch "$branch"
    else
        git switch -c "$branch"
    fi
fi
if ! git var GIT_AUTHOR_IDENT >/dev/null 2>&1 || ! git var GIT_COMMITTER_IDENT >/dev/null 2>&1; then
    export GIT_AUTHOR_NAME='YOLO-Master Experiments' GIT_COMMITTER_NAME='YOLO-Master Experiments'
    export GIT_AUTHOR_EMAIL='yolo-master-experiments@localhost' GIT_COMMITTER_EMAIL='yolo-master-experiments@localhost'
fi
launcher=online_experiments/run_autodl_voc_baselines.sh
source_launcher=$(realpath "$0")
if [[ ! -f "$launcher" ]]; then
    cp -- "$source_launcher" "$launcher"
fi
cmp -- "$source_launcher" "$launcher"
if ! git cat-file -e "HEAD:$launcher" 2>/dev/null; then
    git add -- "$launcher"
    git commit --only -m 'research: add AutoDL VOC baseline recovery queue' -- "$launcher"
fi
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0), flush=True)'

phase=teacher
status "RUNNING $phase"
revision=fc6921f7a0b44d5b33ab4482cfed5443db6ccd81
snapshot="$HF_HOME/hub/models--Tooony133--dinov3-vits16-pretrain-lvd1689m/snapshots/$revision"
(
    cd "$snapshot"
    sha256sum --check <<'SHA'
9481247be9f95a134a5599402b4bfc838eecdf9a7fffbf4debd1c70ec213898b  config.json
4610ad75edef83e75afdebf162d148dc628045ea6cbb83d67d4708c709c4f91d  model.safetensors
SHA
    test -s preprocessor_config.json
)
identity="$job/teacher-identity.json"
if [[ ! -f "$identity" ]]; then
    cat > "$identity" <<'JSON'
{
  "model_id": "Tooony133/dinov3-vits16-pretrain-lvd1689m",
  "revision": "fc6921f7a0b44d5b33ab4482cfed5443db6ccd81",
  "imgsz": 640,
  "layers": [3, 7, 11],
  "preprocess_fingerprint": "9f434ea794578d365c24fdc7e7aeecf19afa4df56a9af4f5376a1fb44a852bc2"
}
JSON
fi

phase=prepare-voc
status "RUNNING $phase"
if [[ ! -f "$dataset/complete.json" ]]; then
    python -u online_experiments/prepare_detection_datasets.py --dataset voc0712 --root "$dataset"
fi
manifest="$dataset/dataset-manifest.json"
suite=online_experiments/crossdataset_suite.py

phase=build-cache
status "RUNNING $phase"
python -u "$suite" snapshot --job "$job" --manifest "$manifest" --identity "$identity"
python -u "$suite" cache --job "$job" --build-batch 8

for method in cache-reuse-c1-int8 loffta-c2-n005 vit-adapter-cache25; do
    run="$job/train/$method-s0"
    log="$job/train-$method.log"
    bundle="$job/bundles/$method"
    phase="train-$method"
    status "RUNNING $phase"
    python -u "$suite" train --job "$job" --method "$method" --seed 0 >> "$log" 2>&1
    phase="metrics-$method"
    status "RUNNING $phase"
    if [[ ! -f "$bundle/completion.json" ]]; then
        CUDA_VISIBLE_DEVICES='' python -u online_experiments/complete_metric_bundle.py \
            --manifest "$manifest" --run "$run" --output "$bundle" \
            --train-log "$log" --provenance "$job/provenance.json"
    fi
    phase="archive-$method"
    status "RUNNING $phase"
    python - "$job" "$method" <<'PY'
import sys
from pathlib import Path
from types import SimpleNamespace

from online_experiments.crossdataset_campaign import archive_case
from online_experiments.metric_bundle_campaign import verify_bundle

job, method = Path(sys.argv[1]), sys.argv[2]
verify_bundle(job / "bundles" / method)
print(archive_case(SimpleNamespace(job=job, dataset="voc0712", publish=False), method))
PY
done

if GIT_TERMINAL_PROMPT=0 timeout 90 git push -u origin "$branch"; then
    status 'SUCCEEDED 3/3 baselines committed and pushed'
else
    status 'SUCCEEDED 3/3 baselines committed; Git push pending'
fi
