#!/usr/bin/env bash
set -Eeuo pipefail

base="${DATA_ROOT:-/root/autodl-tmp}"
transfer="$base/transfer"
voc="$base/YOLO-Master/runs/paper/crossdataset/job-autodl-voc-baselines-20303"
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
job="$base/coco-after-voc/job"
data="$base/datasets/coco2017-train5k"
archive=research/experiments/autodl-coco2017-train5k-s0
native=(master-n yolo12-n)
cached=(cache-reuse-c1-int8 loffta-c2-n005 frofa-c2-d01 vit-adapter-cache25 transport25 detail25)
failed=()

mkdir -p "$transfer" "$base/tmp" "$job"
exec 9>"$transfer/coco-after-voc.lock"
flock -n 9 || { echo 'COCO queue is already running.' >&2; exit 1; }

status() {
    printf '%s\n' "$*" > "$job/status.tmp"
    mv -f -- "$job/status.tmp" "$job/status.txt"
}

phase=wait-voc
trap 'code=$?; status "FAILED phase=$phase exit=$code line=$LINENO"' ERR
echo "COCO_JOB=$job"
previous=''
while :; do
    voc_status=$(cat "$voc/status.txt" 2>/dev/null || echo 'status unavailable')
    if [[ "$voc_status" == "SUCCEEDED 3/3 baselines committed"* ]] &&
        flock -n "$transfer/voc-baselines.lock" true; then
        for method in cache-reuse-c1-int8 loffta-c2-n005 vit-adapter-cache25; do
            test -s "$voc/train/$method-s0/DONE"
            test -s "$voc/bundles/$method/completion.json"
        done
        break
    fi
    status "WAITING_VOC $voc_status"
    if [[ "$voc_status" != "$previous" ]]; then
        echo "WAITING_VOC $voc_status"
        previous="$voc_status"
    fi
    sleep 45
done

phase=environment
status "RUNNING $phase"
source "$transfer/env.sh"
export TMPDIR="$base/tmp" CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$repo"
if ! git var GIT_AUTHOR_IDENT >/dev/null 2>&1 || ! git var GIT_COMMITTER_IDENT >/dev/null 2>&1; then
    export GIT_AUTHOR_NAME='YOLO-Master Experiments' GIT_COMMITTER_NAME='YOLO-Master Experiments'
    export GIT_AUTHOR_EMAIL='yolo-master-experiments@localhost' GIT_COMMITTER_EMAIL='yolo-master-experiments@localhost'
fi
suite=(python -u -m online_experiments.coco_train5k_suite)
manifest="$data/dataset-manifest.json"
identity="$job/teacher-identity.json"
if [[ -e "$identity" ]]; then
    cmp -- "$voc/teacher-identity.json" "$identity"
else
    cp -- "$voc/teacher-identity.json" "$identity"
fi

phase=prepare-coco
status "RUNNING $phase"
"${suite[@]}" prepare --root "$data"
mkdir -p "$archive"
cp -- "$data/split.json" "$archive/split.json"
git add -f -- "$archive/split.json"
if ! git diff --cached --quiet -- "$archive/split.json"; then
    git commit --only -m 'research: record the fixed COCO train5k and val2017 image IDs' -- "$archive/split.json"
fi

archive_run() {
    local method=$1 run=$2 destination="$archive/$1"
    mkdir -p "$destination"
    cp -- "$run"/{args,metrics,summary,environment,initialization,endpoint}.json "$destination/"
    cp -- "$run"/coco-per-{class,area}.csv "$destination/"
    if [[ -f "$run/results.csv" ]]; then
        cp -- "$run/results.csv" "$destination/"
    fi
    git add -f -- "$destination"
    if ! git diff --cached --quiet -- "$destination"; then
        git commit --only -m "research: archive COCO train5k $method seed 0" -- "$destination"
    fi
    if ! GIT_TERMINAL_PROMPT=0 timeout 45 git push -u origin HEAD; then
        echo "GIT_PUSH_PENDING $method"
    fi
}

phase=prepare-native
status "RUNNING $phase"
prepared="$job/native-data"
"${suite[@]}" native prepare --dataset-manifest "$manifest" --output "$prepared"
for method in "${native[@]}"; do
    run="$job/train/$method-s0"
    phase="train-$method"
    status "RUNNING $phase"
    if ! "${suite[@]}" native train --dataset-manifest "$manifest" --prepared "$prepared" \
        --method "$method" --output "$run" >> "$job/train-$method.log" 2>&1; then
        echo "FAILED $method: $job/train-$method.log"
        failed+=("$method")
        continue
    fi
    phase="archive-$method"
    status "RUNNING $phase"
    archive_run "$method" "$run"
done

phase=build-coco-cache
status "RUNNING $phase"
"${suite[@]}" cached snapshot --job "$job" --manifest "$manifest" --identity "$identity"
"${suite[@]}" cached cache --job "$job" --build-batch 8
for method in "${cached[@]}"; do
    run="$job/train/$method-s0"
    phase="train-$method"
    status "RUNNING $phase"
    if ! "${suite[@]}" cached train --job "$job" --method "$method" --seed 0 >> "$job/train-$method.log" 2>&1; then
        echo "FAILED $method: $job/train-$method.log"
        failed+=("$method")
        continue
    fi
    phase="archive-$method"
    status "RUNNING $phase"
    archive_run "$method" "$run"
done

phase=finish
if (( ${#failed[@]} )); then
    status "FAILED cases=${failed[*]}"
    exit 1
fi
if GIT_TERMINAL_PROMPT=0 timeout 45 git push -u origin HEAD; then
    status 'SUCCEEDED 8/8 committed and pushed'
else
    status 'SUCCEEDED 8/8 committed; Git push pending'
fi
