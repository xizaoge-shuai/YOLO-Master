"""Rebuild the archived full-SKU protocol and run its missing seed-0 endpoint."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
WORK = REPO.parent
DATA = WORK / "data"
LOGS = WORK / "logs"
JOB = REPO / "runs/paper/crossdataset/job-yang109-sku110k-detail25"
METHOD = "detail25"
REVISION = "fc6921f7a0b44d5b33ab4482cfed5443db6ccd81"
IDENTITY = {
    "model_id": "Tooony133/dinov3-vits16-pretrain-lvd1689m",
    "revision": REVISION,
    "imgsz": 640,
    "layers": [3, 7, 11],
    "preprocess_fingerprint": "9f434ea794578d365c24fdc7e7aeecf19afa4df56a9af4f5376a1fb44a852bc2",
}
TEACHER_FILES = {
    "config.json": "9481247be9f95a134a5599402b4bfc838eecdf9a7fffbf4debd1c70ec213898b",
    "model.safetensors": "4610ad75edef83e75afdebf162d148dc628045ea6cbb83d67d4708c709c4f91d",
}
PREPARE = "research/checks/sku-preparation-recovery-20261110/prepare_sku_official_bounds.py"
ARCHIVED_SOURCE = {
    PREPARE: "6ed65a75209568488525571797aba95b1c36be4ae301c6711758f5a3a52454fa",
    "online_experiments/crossdataset_suite.py": "8c00629b54bd8c150c6337b9d3b28bef716e6d0cac63dcbe3b792d54d463fd42",
    "online_experiments/sku_official_loader_suite.py": "ca3c464f654f0349f71b8a6c110447ecde0dc3fb6863fb421d43ad414ddcbf11",
    "online_experiments/replication_suite.py": "5735712a6ac4619c531376072afb0bdb6c478604f889eb11c89442f83afac5d4",
    "online_experiments/full_visdrone_data.py": "c55f240e72b2f65326ea464e088c3c30bc167375fa286d89743466d25c9bc0d6",
    "scripts/d1_train_cached_detector.py": "0973a39944f29b062e6e6a662cb64ef0f1241f5336f6529d96857ee1ecfe0009",
}
DATA_MANIFEST_SHA256 = "af5af57b34e9c2f2c4a755a7b25c79bae1d0f00bb4330549ace824903066fe87"
EVALUATION_SHA256 = "9b80092a1939eff554af3f5d6f0da2b8b3c2137742346272c220111bf2676b86"

sys.path.insert(0, str(REPO))
from online_experiments import crossdataset_suite as suite
from online_experiments.sku_official_loader_suite import checked_decoder_evidence


def run_suite():
    from PIL import ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    decoder = checked_decoder_evidence()
    source_snapshot = suite.source_snapshot
    load_dataset = suite.load_dataset

    def snapshot():
        record = source_snapshot()
        for evidence in (decoder["strict_decode_evidence"], decoder["tolerant_decode_evidence"]):
            record["source_sha256"][Path(evidence["file"]).relative_to(REPO).as_posix()] = evidence["sha256"]
        return dict(record, sku_image_decoder=decoder, archived_core_sha256=ARCHIVED_SOURCE)

    def load_sku(path, **kwargs):
        if suite.sha(path) != DATA_MANIFEST_SHA256:
            raise RuntimeError("SKU metadata differs from the archived baseline manifest")
        return load_dataset(path, **kwargs)

    suite.VERSION = "crossdataset-sku-official-loader-v2"
    suite.source_snapshot = snapshot
    suite.load_dataset = load_sku
    del sys.argv[1]
    suite.main()


def status(message):
    temporary = LOGS / "pipeline-status.tmp"
    temporary.write_text(message + "\n")
    temporary.replace(LOGS / "pipeline-status.txt")
    print(message, flush=True)


def python_stage(phase, *args, gpu=False):
    status(f"RUNNING {phase}")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0" if gpu else "")
    with (LOGS / f"{phase}.log").open("a") as log:
        subprocess.run([sys.executable, "-u", *map(str, args)], cwd=REPO, env=env,
                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    from online_experiments.crossdataset_campaign import archive_case, job_lock
    from online_experiments.metric_bundle_campaign import verify_bundle
    from online_experiments.replication_campaign import push

    LOGS.mkdir(parents=True, exist_ok=True)
    JOB.mkdir(parents=True, exist_ok=True)
    with job_lock(JOB):
        status("CHECKING pinned code and teacher")
        for path, digest in ARCHIVED_SOURCE.items():
            if suite.sha(REPO / path) != digest:
                raise RuntimeError(f"Training or preparation source differs from archived SKU: {path}")
        snapshot = Path(os.environ["HF_HOME"]) / "hub" / ("models--" + IDENTITY["model_id"].replace("/", "--"))
        snapshot = snapshot / "snapshots" / REVISION
        for path, digest in TEACHER_FILES.items():
            if suite.sha(snapshot / path) != digest:
                raise RuntimeError(f"Pinned DINOv3 file differs: {path}")
        checked_decoder_evidence()

        archive_status = LOGS / "download-status.txt"
        while archive_status.read_text().strip() != "READY archive":
            if "FAILED" in archive_status.read_text():
                raise RuntimeError("Download failed; resume the partial archive before restarting this queue")
            status("WAITING_DOWNLOAD SKU110K_fixed.tar.gz")
            time.sleep(60)

        manifest = DATA / "dataset-manifest.json"
        if not (DATA / "complete.json").is_file():
            python_stage("prepare-sku", PREPARE, "--dataset", "sku110k", "--root", DATA, "--offline")
        if suite.sha(manifest) != DATA_MANIFEST_SHA256 or suite.sha(DATA / "evaluation/test.json") != EVALUATION_SHA256:
            raise RuntimeError("Rebuilt SKU input manifest or evaluation JSON differs from the completed baselines")

        identity = JOB / "identity.json"
        if not identity.exists():
            suite.dump(identity, IDENTITY)
        suite_entry = [__file__, "suite"]
        python_stage("snapshot", *suite_entry, "snapshot", "--job", JOB, "--manifest", manifest, "--identity", identity)
        python_stage("build-cache", *suite_entry, "cache", "--job", JOB, "--build-batch", "8", gpu=True)
        python_stage("train-detail25", *suite_entry, "train", "--job", JOB, "--method", METHOD, "--seed", "0", gpu=True)
        output = JOB / "train/detail25-s0"
        bundle = JOB / "bundle"
        if not (bundle / "completion.json").is_file():
            python_stage("metrics", "online_experiments/complete_metric_bundle.py", "--manifest", manifest,
                         "--run", output, "--output", bundle, "--train-log", LOGS / "train-detail25.log",
                         "--provenance", JOB / "provenance.json")
        verify_bundle(bundle)
        archive_case(SimpleNamespace(job=JOB, dataset="sku110k", publish=False), METHOD)
        try:
            push()
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            status(f"SUCCEEDED detail25 committed; push pending ({error})")
        else:
            status("SUCCEEDED detail25 committed and pushed")


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1] == "suite":
        run_suite()
    else:
        try:
            main()
        except Exception as error:
            status(f"FAILED {error}")
            raise
