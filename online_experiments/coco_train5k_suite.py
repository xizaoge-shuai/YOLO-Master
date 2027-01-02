"""Run the existing native and cached detection suites on one COCO train5k split."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from online_experiments import crossdataset_suite as cache
from online_experiments.prepare_coco_train5k import COUNTS, DATASET, prepare

ENDPOINT = "COCO train2017 fixed subset of 5000; full val2017; final epoch 100; AP over 0:100"


def validate_manifest(meta):
    if (meta.get("schema"), meta.get("dataset"), meta.get("nc")) != ("detection-dataset-v1", DATASET, 80):
        raise ValueError("Expected the COCO train5k manifest with 80 classes")
    names, categories = meta["class_names"], meta["category_ids"]
    if len(set(names)) != 80 or len(names) != 80 or len(categories) != 80 or categories != sorted(set(categories)):
        raise ValueError("Invalid native COCO category mapping")
    if {key: len(value) for key, value in meta["splits"].items()} != COUNTS:
        raise ValueError("Expected 5000 train2017 and 5000 val2017 images")
    seen, image_hashes = set(), {}
    for split, samples in meta["splits"].items():
        source_split = "train" if split == "train" else "val"
        for sample in samples:
            native_id, sample_id = sample["native_image_id"], sample["sample_id"]
            if native_id in seen or sample_id != f"coco2017-{source_split}-{native_id:012d}":
                raise ValueError(f"Overlapping or invalid COCO image ID: {sample_id}")
            seen.add(native_id)
            digest = sample["image_sha256"]
            if image_hashes.setdefault(digest, split) != split:
                raise ValueError(f"Identical JPEG bytes across COCO train and validation: {sample_id}")
            width, height = sample["width"], sample["height"]
            if width < 1 or height < 1:
                raise ValueError(f"Invalid COCO dimensions: {sample_id}")
            for obj in sample["objects"]:
                x0, y0, x1, y1 = obj["bbox_xyxy0_half_open"]
                if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or not (
                    0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height and 0 <= obj["category_id"] < 80
                ):
                    raise ValueError(f"Invalid COCO training target: {sample_id}")
    return meta


def evaluate(meta, predictions, output, root):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    from online_experiments import complete_metric_bundle as bundle

    image_ids = {sample["sample_id"]: sample["native_image_id"] for sample in meta["splits"]["test"]}
    categories, names = meta["category_ids"], meta["class_names"]
    annotation_file = cache.resolve_input(root, meta["evaluation_file"])
    if cache.sha(annotation_file) != meta["evaluation_sha256"]:
        raise RuntimeError("Original COCO validation annotations changed")
    gt = COCO(str(annotation_file))
    if set(gt.getImgIds()) != set(image_ids.values()) or sorted(gt.getCatIds()) != categories:
        raise RuntimeError("Prediction protocol disagrees with the full native COCO evaluation split")
    detections = []
    for row in predictions:
        x0, y0, x1, y1 = row["bbox_xyxy0_half_open"]
        detections.append({
            "image_id": image_ids[row["sample_id"]], "category_id": categories[row["category_id"]],
            "bbox": [x0, y0, x1 - x0, y1 - y0], "score": row["score"],
        })
    if detections:
        dt = gt.loadRes(detections)
    else:
        dt = COCO()
        dt.dataset = {**gt.dataset, "annotations": []}
        dt.createIndex()
    evaluator = COCOeval(gt, dt, "bbox")
    evaluator.params.maxDets = list(bundle.MAX_DETS)
    evaluator.evaluate()
    evaluator.accumulate()
    metrics, class_rows, area_rows, pr_rows = bundle.extract(evaluator, names)
    bundle.write_csv(output / "coco-per-class.csv", class_rows)
    bundle.write_csv(output / "coco-per-area.csv", area_rows)
    bundle.write_csv(output / "coco-pr.csv", pr_rows)
    return {"by_max_detections": metrics, "primary_max_det": 100, "evaluated_images": len(image_ids),
            "scale": "0-100", "protocol": ENDPOINT, "official_val_annotations_sha256": meta["evaluation_sha256"]}


def score_final(batches, predictions, output):
    root = Path(batches.provenance["manifest"]).parent
    result = {"primary": evaluate(batches.meta, predictions, output, root), "endpoint": ENDPOINT}
    cache.dump(output / "metrics.json", result)
    return result


def run_native(arguments):
    from online_experiments import direct_baseline_suite as native

    native.VERSION = "native-coco2017-train5k-v1"
    native.source_snapshot = cache.source_snapshot
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "train"))
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--method", choices=tuple(native.MODELS))
    parser.add_argument("--device", default="0")
    args = parser.parse_args(arguments)
    if args.action == "prepare":
        native.prepare(args.dataset_manifest, args.output)
        return
    if args.prepared is None or args.method is None:
        parser.error("train requires --prepared and --method")
    meta = cache.read(args.dataset_manifest)
    root = args.dataset_manifest.resolve().parent

    def native_score(samples, predictions, names, output):
        return evaluate(meta, predictions, output, root)

    native.scoring.evaluate_coco = native_score
    native.train(args)


def main():
    cache.VERSION = "cached-coco2017-train5k-v1"
    cache.COUNTS[DATASET] = COUNTS
    cache.validate_manifest = validate_manifest
    cache.score_final = score_final
    backend, *arguments = sys.argv[1:] or [""]
    if backend == "prepare":
        parser = argparse.ArgumentParser()
        parser.add_argument("--root", type=Path, required=True)
        print(prepare(parser.parse_args(arguments).root, validate_manifest))
    elif backend == "native":
        run_native(arguments)
    elif backend == "cached":
        sys.argv = [sys.argv[0], *arguments]
        cache.main()
    else:
        raise SystemExit("Usage: python -m online_experiments.coco_train5k_suite {prepare,native,cached} ...")


if __name__ == "__main__":
    main()
