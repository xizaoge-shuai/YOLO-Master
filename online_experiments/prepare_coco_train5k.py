"""Prepare a fixed COCO train2017 5k subset and intact val2017 ground truth."""

from __future__ import annotations

import hashlib
import re
import subprocess
import threading
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from online_experiments.crossdataset_suite import dump, read, sha

DATASET = "coco2017-train5k"
COUNTS = {"train": 5000, "test": 5000}
SAMPLE_RULE = "lowest SHA256 of coco2017-train5k-seed0:<native_image_id> ranked over all train2017 IDs"
MIRROR = "https://appcenter-deeplearning.sh1a.qingstor.com/dataset/coco"
ARCHIVES = {"annotations_trainval2017.zip": 252907541, "val2017.zip": 815585330}
IMAGE_SOURCES = (
    "https://s3.amazonaws.com/images.cocodataset.org/train2017",
    "https://s3.us-east-1.amazonaws.com/images.cocodataset.org/train2017",
)
SESSION = threading.local()


def download_archive(root, name):
    destination = root / "archives" / name
    partial = destination.with_suffix(".zip.partial")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        if not partial.exists() or partial.stat().st_size != ARCHIVES[name]:
            print(f"DOWNLOAD {name}", flush=True)
            subprocess.run(
                ["curl", "--fail", "--location", "--http1.1", "--noproxy", "*", "--continue-at", "-",
                 "--retry", "8", "--retry-all-errors", "--connect-timeout", "15", "--speed-limit", "1024",
                 "--speed-time", "90", "--output", str(partial), f"{MIRROR}/{name}"], check=True,
            )
        if partial.stat().st_size != ARCHIVES[name] or not zipfile.is_zipfile(partial):
            raise RuntimeError(f"Incomplete COCO archive preserved: {partial}")
        partial.replace(destination)
    if destination.stat().st_size != ARCHIVES[name]:
        raise RuntimeError(f"Unexpected COCO archive size: {destination}")
    return destination


def extract_entries(archive_path, root, names):
    with zipfile.ZipFile(archive_path) as archive:
        for name in names:
            data = archive.read(name)
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                if sha(path) != hashlib.sha256(data).hexdigest():
                    raise RuntimeError(f"Previously extracted COCO file differs: {path}")
                continue
            partial = path.with_suffix(path.suffix + ".partial")
            partial.write_bytes(data)
            partial.replace(path)


def select_train(images):
    ranked = sorted(images, key=lambda item: hashlib.sha256(
        f"coco2017-train5k-seed0:{item['id']}".encode()).digest())
    return sorted(ranked[:COUNTS["train"]], key=lambda item: item["id"])


def check_image(path, image):
    from PIL import Image

    with Image.open(path) as pixels:
        if pixels.format != "JPEG" or pixels.size != (image["width"], image["height"]):
            raise ValueError(f"COCO JPEG header differs from native annotations: {path}")
        pixels.load()


def download_image(image, destination):
    import requests

    path = destination / image["file_name"]
    if path.exists():
        check_image(path, image)
        return
    if not hasattr(SESSION, "http"):
        SESSION.http = requests.Session()
        SESSION.http.trust_env = False
    partial = path.with_suffix(".jpg.partial")
    for attempt in range(6):
        url = f"{IMAGE_SOURCES[attempt % len(IMAGE_SOURCES)]}/{path.name}"
        try:
            with SESSION.http.get(url, timeout=(8, 25), stream=True) as response:
                response.raise_for_status()
                with partial.open("wb") as stream:
                    for chunk in response.iter_content(256 * 1024):
                        stream.write(chunk)
            check_image(partial, image)
            partial.replace(path)
            return
        except (OSError, ValueError, requests.RequestException) as error:
            if attempt == 5:
                raise RuntimeError(f"Cannot download COCO train image {path.name}: {error}") from error
            time.sleep(min(2**attempt, 12))


def objects_for(rows, image, category_to_label):
    objects = []
    for row in rows:
        x, y, w, h = row["bbox"]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(image["width"], x + w), min(image["height"], y + h)
        if x1 > x0 and y1 > y0:
            objects.append({"category_id": category_to_label[row["category_id"]],
                            "bbox_xyxy0_half_open": [x0, y0, x1, y1], "iscrowd": row.get("iscrowd", 0)})
    return objects


def build_split(root, annotations, images, native_split, category_to_label):
    selected = {row["id"] for row in images}
    by_image = defaultdict(list)
    for annotation in annotations:
        if annotation["image_id"] in selected:
            by_image[annotation["image_id"]].append(annotation)
    records = []
    for image in images:
        identity = image["id"]
        path = root / f"{native_split}2017" / image["file_name"]
        check_image(path, image)
        label = root / "labels" / native_split / f"{identity:012d}.json"
        objects = objects_for(by_image[identity], image, category_to_label)
        dump(label, objects)
        records.append({"sample_id": f"coco2017-{native_split}-{identity:012d}", "native_image_id": identity,
                        "image": path.relative_to(root).as_posix(), "label": label.relative_to(root).as_posix(),
                        "image_sha256": sha(path), "label_sha256": sha(label), "width": image["width"],
                        "height": image["height"], "objects": objects})
    return records


def verify_native_ids(images, expected):
    if len(images) != expected or len({row["id"] for row in images}) != expected:
        raise RuntimeError("Official COCO split count or image IDs differ")
    if any(not re.fullmatch(r"[0-9]{12}\.jpg", row["file_name"]) or
           row["file_name"] != f"{row['id']:012d}.jpg" for row in images):
        raise RuntimeError("Unexpected official COCO JPEG file name")


def prepare(root, validate):
    manifest = root / "dataset-manifest.json"
    seal = root / "complete.json"
    if seal.exists():
        if read(seal)["manifest_sha256"] != sha(manifest):
            raise RuntimeError("Sealed COCO subset manifest changed")
        validate(read(manifest))
        return manifest
    native_annotations = ("annotations/instances_train2017.json", "annotations/instances_val2017.json")
    annotations_archive = download_archive(root, "annotations_trainval2017.zip")
    extract_entries(annotations_archive, root, native_annotations)
    train, val = [read(root / name) for name in native_annotations]
    verify_native_ids(train["images"], 118287)
    verify_native_ids(val["images"], COUNTS["test"])
    classes = sorted(train["categories"], key=lambda item: item["id"])
    if len(classes) != 80 or classes != sorted(val["categories"], key=lambda item: item["id"]):
        raise RuntimeError("Official COCO80 category map differs across splits")
    category_ids, names = [row["id"] for row in classes], [row["name"] for row in classes]
    category_to_label = {key: index for index, key in enumerate(category_ids)}
    selected = select_train(train["images"])
    validation = sorted(val["images"], key=lambda row: row["id"])
    split = {"selection": SAMPLE_RULE, "train_sample_ids": [x["id"] for x in selected],
             "val_sample_ids": [x["id"] for x in validation], "train_seed": 0}
    split_path = root / "split.json"
    if split_path.exists() and read(split_path) != split:
        raise RuntimeError("Existing COCO sample selection changed")
    dump(split_path, split)
    val_archive = download_archive(root, "val2017.zip")
    extract_entries(val_archive, root, ["val2017/" + row["file_name"] for row in validation])
    destination = root / "train2017"
    destination.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as workers:
        try:
            for count, _ in enumerate(workers.map(lambda item: download_image(item, destination), selected), 1):
                if count % 250 == 0:
                    print(f"TRAIN2017 selected images {count}/{COUNTS['train']}", flush=True)
        except Exception:
            workers.shutdown(wait=True, cancel_futures=True)
            raise
    splits = {"train": build_split(root, train["annotations"], selected, "train", category_to_label),
              "test": build_split(root, val["annotations"], validation, "val", category_to_label)}
    evaluation = native_annotations[1]
    evaluation_sha = sha(root / evaluation)
    meta = {"schema": "detection-dataset-v1", "dataset": DATASET, "nc": 80, "class_names": names,
            "category_ids": category_ids, "splits": splits, "evaluation_file": evaluation,
            "evaluation_sha256": evaluation_sha, "sampling": SAMPLE_RULE, "split_sha256": sha(split_path),
            "sources": {"archive_mirror": MIRROR, "native_training_images": IMAGE_SOURCES}}
    validate(meta)
    dump(manifest, meta)
    dump(seal, {"manifest_sha256": sha(manifest), "evaluation_sha256": evaluation_sha, "counts": COUNTS})
    return manifest
