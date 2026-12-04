"""Verify YOLO image/label pairs, published hashes and original class counts."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def verify(root):
    root = Path(root)
    card = json.loads((root / "dataset_card.json").read_text(encoding="utf-8"))
    names = {int(key): value for key, value in card["class_names"].items()}
    with (root / "checksums.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    images, labels = set(), set()
    boxes = {split: Counter() for split in card["splits"]}
    counts = Counter()
    split_hashes = {split: set() for split in card["splits"]}
    for row in rows:
        split = row["split"]
        for key, seen in [("image", images), ("label", labels)]:
            relative = Path(row[key])
            if relative.is_absolute() or ".." in relative.parts or row[key] in seen:
                raise ValueError("Unsafe or repeated manifest path")
            seen.add(row[key])
            path = root / relative
            data = path.read_bytes()
            if len(data) != int(row[key + "_bytes"]) or hashlib.sha256(data).hexdigest() != row[key + "_sha256"]:
                raise ValueError(f"Hash mismatch or unresolved LFS pointer: {row[key]}")
        if Path(row["image"]).stem != Path(row["label"]).stem:
            raise ValueError("Image and label stems differ")
        for line in (root / row["label"]).read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5:
                raise ValueError("Expected one class ID and four YOLO coordinates")
            category, coords = int(fields[0]), list(map(float, fields[1:]))
            if category not in names or any(not math.isfinite(x) or not 0 <= x <= 1 for x in coords) or min(coords[2:]) <= 0:
                raise ValueError("Invalid YOLO class or normalized coordinates")
            boxes[split][names[category]] += 1
        counts[split] += 1
        split_hashes[split].add(row["image_sha256"])
    for key, seen in [("images", images), ("labels", labels)]:
        actual = {p.relative_to(root).as_posix() for p in (root / key).rglob("*") if p.is_file()}
        if actual != seen:
            raise ValueError("Dataset files and checksum manifest differ")
    for split, expected in card["splits"].items():
        if counts[split] != expected["images"] or dict(boxes[split]) != expected["boxes_per_class"]:
            raise ValueError("Split/class counts do not match the dataset card")
        print(f"{split}: {counts[split]} image/label pairs; {sum(boxes[split].values()):,} boxes; hashes and labels verified.")
    overlap = len(split_hashes["train"] & split_hashes["val"])
    print(f"Verified {len(rows)} pairs. Exact image hashes shared between train/val: {overlap}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[2] / "datasets/camera_tiles_v1")
    verify(parser.parse_args().data)
