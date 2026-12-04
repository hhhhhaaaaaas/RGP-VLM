"""Validate released labels, image hashes and split counts without model dependencies."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def verify(root):
    root = Path(root)
    checksum_rows = list(csv.DictReader((root / "image_checksums.csv").open(encoding="utf-8-sig", newline="")))
    expected = {row["path"]: row for row in checksum_rows}
    if len(expected) != len(checksum_rows):
        raise ValueError("Duplicate checksum paths")
    referenced = set()
    content_by_split = {}
    totals = {"train": (4920, 3117, 2400, 2520), "val": (1040, 690, 400, 640), "test": (1157, 807, 400, 757)}
    for split, counts in totals.items():
        records = json.loads((root / f"{split}.json").read_text(encoding="utf-8"))
        images, labels = set(), Counter()
        for record in records:
            if len(record["images"]) != 1:
                raise ValueError(f"Expected one image per {split} record")
            image = record["images"][0]
            relative = Path(image)
            if relative.is_absolute() or ".." in relative.parts or not image.startswith(f"images/{split}/"):
                raise ValueError(f"Unsafe or mismatched split image path: {image}")
            if image not in expected:
                raise ValueError(f"Image not in checksum manifest: {image}")
            answer = next(message["content"] for message in record["conversations"] if message["role"] == "assistant")
            label = json.loads(answer)["是否违规"]
            if label not in {"有违规", "无违规"}:
                raise ValueError("Unknown binary label")
            labels[label] += 1
            images.add(image)
        actual = (len(records), len(images), labels["有违规"], labels["无违规"])
        if actual != counts:
            raise ValueError(f"Unexpected {split} counts: {actual} != {counts}")
        hashes = set()
        for name in sorted(images):
            path = root / name
            if not path.is_file():
                raise FileNotFoundError(f"Missing image; run git lfs pull: {path}")
            row = expected[name]
            if path.stat().st_size != int(row["bytes"]):
                raise ValueError(f"Image size mismatch (possibly an LFS pointer): {name}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != row["sha256"]:
                raise ValueError(f"Image hash mismatch: {name}")
            hashes.add(digest)
        content_by_split[split] = hashes
        referenced.update(images)
        print(f"{split}: {len(records):,} records; {len(images):,} images; hashes verified.")
    all_images = {p.relative_to(root).as_posix() for p in (root / "images").rglob("*") if p.is_file()}
    if referenced != all_images or referenced != set(expected):
        raise ValueError("Dataset contains extra images, missing references or inconsistent checksums")
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        if content_by_split[a] & content_by_split[b]:
            raise ValueError(f"Identical image bytes occur across {a} and {b}")
    print(f"Verified {len(referenced):,} images. No exact-byte duplicates across splits.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "datasets/courtroom_v1")
    verify(parser.parse_args().data)
