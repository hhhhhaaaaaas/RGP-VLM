# Camera-tile detection dataset

This dataset contains the selected YOLO training and validation images and
box annotations. It is separate from the person-level behavior images in
`datasets/courtroom_v1/`.

| Split | Images | Labels | Annotated boxes |
|---|---:|---:|---:|
| train | 454 | 454 | 2,564 |
| val | 40 | 40 | 228 |

| Class ID | Class | Training boxes | Validation boxes |
|---|---|---:|---:|
| 0 | other | 1,367 | 124 |
| 1 | judge_clerk | 706 | 58 |
| 2 | suspect | 263 | 18 |
| 3 | screen | 117 | 17 |
| 4 | no_signal | 111 | 11 |

Images and labels retain their original bytes and split membership. Original
filenames are replaced by neutral sequential names such as `train_0001.jpg`;
image/label pairs share the same stem. No resizing, augmentation or new split
was applied. The original filename mapping is not published.

The original train/val split contains two exact image hashes in common.
The released split preserves this overlap for reproducibility of the stored
experiment; these validation data are therefore not strictly image-disjoint.
The public image pairs are recorded in `cross_split_duplicates.json`.

Each annotation line uses YOLO detection format:
`class_id center_x center_y width height`, with coordinates normalized to
the image dimensions. `checksums.csv` covers every image and label, while
`dataset_card.json` records the split and class counts.

This 49 MB detector image set is stored directly as Git binary files and
can be browsed/downloaded on GitHub. The larger behavior dataset elsewhere
in the repository still uses Git LFS. Verify this detector set with:

```bash
python scripts/yolo/verify_dataset.py
```

Training and validation commands are documented in `docs/YOLO.md`; the
ready-to-use configuration is `configs/yolo_camera_tiles.yaml`. There is no
independent test split; the 40-image split remains validation data.
No checkpoints or model weights are included. The MIT code license does
not automatically apply to these images and labels; see `DATASET_LICENSE.md`.
