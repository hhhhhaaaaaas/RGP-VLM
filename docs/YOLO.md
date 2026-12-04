# YOLO11x camera-tile detector

The detector localizes camera views in composite courtroom frames. It is
separate from the eight behavior classifiers. Its five classes, confirmed
from the server checkpoint metadata without downloading tensors, are:
`other`, `judge_clerk`, `suspect`, `screen` and `no_signal`.

## Source and experiment records

`provenance/yolo_server_20261204/source/` preserves the server's training,
validation and frame-cropping scripts. They contain historical server paths;
use the portable entry points below for new work.

The retained `exp33/args.yaml` and `results.csv` record 80 training epochs,
batch size 16 and 640-pixel inputs. Epoch 64 reports precision 0.94885,
recall 0.93818, mAP50 0.97691 and mAP50:95 0.97068, closely matching the
rounded measurements transcribed into the manuscript. This is a traceability
check against stored logs, not a fresh evaluation of the detector.
Checkpoint metadata records Ultralytics 8.3.220.

The original server `train.py` is reusable and was edited across experiments;
its current default of 100 epochs is not the historical `exp33` run's
80-epoch configuration. The server's current dataset YAML also belongs to a
different two-class task, so it is excluded. Use the five-class
configuration supplied with this repository instead.

## Installation and data

On the training server, install the project with its YOLO extra:

```bash
pip install -e '.[yolo]'
```

The selected detector data are now included in `datasets/camera_tiles_v1/`:
454 training images and 40 validation images, each with a matching label.
Use `configs/yolo_camera_tiles.yaml` from the repository root. Labels follow
the ordinary YOLO detection format:
`class_id center_x center_y width height`, normalized to image dimensions.
The images retain their original resolution and split membership; public
filenames use neutral sequential identifiers. Checksums cover all image
and label bytes. No model weights are included. After `git lfs pull`, run
`python scripts/yolo/verify_dataset.py` to verify this separate detector set.
The source split has two exact image contents shared between train and val;
this is documented in the dataset README and retained with the original split.
For another dataset, copy `configs/yolo_camera_tiles.example.yaml` and set
an absolute dataset root. The portable scripts resolve the distributed
configuration relative to the repository root, without relying on the
Ultralytics global dataset directory.

## Training

After verifying which GPU is free, choose it by UUID, then use visible index 0:

```bash
export CUDA_VISIBLE_DEVICES=GPU-your-confirmed-free-device
python scripts/yolo/train.py --data configs/yolo_camera_tiles.yaml --device 0
```

The default training recipe follows the stored region run: YOLO11x
pretraining, 80 epochs, batch 16, imgsz 640, optimizer auto, lr0 0.001,
lrf 0.01, weight decay 0.0005, mosaic 0.5 and close_mosaic 20.
The default `yolo11x.pt` is fetched by Ultralytics only when training is
actually launched; pass `--model /server/path/yolo11x.pt` for existing weights.

## Validation / independent testing

```bash
python scripts/yolo/evaluate.py --weights /server/path/best.pt \
  --data configs/yolo_camera_tiles.yaml --split val --device 0
# Only when the YAML defines a genuinely separate test split:
python scripts/yolo/evaluate.py --weights /server/path/best.pt \
  --data /your/path/independent_test.yaml --split test --device 0
```

This writes detection precision, recall, mAP50 and mAP50:95 plus plots.
The paper's detector measurements are validation metrics, not behavior
classification accuracy and not an independent detector test result.

## Frame inference and crops

```bash
python scripts/yolo/predict.py --weights /server/path/best.pt \
  --source /private/path/frames --device 0 --class-id 1 --save-crop
```

Class 1 selects the `judge_clerk` view. Omit `--class-id` to retain all classes.
Outputs stay under ignored `outputs/`. CPU is the default device unless
explicitly overridden. No training or inference is automatically started
while preparing or cloning the repository.

Ultralytics retains its own AGPL-3.0 / enterprise licensing; see its upstream
license. The project code license does not replace third-party terms.
