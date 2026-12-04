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
different two-class task, so it is excluded. Use the explicit five-class
example configuration and your own private camera-tile annotations instead.

## Installation and data

On the training server, install the project with its YOLO extra:

```bash
pip install -e '.[yolo]'
```

Copy `configs/yolo_camera_tiles.example.yaml` to a local configuration and
set its dataset path. Labels follow the ordinary YOLO detection format:
`class_id center_x center_y width height`, normalized to image dimensions.
The paper describes 454 training and 40 validation images. These real
full-scene detector images and model weights are not published with the
synthetic behavior images. Keep a machine-specific YAML outside the repo.

## Training

After verifying which GPU is free, choose it by UUID, then use visible index 0:

```bash
export CUDA_VISIBLE_DEVICES=GPU-your-confirmed-free-device
python scripts/yolo/train.py --data /private/path/camera_tiles.yaml --device 0
```

The default training recipe follows the stored region run: YOLO11x
pretraining, 80 epochs, batch 16, imgsz 640, optimizer auto, lr0 0.001,
lrf 0.01, weight decay 0.0005, mosaic 0.5 and close_mosaic 20.
The default `yolo11x.pt` is fetched by Ultralytics only when training is
actually launched; pass `--model /server/path/yolo11x.pt` for existing weights.

## Validation / independent testing

```bash
python scripts/yolo/evaluate.py --weights /server/path/best.pt \
  --data /private/path/camera_tiles.yaml --split val --device 0
# Only when the YAML defines a genuinely separate test split:
python scripts/yolo/evaluate.py --weights /server/path/best.pt \
  --data /private/path/camera_tiles.yaml --split test --device 0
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
