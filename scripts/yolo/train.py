"""Fine-tune a YOLO11x camera-tile detector with explicit data and device paths."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="YOLO dataset YAML with train/val paths and class names")
    parser.add_argument("--model", default="yolo11x.pt", help="Official pretrained checkpoint or a server-local path")
    parser.add_argument("--device", default="cpu", help="cpu or visible GPU index, e.g. 0 after setting CUDA_VISIBLE_DEVICES")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", type=Path, default=Path("outputs/yolo"))
    parser.add_argument("--name", default="camera_tiles")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error("Dataset YAML does not exist")
    from ultralytics import YOLO

    # Ultralytics otherwise resolves relative dataset roots under its global
    # datasets_dir. Resolve this repository's root explicitly for portable use.
    from dataset_config import prepare_data_yaml
    data_yaml = prepare_data_yaml(args.data, args.project / "dataset_configs")

    model = YOLO(args.model)
    results = model.train(
        data=str(data_yaml), device=args.device, epochs=args.epochs,
        batch=args.batch, imgsz=args.imgsz, workers=args.workers,
        project=str(args.project), name=args.name, exist_ok=False,
        pretrained=True, optimizer="auto", lr0=0.001, lrf=0.01,
        momentum=0.937, weight_decay=0.0005, seed=0, deterministic=True,
        mosaic=0.5, close_mosaic=20, fliplr=0.5, flipud=0.0,
        mixup=0.0, copy_paste=0.0, val=True, save_period=10,
    )
    print(json.dumps({"save_dir": str(results.save_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
