"""Evaluate YOLO detection boxes on an explicitly selected validation/test split."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--project", type=Path, default=Path("outputs/yolo_eval"))
    parser.add_argument("--name", default="camera_tiles")
    args = parser.parse_args()
    if not args.weights.is_file() or not args.data.is_file():
        parser.error("Weights and data YAML must both exist")
    import yaml
    from ultralytics import YOLO

    definition = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    if not definition.get(args.split):
        parser.error(f"Dataset YAML does not define the requested {args.split} split")
    from dataset_config import prepare_data_yaml
    data_yaml = prepare_data_yaml(args.data, args.project / "dataset_configs")
    metrics = YOLO(str(args.weights)).val(
        data=str(data_yaml), split=args.split, device=args.device,
        imgsz=args.imgsz, batch=args.batch, project=str(args.project),
        name=args.name, exist_ok=False, plots=True,
    )
    report = {"split": args.split, "precision": float(metrics.box.mp),
              "recall": float(metrics.box.mr), "map50": float(metrics.box.map50),
              "map50_95": float(metrics.box.map), "classes": metrics.names}
    report_path = Path(metrics.save_dir) / "metrics_summary.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
