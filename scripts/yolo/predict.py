"""Run YOLO on courtroom frames and optionally save selected camera-tile crops."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", required=True, help="Input image, image folder or video")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--project", type=Path, default=Path("outputs/yolo_predict"))
    parser.add_argument("--name", default="camera_tiles")
    parser.add_argument("--class-id", nargs="+", type=int, help="Optional class filter; use 1 for judge_clerk")
    parser.add_argument("--save-crop", action="store_true")
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error("Weights must be a local checkpoint")
    from ultralytics import YOLO

    for _ in YOLO(str(args.weights)).predict(
        source=args.source, device=args.device, conf=args.conf,
        project=str(args.project), name=args.name, exist_ok=False,
        classes=args.class_id, save=True, save_txt=True, save_conf=True,
        save_crop=args.save_crop, stream=True,
    ):
        pass


if __name__ == "__main__":
    main()
