"""Launch the upload UI and API; models and weights remain on the inference server."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pipeline.example.yaml")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()
    os.environ["RGP_CONFIG"] = str(args.config.resolve())
    import uvicorn
    uvicorn.run("courtroom_bench.pipeline.api:create_app", factory=True, host=args.host, port=args.port, workers=1)
