"""Upload ordered files to a running RGP-VLM API and save the returned evidence ZIP."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", nargs="+", type=Path, help="Frames in chronological order; files are not automatically sorted")
    parser.add_argument("--url", default="http://127.0.0.1:8010")
    parser.add_argument("--tasks", default="B1,B2,B3,B4,B5,B6,B7,B8")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--interval-ms", type=float, default=500)
    parser.add_argument("--timestamps", type=Path, help="JSON array of actual timestamps; overrides interval")
    parser.add_argument("--output", type=Path, default=Path("outputs/upload_result"))
    args = parser.parse_args()
    import requests

    headers = {"X-API-Key": os.environ["RGP_API_KEY"]} if os.environ.get("RGP_API_KEY") else {}
    timestamps = json.loads(args.timestamps.read_text()) if args.timestamps else [i * args.interval_ms for i in range(len(args.frames))]
    with ExitStack() as stack:
        files = [("files", (p.name, stack.enter_context(p.open("rb")), "application/octet-stream")) for p in args.frames]
        response = requests.post(args.url.rstrip("/") + "/api/analyze", files=files,
                                 data={"timestamps_ms": json.dumps(timestamps), "tasks": args.tasks, "k": args.k},
                                 headers=headers, timeout=(15, 3600))
    response.raise_for_status()
    result = response.json()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    archive = requests.get(args.url.rstrip("/") + result["download_url"], headers=headers, timeout=(15, 120))
    archive.raise_for_status()
    (args.output / "bundle.zip").write_bytes(archive.content)
    print(f"Analyzed {result['frame_count']} frames; {len(result['alerts'])} confirmed alerts. Results: {args.output}")


if __name__ == "__main__":
    main()
