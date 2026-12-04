"""Resolve a repository-relative YOLO dataset root without global path settings."""
import hashlib
from pathlib import Path


def prepare_data_yaml(source, output):
    import yaml

    source = Path(source).resolve()
    definition = yaml.safe_load(source.read_text(encoding="utf-8"))
    root = Path(definition.get("path", "."))
    if not root.is_absolute():
        # The distributed configs explicitly use paths relative to this repo.
        root = Path(__file__).resolve().parents[2] / root
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"YOLO dataset root is missing: {root}")
    definition["path"] = str(root)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(str(source).encode("utf-8")).hexdigest()[:12]
    target = output / f"{source.stem}_{identity}.yaml"
    target.write_text(yaml.safe_dump(definition, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return target
