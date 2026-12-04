"""Fetch the exact official pretrained assets used by the four baselines."""
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    dest = ROOT / 'pretrained'
    dest.mkdir(exist_ok=True)
    manifest = json.loads((ROOT / 'provenance/weights_manifest.json').read_text())
    for item in manifest:
        path = dest / item['file']
        if not path.is_file():
            temporary = path.with_suffix(path.suffix + '.part')
            urllib.request.urlretrieve(item['url'], temporary)
            temporary.replace(path)
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                h.update(block)
        if h.hexdigest() != item['sha256']:
            raise RuntimeError(f'Hash mismatch: {path}')
        if path.suffix == '.zip':
            with zipfile.ZipFile(path) as z:
                assert z.testzip() is None
                z.extractall(dest / 'rtmpose')
        print(f'Verified: {item["file"]}')


if __name__ == '__main__':
    main()
