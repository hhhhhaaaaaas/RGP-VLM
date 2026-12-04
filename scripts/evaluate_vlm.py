"""Portable manifest wrapper around the evaluator used in the recorded runs."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base-model', required=True, help='Local model directory or official Hugging Face ID')
    p.add_argument('--adapter', type=Path, required=True)
    p.add_argument('--data', type=Path, default=ROOT / 'datasets/courtroom_v1')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu-uuids', nargs='+', required=True, help='One or two GPU UUIDs, in CUDA_VISIBLE_DEVICES order')
    p.add_argument('--split', choices=['val', 'test'], default='test')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    hashes = {s: sha(a.data / f'{s}.json') for s in ['train', 'val', 'test']}
    manifest = dict(dataset=str(a.data.resolve()), split=a.split, split_hashes=hashes,
                    gpu_uuids=a.gpu_uuids, initial_adapter='lora', jobs=['base', 'lora'],
                    checkpoints=[dict(name='lora', path=str(a.adapter.resolve()),
                                      adapter_sha256=sha(a.adapter / 'adapter_model.safetensors'))],
                    configuration=dict(model_name_or_path=a.base_model, template='qwen3_vl_nothink',
                    infer_dtype='bfloat16', image_max_pixels=589824, flash_attn='sdpa', stage='sft',
                    finetuning_type='lora', do_sample=False, num_beams=1, max_new_tokens=64,
                    repetition_penalty=1.), batch_size=8, perform_selection=False, seed=42)
    path = a.output / 'run_manifest.json'
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = ','.join(a.gpu_uuids)
    subprocess.run([sys.executable, str(ROOT / 'scripts/vlm/evaluate_models.py'), '--manifest', str(path)],
                    env=env, check=True)


if __name__ == '__main__':
    main()
