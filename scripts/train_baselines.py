"""Reproduce the validation-selected recipes sequentially on one chosen GPU."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['resnet50', 'resnet50_pose_mlp', 'clip_linear', 'rtmpose_mlp']


def run(command, env):
    print(' '.join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), env=env, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    parser.add_argument('--data', type=Path, default=ROOT / 'datasets/courtroom_v1')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/baselines')
    parser.add_argument('--cache', type=Path, default=ROOT / 'cache')
    args = parser.parse_args()
    env = os.environ.copy()
    env.setdefault('COURTROOM_PRETRAINED', str(ROOT / 'pretrained'))
    for model in args.models:
        common = [sys.executable, '-u', '-m', 'courtroom_bench.train', '--model', model,
                  '--data', args.data, '--cache', args.cache, '--seed', 42]
        if model in ['clip_linear', 'rtmpose_mlp', 'resnet50_pose_mlp']:
            run(common + ['--output', args.output / model], env)
            continue
        candidates = {}
        for recipe, extra in [('uniform', []), ('differential', ['--learning-rate', '0.00001', '--head-learning-rate', '0.001'])]:
            folder = args.output / 'candidates' / model / recipe
            run(common + ['--output', folder, '--validation-only'] + extra, env)
            manifest = json.loads((folder / 'manifest.json').read_text())
            metric = json.loads((folder / 'val_metrics.json').read_text())['overall']
            history = json.loads((folder / 'history.json').read_text())
            val_loss = next(r['val_loss'] for r in history if r['epoch'] == manifest['best_epoch'])
            candidates[recipe] = dict(folder=str(folder), score=metric['mean_task_macro_f1'], val_loss=val_loss)
        winner = max(candidates, key=lambda k: (candidates[k]['score'], -candidates[k]['val_loss']))
        selected = args.output / model
        shutil.copytree(candidates[winner]['folder'], selected, dirs_exist_ok=True)
        (selected / 'recipe_selection.json').write_text(json.dumps(dict(selected=winner, candidates=candidates,
                        test_used_for_selection=False), indent=2))
        run([sys.executable, '-m', 'courtroom_bench.evaluate', '--checkpoint', selected / 'best.pt',
             '--data', args.data, '--output', selected], env)


if __name__ == '__main__':
    main()
