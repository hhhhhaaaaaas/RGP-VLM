"""Evaluate an image baseline selected by validation; never optimize on test."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import ImageRecords, image_transform, read_records, sha256
from .metrics import save_predictions
from .train import make_network, predict, atomic_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    assert checkpoint['model'] in ['resnet50', 'convnext_tiny']
    model = make_network(checkpoint['model'], pretrained=False)
    model.load_state_dict(checkpoint['state_dict'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    records = read_records(args.data, args.split)
    loader = DataLoader(ImageRecords(args.data, records, image_transform()), batch_size=64,
                        shuffle=False, num_workers=4, pin_memory=True)
    probabilities, loss = predict(model, loader, device)
    metrics = save_predictions(args.output, records, probabilities, args.split)
    atomic_json(args.output / 'evaluation.json', dict(checkpoint_sha256=sha256(args.checkpoint),
                split_sha256=sha256(args.data / f'{args.split}.json'), loss=loss, metrics=metrics))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
