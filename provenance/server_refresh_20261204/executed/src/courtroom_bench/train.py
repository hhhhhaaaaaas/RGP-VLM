"""Train all four baselines on the SAME observed image/task pairs.

Eight sigmoid heads share an encoder. Loss is evaluated only at the one
annotated task for each record; other tasks are never inferred as negative.
Test labels are read only after checkpoint selection has finished.
"""
import argparse
import copy
import importlib.metadata
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import (ConvNeXt_Tiny_Weights, ResNet50_Weights,
                                convnext_tiny, resnet50)

from .data import TASKS, ImageRecords, UniqueImages, image_transform, read_records, sha256
from .metrics import save_predictions, summarize


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def worker_seed(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def make_network(name, pretrained=True):
    directory = Path(os.environ.get('COURTROOM_PRETRAINED', 'pretrained'))
    if name == 'resnet50':
        weights_path = directory / 'resnet50-11ad3fa6.pth'
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained and not weights_path.is_file() else None)
        if pretrained and weights_path.is_file():
            model.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))
        model.fc = nn.Linear(model.fc.in_features, len(TASKS))
        return model
    if name == 'convnext_tiny':
        weights_path = directory / 'convnext_tiny-983f1562.pth'
        model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained and not weights_path.is_file() else None)
        if pretrained and weights_path.is_file():
            model.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, len(TASKS))
        return model
    raise ValueError(name)


def clip_encoder(device):
    from open_clip.openai import load_openai_model
    path = Path(os.environ.get('COURTROOM_PRETRAINED', 'pretrained')) / 'ViT-B-32.pt'
    model = load_openai_model(str(path) if path.is_file() else 'ViT-B-32', precision='fp32', device='cpu')
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.inference_mode()
def clip_features(root, records, encoder, device, cache, workers):
    paths = sorted({r['image'] for r in records})
    if cache.is_file():
        stored = torch.load(cache, map_location='cpu', weights_only=False)
        assert stored['paths'] == paths
        # Match DataLoader's one base-seed draw on an uncached extraction.
        # Reusing the cache must not change linear-head initialization.
        torch.empty((), dtype=torch.int64).random_()
        return stored['features'], paths
    dataset = UniqueImages(root, paths, image_transform(clip=True))
    loader = DataLoader(dataset, batch_size=128, num_workers=workers, pin_memory=True)
    parts = []
    for images in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            features = encoder.encode_image(images.to(device, non_blocking=True))
        parts.append(torch.nn.functional.normalize(features.float(), dim=-1).cpu())
    features = torch.cat(parts)
    torch.save(dict(paths=paths, features=features), cache)
    return features, paths


def feature_records(records, features, paths):
    indices = {p: i for i, p in enumerate(paths)}
    x = features[[indices[r['image']] for r in records]]
    return TensorDataset(x, torch.tensor([r['task_id'] for r in records]),
                         torch.tensor([r['target'] for r in records], dtype=torch.float32))


def pose_features(root, records, cache, resnet=False):
    if resnet:
        from .resnet_pose import extract_pose_features
    else:
        from .pose import extract_pose_features
    return extract_pose_features(root, records, cache)


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    probabilities, losses = [], []
    for x, task, target in loader:
        x, task, target = x.to(device), task.to(device), target.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            logits = model(x).gather(1, task[:, None]).squeeze(1)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction='sum')
        probabilities.extend(logits.float().sigmoid().cpu().tolist())
        losses.append(float(loss))
    return probabilities, sum(losses) / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['resnet50', 'convnext_tiny', 'clip_linear', 'rtmpose_mlp', 'resnet50_pose_mlp'], required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--patience', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--learning-rate', type=float)
    parser.add_argument('--head-learning-rate', type=float)
    parser.add_argument('--validation-only', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    pose_mode = args.model in ['rtmpose_mlp', 'resnet50_pose_mlp']
    feature_mode = args.model == 'clip_linear' or pose_mode
    args.epochs = args.epochs or (100 if args.model == 'clip_linear' else 200 if pose_mode else 30)
    args.patience = args.patience or (15 if args.model == 'clip_linear' else 25 if pose_mode else 8)
    args.batch_size = args.batch_size or (256 if feature_mode else 64)
    seed_everything(args.seed)
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda' and not args.smoke:
        raise RuntimeError('A CUDA GPU is required for this benchmark run.')
    train_rows, val_rows = [read_records(args.data, s) for s in ['train', 'val']]
    if args.smoke:
        train_rows, val_rows = train_rows[:64], val_rows[:32]
        args.epochs, args.patience = 1, 1
    manifest = {**vars(args), 'tasks': TASKS, 'device': str(device),
                'gpu_uuid_filter': os.environ.get('CUDA_VISIBLE_DEVICES'),
                'loss': 'BCE on observed task only (gather); unknown labels masked',
                'selection': 'max validation mean task binary macro-F1, then min validation BCE',
                'threshold': .5, 'optimizer': 'AdamW',
                'train_records': len(train_rows), 'val_records': len(val_rows),
                'split_sha256': {s: sha256(args.data / f'{s}.json') for s in ['train', 'val', 'test']},
                'test_used_for_selection': False,
                'versions': {p: importlib.metadata.version(p) for p in ['torch', 'torchvision', 'numpy', 'Pillow']}}
    manifest = json.loads(json.dumps(manifest, default=str))
    atomic_json(args.output / 'manifest.json', manifest)
    atomic_json(args.output / 'status.json', dict(state='preparing', model=args.model, unix=time.time()))
    encoder = None
    if args.model == 'clip_linear':
        encoder = clip_encoder(device)
        train_f, train_paths = clip_features(args.data, train_rows, encoder, device, args.cache / ('clip_train_smoke.pt' if args.smoke else 'clip_train.pt'), args.workers)
        val_f, val_paths = clip_features(args.data, val_rows, encoder, device, args.cache / ('clip_val_smoke.pt' if args.smoke else 'clip_val.pt'), args.workers)
        model = nn.Linear(train_f.shape[1], len(TASKS))
    elif pose_mode:
        prefix = 'resnet50_pose' if args.model == 'resnet50_pose_mlp' else 'pose'
        train_f, train_paths = pose_features(args.data, train_rows, args.cache / (prefix + ('_train_smoke.npz' if args.smoke else '_train.npz')), resnet=args.model == 'resnet50_pose_mlp')
        val_f, val_paths = pose_features(args.data, val_rows, args.cache / (prefix + ('_val_smoke.npz' if args.smoke else '_val.npz')), resnet=args.model == 'resnet50_pose_mlp')
        model = nn.Sequential(nn.Linear(51, 128), nn.ReLU(), nn.Dropout(.3),
                              nn.Linear(128, 64), nn.ReLU(), nn.Dropout(.3), nn.Linear(64, len(TASKS)))
    else:
        model = make_network(args.model)
    if feature_mode:
        train_data, val_data = feature_records(train_rows, train_f, train_paths), feature_records(val_rows, val_f, val_paths)
    else:
        train_data = ImageRecords(args.data, train_rows, image_transform(training=True))
        val_data = ImageRecords(args.data, val_rows, image_transform())
    generator = torch.Generator().manual_seed(args.seed)
    workers = 0 if feature_mode else args.workers
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=workers,
                              pin_memory=True, worker_init_fn=worker_seed, generator=generator)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=workers, pin_memory=True)
    model = model.to(device)
    lr, decay = (1e-3, .01) if feature_mode else (3e-4, .01)
    lr = args.learning_rate or lr
    if args.head_learning_rate is not None:
        if feature_mode:
            raise ValueError('Separate head learning rate is for image backbones only')
        head = model.fc if args.model == 'resnet50' else model.classifier[2]
        head_ids = {id(p) for p in head.parameters()}
        groups = [{'params': [p for p in model.parameters() if id(p) not in head_ids], 'lr': lr},
                  {'params': head.parameters(), 'lr': args.head_learning_rate}]
        optimizer = torch.optim.AdamW(groups, weight_decay=decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    manifest.update(learning_rate=lr, weight_decay=decay,
                    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    input_representation='normalized 17 COCO joints (x,y,confidence), 51 numbers' if pose_mode else 'frozen normalized CLIP ViT-B/32 features, 512 numbers' if args.model == 'clip_linear' else '224x224 letterboxed RGB',
                    pretrained='ImageNet-1K V2' if args.model == 'resnet50' else 'ImageNet-1K V1' if args.model == 'convnext_tiny' else 'OpenAI CLIP ViT-B/32' if args.model == 'clip_linear' else 'SimpleBaseline ResNet-50 COCO 256x192, frozen full-image person box' if args.model == 'resnet50_pose_mlp' else 'RTMPose-m COCO 256x192, full-image person box')
    if pose_mode:
        manifest.update(pose_extractor_frozen=True, pose_input_only=True,
                        mlp_structure=[51, 128, 64, len(TASKS)], pose_feature_confidence_threshold=.3)
        if args.model == 'resnet50_pose_mlp':
            from .resnet_pose import POSE_URL, POSE_SHA256
            manifest.update(pretrained_pose_url=POSE_URL, pretrained_pose_sha256=POSE_SHA256)
    atomic_json(args.output / 'manifest.json', manifest)
    best_key, best_epoch, stale = (-1., -1e20), 0, 0
    started = time.time()
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, seen = 0., 0
        for x, task, target in train_loader:
            x, task, target = x.to(device), task.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                logits = model(x).gather(1, task[:, None]).squeeze(1)
                loss = nn.functional.binary_cross_entropy_with_logits(logits, target)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at epoch {epoch}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            running += float(loss.detach()) * len(target)
            seen += len(target)
        probabilities, val_loss = predict(model, val_loader, device)
        metric = summarize(val_rows, probabilities)
        key = (metric['overall']['mean_task_macro_f1'], -val_loss)
        if key > best_key:
            best_key, best_epoch, stale = key, epoch, 0
            checkpoint = dict(model=args.model, state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                              epoch=epoch, tasks=TASKS, validation=metric, manifest=manifest)
            temp = args.output / 'best.tmp.pt'
            torch.save(checkpoint, temp)
            temp.replace(args.output / 'best.pt')
            save_predictions(args.output, val_rows, probabilities, 'val')
        else:
            stale += 1
        row = dict(epoch=epoch, train_loss=running / seen, val_loss=val_loss,
                   val_accuracy=metric['overall']['accuracy'], val_mean_task_macro_f1=key[0],
                   best_epoch=best_epoch, learning_rate=optimizer.param_groups[0]['lr'],
                   elapsed_seconds=time.time() - started)
        history.append(row)
        atomic_json(args.output / 'history.json', history)
        atomic_json(args.output / 'status.json', dict(state='training', **row, model=args.model, unix=time.time()))
        print(json.dumps(row), flush=True)
        scheduler.step()
        if stale >= args.patience:
            break
    selected = torch.load(args.output / 'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(selected['state_dict'])
    if not args.smoke and not args.validation_only:
        # Freeze selection before loading test records. No test-driven retries.
        atomic_json(args.output / 'selection.json', dict(epoch=best_epoch, key=best_key,
                    checkpoint_sha256=sha256(args.output / 'best.pt'), test_used=False))
        atomic_json(args.output / 'status.json', dict(state='testing', model=args.model, best_epoch=best_epoch, unix=time.time()))
        test_rows = read_records(args.data, 'test')
        if args.model == 'clip_linear':
            test_f, test_paths = clip_features(args.data, test_rows, encoder, device, args.cache / 'clip_test.pt', args.workers)
            test_data = feature_records(test_rows, test_f, test_paths)
        elif pose_mode:
            prefix = 'resnet50_pose' if args.model == 'resnet50_pose_mlp' else 'pose'
            test_f, test_paths = pose_features(args.data, test_rows, args.cache / (prefix + '_test.npz'), resnet=args.model == 'resnet50_pose_mlp')
            test_data = feature_records(test_rows, test_f, test_paths)
        else:
            test_data = ImageRecords(args.data, test_rows, image_transform())
        test_loader = DataLoader(test_data, batch_size=args.batch_size, num_workers=workers, pin_memory=True)
        probabilities, test_loss = predict(model, test_loader, device)
        metrics = save_predictions(args.output, test_rows, probabilities, 'test')
        manifest['test_loss'] = test_loss
    else:
        metrics = selected['validation']
    manifest.update(best_epoch=best_epoch, completed_epochs=len(history), elapsed_training_seconds=time.time() - started,
                    checkpoint_sha256=sha256(args.output / 'best.pt'))
    atomic_json(args.output / 'manifest.json', manifest)
    atomic_json(args.output / 'status.json', dict(state='completed', model=args.model, best_epoch=best_epoch,
                epochs=len(history), overall=metrics['overall'], unix=time.time()))
    print(json.dumps(dict(state='completed', model=args.model, overall=metrics['overall'])), flush=True)


if __name__ == '__main__':
    main()
