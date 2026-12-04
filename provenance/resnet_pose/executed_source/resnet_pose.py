"""Frozen COCO SimpleBaseline (ResNet-50) -> 17 joints, for MLP input.

Architecture/preprocessing follow the MMPose 1.3.2 SimpleBaseline config.
MSRA decoding is implemented from its documented argmax + quarter-pixel rule.
Official model: td-hm_res50_8xb64-210e_coco-256x192.
No ImageNet classifier feature is passed to the MLP.
"""
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet50

POSE_URL = ('https://download.openmmlab.com/mmpose/v1/body_2d_keypoint/'
            'topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192-04af38ce_20220923.pth')
POSE_SHA256 = '04af38cedaab219648333b3e3bf3040ce88ab7e5a613fcb85652c40188d13a95'
FLIP_INDICES = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


class SimpleBaselineResNet50(nn.Module):
    """TorchVision's compatible ResNet stages plus the pretrained heatmap head."""
    def __init__(self):
        super().__init__()
        self.backbone = resnet50(weights=None)
        self.backbone.fc = nn.Identity()
        self.backbone.avgpool = nn.Identity()
        self.data_preprocessor = nn.Module()
        self.data_preprocessor.register_buffer('mean', torch.zeros(3, 1, 1))
        self.data_preprocessor.register_buffer('std', torch.ones(3, 1, 1))
        self.head = nn.Module()
        layers, channels = [], 2048
        for _ in range(3):
            layers.extend([nn.ConvTranspose2d(channels, 256, 4, 2, 1, bias=False),
                           nn.BatchNorm2d(256), nn.ReLU(inplace=True)])
            channels = 256
        self.head.deconv_layers = nn.Sequential(*layers)
        self.head.final_layer = nn.Conv2d(256, 17, 1)

    def forward(self, image):
        x = (image - self.data_preprocessor.mean) / self.data_preprocessor.std
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        x = b.layer4(b.layer3(b.layer2(b.layer1(x))))
        return self.head.final_layer(self.head.deconv_layers(x))


def load_frozen_model(device):
    directory = Path(os.environ.get('COURTROOM_PRETRAINED', 'pretrained'))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / POSE_URL.rsplit('/', 1)[-1]
    if not path.is_file():
        temporary = path.with_suffix('.part')
        urllib.request.urlretrieve(POSE_URL, temporary)
        temporary.replace(path)
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    if h != POSE_SHA256:
        raise ValueError(f'Official pose checkpoint hash mismatch: {h}')
    # This official checkpoint also contains MMEngine config metadata.
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    model = SimpleBaselineResNet50()
    # Fail on any missing/extra tensor; never silently use a random pose head.
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.eval().to(device)
    model.requires_grad_(False)
    assert not any(p.requires_grad for p in model.parameters())
    return model


def full_image_transform(width, height):
    """MMPose: bbox centre/scale, padding=1.25, aspect ratio 192/256."""
    ratio = max(width / 192., height / 256.) * 1.25
    scale = np.array([192 * ratio, 256 * ratio], dtype=np.float32)
    center = np.array([width / 2., height / 2.], dtype=np.float32)
    factor = 192. / scale[0]
    affine = np.array([[factor, 0., 96. - factor * center[0]],
                       [0., factor, 128. - factor * center[1]]], dtype=np.float32)
    return affine, center, scale


def decode_heatmaps(heatmaps):
    """MSRAHeatmap default decode, returning input-crop pixel coordinates."""
    heatmaps = np.asarray(heatmaps, dtype=np.float32)
    count, height, width = heatmaps.shape
    flattened = heatmaps.reshape(count, -1)
    peak = flattened.argmax(axis=1)
    confidence = flattened.max(axis=1)
    points = np.stack([peak % width, peak // width], axis=1).astype(np.float32)
    points[confidence <= 0] = -1
    for index, (px, py) in enumerate(points.astype(int)):
        dx = heatmaps[index, py, px + 1] - heatmaps[index, py, px - 1] if 1 < px < width - 1 and 0 < py < height else 0.
        dy = heatmaps[index, py + 1, px] - heatmaps[index, py - 1, px] if 1 < py < height - 1 and 0 < px < width else 0.
        points[index] += np.sign(np.array([dx, dy], dtype=np.float32)) * .25
    points *= np.array([192. / width, 256. / height], dtype=np.float32)
    return points, confidence


class PoseImages(Dataset):
    def __init__(self, root, paths):
        self.root, self.paths = Path(root), paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.root / self.paths[index]
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f'Unreadable image: {path}')
        height, width = image.shape[:2]
        affine, center, scale = full_image_transform(width, height)
        warped = cv2.warpAffine(image, affine, (192, 256), flags=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float(), np.array([width, height], dtype=np.float32), center, scale


@torch.inference_mode()
def extract_pose_features(root, records, cache):
    paths = sorted({r['image'] for r in records})
    cache = Path(cache)
    if cache.is_file():
        stored = np.load(cache, allow_pickle=False)
        assert stored['paths'].tolist() == paths
        assert str(stored['checkpoint_sha256']) == POSE_SHA256
        return torch.from_numpy(stored['features']), paths
    from .pose import pack_keypoints
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Pose-network construction must not change the subsequent MLP seed.
    # Both pose baselines use exactly the same initial MLP parameters.
    with torch.random.fork_rng(devices=[]):
        model = load_frozen_model(device)
    loader = DataLoader(PoseImages(root, paths), batch_size=32, num_workers=4,
                        shuffle=False, pin_memory=device.type == 'cuda',
                        generator=torch.Generator().manual_seed(0))
    features, visible, failures = [], [], []
    started = time.time()
    for images, sizes, centers, scales in loader:
        images = images.to(device, non_blocking=True)
        # Official config: flip test + mirrored joint indices + heatmap shift.
        raw = model(images)
        mirrored = model(images.flip(-1)).flip(-1)[:, FLIP_INDICES]
        mirrored[..., 1:] = mirrored[..., :-1].clone()
        heatmaps = ((raw + mirrored) * .5).cpu().numpy()
        assert heatmaps.shape[1:] == (17, 64, 48)
        for heatmap, size, center, scale in zip(heatmaps, sizes.numpy(), centers.numpy(), scales.numpy()):
            points, confidence = decode_heatmaps(heatmap)
            # Inverse of the top-down affine, as in TopdownPoseEstimator.
            points = points / np.array([192, 256], dtype=np.float32) * scale + center - .5 * scale
            feature, count = pack_keypoints(points, confidence, *size)
            features.append(feature)
            visible.append(count)
            if count == 0:
                failures.append(paths[len(features) - 1])
        if len(features) % 320 == 0 or len(features) == len(paths):
            print(json.dumps(dict(stage='resnet_pose_features', cache=cache.name,
                                  images=len(features), total=len(paths), elapsed=time.time() - started)), flush=True)
    features = np.stack(features).astype('float32')
    assert features.shape == (len(paths), 51) and np.isfinite(features).all()
    np.savez_compressed(cache, paths=np.asarray(paths), features=features, checkpoint_sha256=np.asarray(POSE_SHA256))
    report = dict(model='SimpleBaseline ResNet-50', frozen=True, images=len(paths),
                  mean_visible_joints=float(np.mean(visible)), no_visible_joint_images=failures,
                  box='full image, already person-centred', bbox_padding=1.25,
                  input_width=192, input_height=256, heatmap_width=48, heatmap_height=64,
                  flip_test=True, shift_heatmap=True, codec='MSRAHeatmap, quarter-pixel refinement',
                  confidence_threshold=.3, missing_coordinates=0, scores_retained=True,
                  elapsed_seconds=time.time() - started, pretrained_url=POSE_URL,
                  pretrained_sha256=POSE_SHA256, rgb_features_used_for_classification=False)
    cache.with_suffix('.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return torch.from_numpy(features), paths
