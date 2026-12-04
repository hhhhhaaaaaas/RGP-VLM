"""Frozen RTMPose-m, COCO 17 joints; never use RGB as an MLP feature."""
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

POSE_URL = ('https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/'
            'rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip')


def pack_keypoints(keypoints, scores, width, height):
    """Shared 51-D representation for both frozen pose extractors."""
    xy = np.array(keypoints, dtype=np.float32, copy=True)
    confidence = np.asarray(scores, dtype=np.float32)
    if xy.shape != (17, 2) or confidence.shape != (17,):
        raise ValueError((xy.shape, confidence.shape))
    valid = np.isfinite(xy).all(axis=1) & np.isfinite(confidence) & (confidence >= .3)
    xy[:, 0] = 2 * xy[:, 0] / width - 1
    xy[:, 1] = 2 * xy[:, 1] / height - 1
    xy = np.clip(xy, -2, 2)
    xy[~valid] = 0
    confidence = np.nan_to_num(np.clip(confidence, 0, 1), nan=0.)
    return np.concatenate([xy, confidence[:, None]], axis=1).reshape(51), int(valid.sum())


def extract_pose_features(root, records, cache):
    paths = sorted({r['image'] for r in records})
    cache = Path(cache)
    if cache.is_file():
        stored = np.load(cache, allow_pickle=False)
        assert stored['paths'].tolist() == paths
        return torch.from_numpy(stored['features']), paths
    from rtmlib import RTMPose
    directory = Path(os.environ.get('COURTROOM_PRETRAINED', 'pretrained')) / 'rtmpose'
    files = sorted(directory.rglob('*.onnx')) if directory.exists() else []
    if len(files) > 1:
        raise RuntimeError(f'Ambiguous RTMPose model paths: {files}')
    pose = RTMPose(str(files[0]) if files else POSE_URL, model_input_size=(192, 256),
                   backend='onnxruntime', device='cpu')
    features, visible, failures = [], [], []
    started = time.time()
    for index, path in enumerate(paths):
        image = cv2.imread(str(Path(root) / path))
        if image is None:
            raise ValueError(f'Unreadable image: {path}')
        height, width = image.shape[:2]
        # These are already person-centred crops. A full-image top-down box
        # avoids introducing a different detector into this recognition test.
        keypoints, scores = pose(image, bboxes=[[0, 0, width, height]])
        feature, count = pack_keypoints(keypoints[0], scores[0], width, height)
        features.append(feature)
        visible.append(count)
        if count == 0:
            failures.append(path)
        if (index + 1) % 100 == 0:
            print(json.dumps(dict(stage='pose_features', cache=cache.name, images=index + 1,
                                  total=len(paths), elapsed=time.time() - started)), flush=True)
    features = np.stack(features).astype('float32')
    assert np.isfinite(features).all()
    np.savez_compressed(cache, paths=np.asarray(paths), features=features)
    report = dict(images=len(paths), mean_visible_joints=float(np.mean(visible)),
                  no_visible_joint_images=failures, box='full image, already person-centred',
                  confidence_threshold=.3, missing_coordinates=0, scores_retained=True,
                  elapsed_seconds=time.time() - started, pretrained_url=POSE_URL)
    cache.with_suffix('.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return torch.from_numpy(features), paths
