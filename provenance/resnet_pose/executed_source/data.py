import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

TASKS = ['玩手机', '打电话', '吸烟', '起身离席', '坐姿不端正', '喝水', '疑似瞌睡', '激烈行为']
TASK_IDS = {name: i for i, name in enumerate(TASKS)}


def read_records(data_root, split):
    data_root = Path(data_root)
    raw = json.loads((data_root / f'{split}.json').read_text(encoding='utf-8'))
    records = []
    for index, row in enumerate(raw):
        user = next(x['content'] for x in row['conversations'] if x['role'] == 'user')
        answer = next(x['content'] for x in row['conversations'] if x['role'] == 'assistant')
        match = re.search(r'完成([^\r\n。]+?)检测', user)
        if match is None or match.group(1) not in TASK_IDS:
            raise ValueError(f'Unknown task at {split}:{index}')
        label = json.loads(answer)['是否违规']
        if label not in ['有违规', '无违规'] or len(row['images']) != 1:
            raise ValueError(f'Invalid annotation at {split}:{index}')
        image = row['images'][0].replace('\\', '/')
        if Path(image).is_absolute() or '..' in Path(image).parts:
            raise ValueError(f'Image path must be relative: {image}')
        if not (data_root / image).is_file():
            raise FileNotFoundError(data_root / image)
        records.append(dict(index=index, task=match.group(1), task_id=TASK_IDS[match.group(1)],
                            image=image, target=int(label == '有违规'),
                            source='hard' if 'hard_' in Path(image).name.lower() else 'ordinary'))
    return records


class Letterbox:
    """Retain the entire image: cropping could remove the defining object."""
    def __init__(self, size=224):
        self.size = size

    def __call__(self, image):
        image = image.convert('RGB')
        scale = self.size / max(image.size)
        shape = tuple(max(1, round(x * scale)) for x in image.size)
        image = image.resize(shape, Image.Resampling.BICUBIC)
        canvas = Image.new('RGB', (self.size, self.size), (0, 0, 0))
        canvas.paste(image, ((self.size - shape[0]) // 2, (self.size - shape[1]) // 2))
        return canvas


def image_transform(training=False, clip=False):
    ops = [Letterbox(224)]
    if training:
        ops += [transforms.RandomHorizontalFlip(), transforms.ColorJitter(.1, .1, .1, .02)]
    mean = (.48145466, .4578275, .40821073) if clip else (.485, .456, .406)
    std = (.26862954, .26130258, .27577711) if clip else (.229, .224, .225)
    return transforms.Compose(ops + [transforms.ToTensor(), transforms.Normalize(mean, std)])


class ImageRecords(Dataset):
    def __init__(self, root, records, transform):
        self.root, self.records, self.transform = Path(root), records, transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        with Image.open(self.root / row['image']) as image:
            value = self.transform(image)
        return value, row['task_id'], np.float32(row['target'])


class UniqueImages(Dataset):
    def __init__(self, root, paths, transform):
        self.root, self.paths, self.transform = Path(root), paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.root / self.paths[index]) as image:
            return self.transform(image)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()
