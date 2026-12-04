import csv
import json
from pathlib import Path

import numpy as np

from .data import TASKS


def binary_metrics(targets, predictions):
    y, p = np.asarray(targets), np.asarray(predictions)
    tp = int(((y == 1) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    f1p = 2 * tp / max(2 * tp + fp + fn, 1)
    f1n = 2 * tn / max(2 * tn + fp + fn, 1)
    return dict(n=len(y), correct=tp + tn, accuracy=(tp + tn) / max(len(y), 1),
                precision=precision, recall=recall, f1=f1p, macro_f1=(f1p + f1n) / 2,
                tp=tp, tn=tn, fp=fp, fn=fn)


def summarize(records, probabilities):
    targets = np.array([r['target'] for r in records])
    predicted = np.asarray(probabilities) >= .5
    overall = binary_metrics(targets, predicted)
    tasks = {}
    for task in TASKS:
        mask = np.array([r['task'] == task for r in records])
        tasks[task] = binary_metrics(targets[mask], predicted[mask])
    overall['mean_task_accuracy'] = float(np.mean([x['accuracy'] for x in tasks.values()]))
    overall['mean_task_macro_f1'] = float(np.mean([x['macro_f1'] for x in tasks.values()]))
    sources = {}
    for source in ['ordinary', 'hard']:
        mask = np.array([r['source'] == source for r in records])
        if mask.any():
            sources[source] = binary_metrics(targets[mask], predicted[mask])
    return dict(overall=overall, per_task=tasks, per_source=sources, threshold=.5,
                positive_label='有违规', checkpoint_selection='validation mean task binary macro-F1; tie: lower BCE')


def save_predictions(directory, records, probabilities, split):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    result = summarize(records, probabilities)
    (directory / f'{split}_metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    rows = []
    for row, prob in zip(records, probabilities):
        prediction = int(prob >= .5)
        rows.append(dict(**row, probability=float(prob), prediction=prediction,
                         correct=prediction == row['target']))
    (directory / f'{split}_predictions.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    with (directory / f'{split}_errors.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(r for r in rows if not r['correct'])
    return result
