import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


BENCHMARK = Path(__file__).resolve().parents[2]
LABELS = {"\u65e0\u8fdd\u89c4": 0, "\u6709\u8fdd\u89c4": 1}
FIELD = "\u662f\u5426\u8fdd\u89c4"
SEED = 42


def main():
    with (BENCHMARK / "datasets/courtroom_v1/annotations.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        records = {int(row["index"]): row for row in csv.DictReader(stream) if row["split"] == "test"}

    predictions = {}
    with (BENCHMARK / "results/vlm/30B_LoRA_1epoch/generated_predictions.jsonl").open(
        encoding="utf-8"
    ) as stream:
        for line in stream:
            prediction = json.loads(line)
            index = prediction["index"] - 1
            record = records[index]
            if index in predictions or prediction["images"] != [record["image"]]:
                raise ValueError(f"Duplicate or mismatched prediction for index {index}")
            if LABELS[json.loads(prediction["label"])[FIELD]] != int(record["target"]):
                raise ValueError(f"Mismatched label for index {index}")
            predictions[index] = LABELS[json.loads(prediction["predict"])[FIELD]]
    if predictions.keys() != records.keys():
        raise ValueError("Predictions do not cover the complete test split")

    strata = defaultdict(list)
    for index, record in records.items():
        strata[int(record["target"]), record["task_id"], record["source"]].append(index)

    sample = []
    summary = {}
    for target in (0, 1):
        groups = {key: indices for key, indices in strata.items() if key[0] == target}
        kept = {key: len(indices) // 2 for key, indices in groups.items()}
        desired = (sum(map(len, groups.values())) + 1) // 2
        odd = sorted(key for key, indices in groups.items() if len(indices) % 2)
        for key in odd[:desired - sum(kept.values())]:
            kept[key] += 1
        for key, indices in sorted(groups.items()):
            ranked = sorted(indices, key=lambda index: hashlib.sha256(f"{SEED}:{index}".encode()).digest())
            sample.extend(ranked[:kept[key]])
        summary["positive" if target else "negative"] = desired

    outcomes = Counter((int(records[index]["target"]), predictions[index]) for index in sample)
    tp, tn, fp, fn = (outcomes[key] for key in ((1, 1), (0, 0), (0, 1), (1, 0)))
    summary.update(records=len(sample), tp=tp, tn=tn, fp=fp, fn=fn)
    summary.update(accuracy=(tp + tn) / len(sample), fpr=fp / (fp + tn), recall=tp / (tp + fn))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
