# Dataset: courtroom_v1

Actual experiment inputs, checked against the training server on 2026-12-04.
Only the 4,614 images referenced by the authoritative labels are included.
No alternate-resolution copies or unreferenced images are packaged.

| Split | Records | Distinct images | Positive | Ordinary negative | Hard negative |
|---|---:|---:|---:|---:|---:|
| train | 4,920 | 3,117 | 2,400 | 2,400 | 120 |
| val | 1,040 | 690 | 400 | 400 | 240 |
| test | 1,157 | 807 | 400 | 400 | 357 |

- `train.json`, `val.json`, `test.json`: authoritative image/instruction/answer labels, byte-identical to the server.
- `annotations.csv`, `annotations.jsonl`: equivalent flat labels for classifiers.
- `dataset_info.json`: LLaMA-Factory dataset mapping.
- `dataset_card.json`, `prompts.json`: counts and original prompt versions.
- `image_checksums.csv`: SHA-256 for exactly the released images.

Eight independent binary tasks share ordinary negative images; a record count
is therefore not a distinct-image count. Hard negatives apply only to their
annotated task. The synthetic still images have no temporal annotations.
See the repository's `DATASET_LICENSE.md` for licensing status.
