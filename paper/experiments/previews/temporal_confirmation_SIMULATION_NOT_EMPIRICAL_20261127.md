# Illustrative temporal-confirmation example — NOT empirical video results

**K=3 and K=5 are simulated values. No video test or additional VLM inference was performed.**

Model reference: Qwen3-VL-30B-A3B with the one-epoch LoRA adapter. The existing K=1 still-image result is used only as an aggregate anchor. It does not contain observed error persistence.

| Decision rule | Accuracy (%) | FPR (%) | Recall (%) | Minimum added delay at 1 fps (s) | Data origin |
|---|---:|---:|---:|---:|---|
| Single-frame reference (K=1) | 96.37 | 5.15 | 99.25 | 0.00 | Existing still-image reference |
| Consecutive confirmation (K=3) | 96.63 | 3.17 | 96.25 | 2.00 | **Symbolic simulation** |
| Consecutive confirmation (K=5) | 95.42 | 1.59 | 89.75 | 4.00 | **Symbolic simulation** |

FPR = FP / (FP + TN), using all negatives; this is not Hard FPR or false alerts per hour.

The hypothetical cohort contains 400 positive windows and 757 negative windows, matching the reference class balance. Each symbolic window contains eight analyzed frames, with one contiguous positive-prediction run or no positive run. These are invented binary sequences, not ordered versions of the dataset images. The assumed run lengths include persistent errors, so the simulation does not rely on independent frame errors.

| Rule | TP | TN | FP | FN |
|---|---:|---:|---:|---:|
| K=1 | 397 | 718 | 39 | 3 |
| K=3 | 385 | 733 | 24 | 15 |
| K=5 | 359 | 745 | 12 | 41 |

In this assumed example, K=3 reduces false-positive windows from 39 to 24 while true-positive windows decrease from 397 to 385; accuracy therefore rises slightly. K=5 further reduces false-positive windows to 12, but true-positive windows fall to 359, reducing accuracy. These changes follow the stipulated run-length distribution and are not empirical findings.

The delay column is a mathematical minimum after the first positive analyzed frame at an assumed sampling rate of 1 fps; it is not measured alert latency or delay from annotated event onset. Real performance requires held-out timestamped videos, identity association, event annotations, and a fixed episode-matching protocol. The manuscript temporal-results table remains unmeasured.
