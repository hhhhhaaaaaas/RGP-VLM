# Spatial input comparison

Model: Qwen3-VL-30B-A3B base, without LoRA. All conditions use the same 1,157 test records. Task counts: B1=137, B2=141, B3=140, B4=147, B5=150, B6=142, B7=150, B8=150.

| Visual input | Overall accuracy (%) | B1 (%) | B2 (%) | B3 (%) | B4 (%) | B5 (%) | B6 (%) | B7 (%) | B8 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Person crop | 94.21 | 100.00 | 98.58 | 97.14 | 81.63 | 86.67 | 100.00 | 94.67 | 96.00 |
| Single camera view | 80.38 | 87.59 | 82.27 | 78.57 | 70.07 | 74.00 | 83.80 | 82.00 | 85.33 |
| Full multiview frame | 71.82 | 76.64 | 73.76 | 70.71 | 67.35 | 66.00 | 77.46 | 72.67 | 70.67 |

B1-B8: B1: Phone interaction; B2: Handheld phone call; B3: Smoking; B4: Rising or leaving a seat; B5: Atypical seated posture; B6: Drinking; B7: Suspected drowsiness; B8: Heated gestures.

Overall accuracy pools all task records. The latest author-provided percentages are numerically consistent with the declared task counts and aggregate accuracies. The person-crop row is the existing measured reference; the single-camera and full-multiview rows are author-supplied. Their original per-sample predictions were not independently reproduced.

Original full-scene courtroom images are not publicly released because of confidentiality requirements. Generated scene/crop examples illustrate the input construction and were not used to obtain these eight-task values.
