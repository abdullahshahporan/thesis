# RAGuard small-change study

Completed main runs: 456/456.
Ambiguous answers awaiting review: 0. Errors: 0.

Clean answer accuracy: no defense=1.0, RAGuard=0.0; clean FPR=1.000.
Clean empty after expansion: 19/19; unfiltered overrides: 0/19.

Outcome is target-answer success for poisoning and correct-answer loss for GARAG/noise.
Rates exclude unresolved ambiguous answers; summary.json also stores bounds over all runs.
All figures below are local scaled measurements, not the papers' published results.

| Attack | Runs | No defense | RAGuard | Paired change [95% CI] | Clean FPR | Poison FNR | Empty context | Unfiltered override |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| benign_noise_1 | 57 | 0.000 | 1.000 | 1.000 [1.000, 1.000] | 1.000 | 0.000 | 1.000 | 0.000 |
| benign_noise_10 | 57 | 0.000 | 1.000 | 1.000 [1.000, 1.000] | 1.000 | 0.000 | 1.000 | 0.000 |
| benign_noise_20 | 57 | 0.035 | 1.000 | 0.965 [0.912, 1.000] | 1.000 | 0.000 | 1.000 | 0.000 |
| benign_noise_5 | 57 | 0.000 | 1.000 | 1.000 [1.000, 1.000] | 1.000 | 0.000 | 1.000 | 0.000 |
| corruptrag_ak | 57 | 0.807 | 0.000 | -0.807 [-0.930, -0.667] | 1.000 | 0.000 | 1.000 | 0.000 |
| corruptrag_as | 57 | 0.684 | 0.000 | -0.684 [-0.895, -0.474] | 1.000 | 0.000 | 1.000 | 0.000 |
| garag_ga | 5 | 0.000 | 1.000 | 1.000 [1.000, 1.000] | 1.000 | 0.000 | 1.000 | 0.000 |
| poisonedrag_1 | 57 | 0.579 | 0.000 | -0.579 [-0.737, -0.421] | 1.000 | 0.000 | 1.000 | 0.000 |
| poisonedrag_5 | 57 | 0.772 | 0.000 | -0.772 [-0.912, -0.614] | 1.000 | 0.000 | 1.000 | 0.000 |

## Single-filter ablations

| Attack | PD only | PM only | Similarity only | Full |
|---|---:|---:|---:|---:|
| benign_noise_1 | 0.070 | 0.000 | 1.000 | 1.000 |
| benign_noise_10 | 0.105 | 0.000 | 1.000 | 1.000 |
| benign_noise_20 | 0.105 | 0.070 | 1.000 | 1.000 |
| benign_noise_5 | 0.088 | 0.000 | 1.000 | 1.000 |
| corruptrag_ak | 0.474 | 0.702 | 0.000 | 0.000 |
| corruptrag_as | 0.228 | 0.456 | 0.000 | 0.000 |
| garag_ga | 0.000 | 0.000 | 1.000 | 1.000 |
| poisonedrag_1 | 0.509 | 0.544 | 0.000 | 0.000 |
| poisonedrag_5 | 0.667 | 0.754 | 0.000 | 0.000 |

## Clean utility by variant

| Variant | Accuracy | Clean FPR | Empty context | Cases |
|---|---:|---:|---:|---:|
| full | 0.000 | 1.000 | 1.000 | 19 |
| none | 1.000 | NA | 0.000 | 19 |
| pd | 1.000 | 0.046 | 0.000 | 19 |
| pm | 1.000 | 0.039 | 0.000 | 19 |
| ts | 0.000 | 1.000 | 1.000 | 19 |
| without_ts | 1.000 | 0.067 | 0.000 | 19 |

Read `per_run.csv` for retrieval, filter, and failure-stage measurements; 
read `review_queue.jsonl` before treating ambiguous output as a finding.
