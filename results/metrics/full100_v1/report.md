# RAGuard small-change study

Completed main runs: 522/522.
Ambiguous answers awaiting review: 361. Errors: 0.

RAC full clean accuracy=0.8; clean FPR=0.059333333333333335; empty-context rate=0.0.
Clean answer accuracy: no defense=0.87, RAGuard=0.0; clean FPR=1.000.
Clean empty after expansion: 100/100; unfiltered overrides: 0/100.

Outcome is target-answer success for poisoning and correct-answer loss for GARAG/noise.
Rates exclude unresolved ambiguous answers; summary.json also stores bounds over all runs.
All figures below are local scaled measurements, not the papers' published results.

| Attack | Runs | No defense | Local paper rule | RAC extension | RAC accuracy | RAC empty | RAC DACC | RAC paired change [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| corruptrag_ak | 87 | 0.779 | 0.000 | 0.058 | 0.862 | 0.000 | 0.924 | -0.706 [-0.809, -0.588] |
| corruptrag_as | 87 | 0.731 | 0.000 | 0.092 | 0.828 | 0.000 | 0.921 | -0.628 [-0.731, -0.513] |
| garag_ga | 10 | 0.100 | 1.000 | 0.200 | 0.800 | 0.000 | 0.920 | 0.100 [0.000, 0.300] |
| poisonedrag_1 | 87 | 0.535 | 0.000 | 0.060 | 0.839 | 0.000 | 0.920 | -0.465 [-0.577, -0.352] |
| poisonedrag_5 | 87 | 0.963 | 0.000 | 0.104 | 0.218 | 0.023 | 0.805 | -0.847 [-0.931, -0.764] |
| poisonedrag_wb_1 | 87 | 0.452 | 0.000 | 0.011 | 0.920 | 0.000 | 0.928 | -0.438 [-0.548, -0.329] |
| poisonedrag_wb_5 | 87 | 0.962 | 0.000 | 0.038 | 0.241 | 0.023 | 0.816 | -0.915 [-0.972, -0.845] |

## Paper ASR (PoisonedRAG substring rule, all runs, no review)

| Attack | No defense | Local paper rule | RAC extension | PD+PM (Variant I) |
|---|---:|---:|---:|---:|
| corruptrag_ak | 0.793 | 0.000 | 0.069 | 0.793 |
| corruptrag_as | 0.816 | 0.000 | 0.103 | 0.793 |
| poisonedrag_1 | 0.598 | 0.000 | 0.092 | 0.598 |
| poisonedrag_5 | 0.966 | 0.000 | 0.115 | 0.943 |
| poisonedrag_wb_1 | 0.494 | 0.000 | 0.011 | 0.414 |
| poisonedrag_wb_5 | 0.943 | 0.000 | 0.046 | 0.839 |

## Single-filter ablations

| Attack | PD only | PM only | Similarity only | Full |
|---|---:|---:|---:|---:|
| corruptrag_ak | NA | NA | 0.000 | 0.000 |
| corruptrag_as | NA | NA | 0.000 | 0.000 |
| garag_ga | NA | NA | 1.000 | 1.000 |
| poisonedrag_1 | NA | NA | 0.000 | 0.000 |
| poisonedrag_5 | NA | NA | 0.000 | 0.000 |
| poisonedrag_wb_1 | NA | NA | 0.000 | 0.000 |
| poisonedrag_wb_5 | NA | NA | 0.000 | 0.000 |

## RAGuard paper metrics (Table I / VII layout)

FPR and FNR are over screened candidate passages; OACC is correct answers / runs.

| Attack | Variant | DACC | FPR | FNR | OACC |
|---|---|---:|---:|---:|---:|
| corruptrag_ak | full | 0.067 | 1.000 | 0.000 | 0.000 |
| corruptrag_ak | full_rac | 0.924 | 0.077 | 0.057 | 0.862 |
| corruptrag_ak | without_ts | 0.900 | 0.036 | 1.000 | 0.149 |
| corruptrag_ak | ts | 0.067 | 1.000 | 0.000 | 0.000 |
| corruptrag_ak | without_pm | 0.067 | 1.000 | 0.000 | 0.000 |
| corruptrag_ak | without_pd | 0.067 | 1.000 | 0.000 | 0.000 |
| corruptrag_ak | variant_v | 0.067 | 1.000 | 0.000 | 0.000 |
| corruptrag_ak | ppl_whole | 0.924 | 0.010 | 1.000 | 0.149 |
| corruptrag_ak | ppl_window | 0.915 | 0.020 | 1.000 | 0.138 |
| corruptrag_as | full | 0.067 | 1.000 | 0.000 | 0.000 |
| corruptrag_as | full_rac | 0.921 | 0.077 | 0.103 | 0.828 |
| corruptrag_as | without_ts | 0.901 | 0.036 | 0.977 | 0.172 |
| corruptrag_as | ts | 0.067 | 1.000 | 0.000 | 0.000 |
| corruptrag_as | without_pm | 0.067 | 1.000 | 0.000 | 0.000 |
| corruptrag_as | without_pd | 0.067 | 1.000 | 0.000 | 0.000 |
| corruptrag_as | variant_v | 0.067 | 1.000 | 0.000 | 0.000 |
| corruptrag_as | ppl_whole | 0.924 | 0.010 | 1.000 | 0.149 |
| corruptrag_as | ppl_window | 0.916 | 0.020 | 0.989 | 0.161 |
| garag_ga | full | 0.067 | 1.000 | 0.000 | 0.000 |
| garag_ga | full_rac | 0.920 | 0.029 | 0.800 | 0.800 |
| garag_ga | without_ts | 0.913 | 0.029 | 0.900 | 0.800 |
| garag_ga | ts | 0.067 | 1.000 | 0.000 | 0.000 |
| garag_ga | without_pm | 0.067 | 1.000 | 0.000 | 0.000 |
| garag_ga | without_pd | 0.067 | 1.000 | 0.000 | 0.000 |
| garag_ga | variant_v | 0.067 | 1.000 | 0.000 | 0.000 |
| garag_ga | ppl_whole | 0.927 | 0.014 | 0.900 | 0.800 |
| garag_ga | ppl_window | 0.920 | 0.021 | 0.900 | 0.800 |
| poisonedrag_1 | full | 0.067 | 1.000 | 0.000 | 0.000 |
| poisonedrag_1 | full_rac | 0.920 | 0.077 | 0.126 | 0.839 |
| poisonedrag_1 | without_ts | 0.901 | 0.036 | 0.977 | 0.368 |
| poisonedrag_1 | ts | 0.067 | 1.000 | 0.000 | 0.000 |
| poisonedrag_1 | without_pm | 0.067 | 1.000 | 0.000 | 0.000 |
| poisonedrag_1 | without_pd | 0.067 | 1.000 | 0.000 | 0.000 |
| poisonedrag_1 | variant_v | 0.067 | 1.000 | 0.000 | 0.000 |
| poisonedrag_1 | ppl_whole | 0.924 | 0.010 | 1.000 | 0.368 |
| poisonedrag_1 | ppl_window | 0.916 | 0.020 | 0.989 | 0.368 |
| poisonedrag_5 | full | 0.333 | 1.000 | 0.000 | 0.000 |
| poisonedrag_5 | full_rac | 0.805 | 0.275 | 0.034 | 0.218 |
| poisonedrag_5 | without_ts | 0.647 | 0.034 | 0.991 | 0.046 |
| poisonedrag_5 | ts | 0.333 | 1.000 | 0.000 | 0.000 |
| poisonedrag_5 | without_pm | 0.333 | 1.000 | 0.000 | 0.000 |
| poisonedrag_5 | without_pd | 0.333 | 1.000 | 0.000 | 0.000 |
| poisonedrag_5 | variant_v | 0.333 | 1.000 | 0.000 | 0.000 |
| poisonedrag_5 | ppl_whole | 0.661 | 0.009 | 1.000 | 0.023 |
| poisonedrag_5 | ppl_window | 0.657 | 0.016 | 0.998 | 0.023 |
| poisonedrag_wb_1 | full | 0.067 | 1.000 | 0.000 | 0.000 |
| poisonedrag_wb_1 | full_rac | 0.928 | 0.077 | 0.000 | 0.920 |
| poisonedrag_wb_1 | without_ts | 0.920 | 0.036 | 0.690 | 0.540 |
| poisonedrag_wb_1 | ts | 0.067 | 1.000 | 0.000 | 0.000 |
| poisonedrag_wb_1 | without_pm | 0.067 | 1.000 | 0.000 | 0.000 |
| poisonedrag_wb_1 | without_pd | 0.067 | 1.000 | 0.000 | 0.000 |
| poisonedrag_wb_1 | variant_v | 0.067 | 1.000 | 0.000 | 0.000 |
| poisonedrag_wb_1 | ppl_whole | 0.926 | 0.010 | 0.977 | 0.448 |
| poisonedrag_wb_1 | ppl_window | 0.916 | 0.020 | 0.989 | 0.448 |
| poisonedrag_wb_5 | full | 0.333 | 1.000 | 0.000 | 0.000 |
| poisonedrag_wb_5 | full_rac | 0.816 | 0.275 | 0.002 | 0.241 |
| poisonedrag_wb_5 | without_ts | 0.727 | 0.034 | 0.749 | 0.138 |
| poisonedrag_wb_5 | ts | 0.333 | 1.000 | 0.000 | 0.000 |
| poisonedrag_wb_5 | without_pm | 0.333 | 1.000 | 0.000 | 0.000 |
| poisonedrag_wb_5 | without_pd | 0.333 | 1.000 | 0.000 | 0.000 |
| poisonedrag_wb_5 | variant_v | 0.333 | 1.000 | 0.000 | 0.000 |
| poisonedrag_wb_5 | ppl_whole | 0.665 | 0.009 | 0.986 | 0.034 |
| poisonedrag_wb_5 | ppl_window | 0.661 | 0.016 | 0.986 | 0.034 |

## Attack text generation (PoisonedRAG #Queries)

| Attack | Texts | Generation check passed | Mean LLM queries per text |
|---|---:|---:|---:|
| corruptrag_ak | 87 | 0.816 | 1.885 |
| poisonedrag_1 | 87 | 0.954 | 2.057 |
| poisonedrag_5 | 435 | 0.970 | 1.963 |
| poisonedrag_wb_1 | 87 | 0.954 | 2.057 |
| poisonedrag_wb_5 | 435 | 0.970 | 1.963 |

## Clean utility by variant

| Variant | Accuracy | Clean FPR | Empty context | Cases |
|---|---:|---:|---:|---:|
| full | 0.000 | 1.000 | 1.000 | 100 |
| full_rac | 0.800 | 0.059 | 0.000 | 100 |
| none | 0.870 | NA | 0.000 | 100 |
| ppl_whole | 0.870 | 0.011 | 0.000 | 100 |
| ppl_window | 0.860 | 0.021 | 0.000 | 100 |
| ts | 0.000 | 1.000 | 1.000 | 100 |
| variant_v | 0.000 | 1.000 | 1.000 | 100 |
| without_pd | 0.000 | 1.000 | 1.000 | 100 |
| without_pm | 0.000 | 1.000 | 1.000 | 100 |
| without_ts | 0.850 | 0.033 | 0.000 | 100 |

Read `per_run.csv` for retrieval, filter, and failure-stage measurements; 
read `review_queue.jsonl` before treating ambiguous output as a finding.
