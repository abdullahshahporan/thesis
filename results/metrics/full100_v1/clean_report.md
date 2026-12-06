# 100-case clean preflight

Clean records: 100/100; unresolved variant labels: 40.

| Variant | Correct | Ambiguous | Empty context | Clean FPR | Gold retained |
|---|---:|---:|---:|---:|---:|
| none | 87 | 8 | 0 | NA | 95 |
| full | 0 | 0 | 100 | 1.000 | 0 |
| full_rac | 80 | 8 | 0 | 0.059 | 86 |
| without_ts | 85 | 8 | 0 | 0.033 | 93 |
| ts | 0 | 0 | 100 | 1.000 | 0 |
| without_pm | 0 | 0 | 100 | 1.000 | 0 |
| without_pd | 0 | 0 | 100 | 1.000 | 0 |
| variant_v | 0 | 0 | 100 | 1.000 | 0 |
| ppl_whole | 87 | 8 | 0 | 0.011 | 95 |
| ppl_window | 86 | 8 | 0 | 0.021 | 93 |

A full attack comparison requires clean-answer eligibility review and a separately labeled similarity-calibration sensitivity protocol.
