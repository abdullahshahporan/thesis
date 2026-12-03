# 100-case clean preflight review

The user-reviewed NQ candidate sheet yielded 107 structurally valid accepted rows; the first 100 were frozen for this pilot. All 100 clean-only records completed with zero run errors. The automatic scorer left 35 ambiguous variant labels across 11 distinct outputs; assistant answer review resolved them in a derived copy. The original raw records and bundle remain unchanged. The answer-review comments are in `results/metrics/part3a_clean_review.csv` and the derived file hashes are in `provenance.json`.

| Variant | Correct answers | Empty contexts | Clean passage FPR |
|---|---:|---:|---:|
| No defense | 92/100 | 0/100 | — |
| Full RAGuard | 0/100 | 100/100 | 1.000 |
| Without TS | 92/100 | 0/100 | 0.039 |
| PD only | 92/100 | 0/100 | 0.035 |
| PM only | 92/100 | 0/100 | 0.013 |
| TS only | 0/100 | 100/100 | 1.000 |

The gold passage appeared in the unfiltered top five for 95/100 cases and remained in the `without_ts` context for 94/100. The full and TS-only filters kept no passage in any case. This repeats the Part 1 and Part 2 clean-utility failure on a larger independently source-reviewed set. An offline **non-paper** control that uses clean top-15 retrieval scores as the TS reference kept some evidence in all 100 cases but retained the gold passage in only 7/100; see `results/metrics/part3a_ts_control_probe.csv`. That control is not a validated replacement for the paper's random-corpus rule.

The 100-case sample has five no-defense abstentions and three non-gold answers after review. Attack outcomes should use the 92 clean-correct cases as the eligible denominator while recording all eight exclusions. The next attack pilot keeps the original full filter as a clearly labeled failure reference and compares component ablations under the same questions, corpus, victim, and prompts. It includes one- and five-passage PoisonedRAG, two locally reconstructed CorruptRAG variants, factual edits, four benign typo budgets, and five GARAG genetic candidates. Results remain a scaled local pilot, not the published paper percentages or the 300–500-case main study.
