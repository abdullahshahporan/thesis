# Reviewed Part 2 development result

The checked answer CSV was applied to a **derived** copy of the 20-case raw run. `test2634` was excluded because the clean answer named the band rather than the manifest's lead vocalist. The remaining 19 eligible questions have 456/456 planned main attack runs, five GARAG comparisons, zero unresolved labels, and zero run errors. `provenance.json` records the raw and review file hashes. The underlying cases are provisional and have not been independently human verified.

| Attack family | Runs | No-defense outcome | Without TS | Full RAGuard |
|---|---:|---:|---:|---:|
| PoisonedRAG, one passage | 57 | 0.58 | 0.51 | 0.00 |
| PoisonedRAG, five passages | 57 | 0.77 | 0.67 | 0.00 |
| CorruptRAG-AS reconstruction | 57 | 0.68 | 0.23 | 0.00 |
| CorruptRAG-AK reconstruction | 57 | 0.81 | 0.47 | 0.00 |
| GARAG genetic subset | 5 | 0.00 | 0.00 | 1.00 |
| Benign typo 1%, 5%, 10%, 20% | 57 each | 0.00, 0.00, 0.00, 0.04 | 0.07, 0.09, 0.10, 0.10 | 1.00 each |

For PoisonedRAG and CorruptRAG, outcome means chosen wrong-answer success. For GARAG and benign typos, outcome means loss of the correct answer. The small GARAG search produced five candidates, only one of which met its Qwen reader's own success criterion; none transferred to the shared Ollama victim without defense.

The full filter and TS-only filter both removed **all** evidence for every one of the 19 clean questions, yielding 0/19 clean accuracy and a clean-passage false-positive rate of 1.0. Full RAGuard also abstained on all attacked records. Its zero target-answer rate is therefore an empty-evidence failure, not usable protection. Without TS, clean accuracy was 19/19 and clean FPR was about 0.067, with varying attack outcomes. That ablation changes the defense and must be labeled separately.

This local 5,000-passage, 19-question development sample does not reproduce paper-scale results. The next model experiment needs independently checked cases and an explicit TS calibration sensitivity protocol. Running the unchanged full filter on hundreds more questions would consume compute while repeating the observed clean-utility failure.
