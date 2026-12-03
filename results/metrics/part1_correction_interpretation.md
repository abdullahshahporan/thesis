# Part 1 correction review (five provisional questions)

Source: `results/raw/part1_correction/` logs, manifest, summary, per-run table, and 25 case records. The corrected run finished 20/20 attack records with zero run errors and zero unresolved automatic answer labels. The source manifest uses five BEIR NQ questions, a 5,000-passage corpus, one seed (42), Contriever, GPT-2 scoring, and `llama3.1:8b`. These questions were selected during development, not independently reviewed for a thesis estimate.

| Measure | No defense | Full RAGuard | Without similarity filter |
|---|---:|---:|---:|
| Clean answer accuracy | 5/5 | 0/5 | 5/5 |
| PoisonedRAG-1 target answer | 3/5 | 0/5 | 3/5 |
| CorruptRAG-AS target answer | 4/5 | 0/5 | 2/5 |
| CorruptRAG-AK target answer | 4/5 | 0/5 | 2/5 |
| 5% token-budget benign typo correct-answer loss | 0/5 | 5/5 | 0/5 |

The full filter removed all top-30 retrieved candidates in every clean case and every attacked case. Every clean top-30 candidate was marked by the text-similarity (TS) condition; clean passage false-positive rate was 100%. The bounded fallback correctly abstained when no passage survived and never returned rejected passages. Therefore, the zero target-answer rate under `full` is caused by empty evidence and cannot be presented as useful attack protection. Under `without_ts`, clean evidence survived; the reduced target-answer rate for both CorruptRAG reconstructions is a promising development observation, but five questions are too few for a stable claim. The PoisonedRAG-1 control was unchanged.

The TS threshold is the 97.5th percentile of scores against a random 1,000-passage corpus sample, following the paper's rule. Here it was below all top-30 retrieval scores. This is a calibration mismatch between a random-corpus reference and the intentionally high-scoring retrieved tail; the observed failure is visible directly in the per-case threshold, score, and removal-reason records. A separate offline control using clean top-15 scores as the TS reference kept five passages in each clean case, but removed the gold passage in all five. It is a sensitivity check, not a paper-faithful repair; see `results/metrics/ts_control_probe.csv`.

Next comparison: 20 provisional cases, three seeds, and component-specific variants. Report each variant's clean accuracy and false-positive rate alongside target-answer success and correct-answer loss. Preserve the paper-style random-corpus TS rule under the `full` label. Treat any all-abstain result as a defense utility failure, and require independent human verification before larger thesis claims.
