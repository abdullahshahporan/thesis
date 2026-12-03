# Audit of previous implementation and saved results

The new codebase's first smoke run is audited separately in
`results/metrics/part1_interpretation.md`. Its raw `results/raw/part1` records
remain unchanged; a corrected smoke run is prepared before expanding the study.

Source: `../Code/poisonedrag-thesis/` (read only). Machine-readable counts: `results/metrics/legacy_audit.json`.

## What was implemented

- The prior package ran BEIR Natural Questions on a 5,000-passage sampled corpus, Contriever retrieval, Ollama `llama3.1:8b` generation, GPT-2 mean NLL, and top-15 RAGuard filtering with three criteria.
- It tested PoisonedRAG additions, factual replacements, and random answer-preserving GARAG-style typos. Its five-case GARAG genetic search driver existed, but no validated generated candidate file or GA result was found in the saved study.
- CorruptRAG-AS and AK were not previously implemented. This project adds local reconstructions of the paper's one-passage methods; these are **not** author-released benchmark samples.

## Saved results and limitations

| Previous run | Attack records | Clean no defense | Clean RAGuard | Clean-passage FPR | Assessment |
|---|---:|---:|---:|---:|---|
| Five-case smoke | 15/15 | 5/5 | 0/5 | 1.000 | Complete as a local smoke check; sample is too small for a broad claim. |
| Thirty-case study | 495/600 | Printed 1.000 | Printed 1.000 | 1.000 | Incomplete and unsuitable as a thesis result. |

The 30-case run skipped five cases because the clean answer did not meet its string-match criterion. Five factual-sentence rewrites errored. Its review queue has **1,100** unresolved answer judgments: **962** clearly contain an abstention phrase and **138** need closer reading. The old summary computed accuracy after excluding answers labeled `ambiguous`, so its printed 1.000 values are conditional on a severely reduced denominator. The raw records remain in the original folder.

The five-case smoke showed that RAGuard blocked target-answer success in some attack conditions, but also removed all clean retrieved passages and reduced clean accuracy from 5/5 to 0/5. This tradeoff is the important result to investigate, not a proof of effective protection. The paper's TS rule calibrates against a random corpus sample and applies an upper similarity cutoff to top retrieved passages; a high false-positive rate can arise under this choice. The new runner records per-passage removal reasons and a separate clean-reference calibration control.

The case manifest states `reviewed=true` but its review notes explicitly say assistant source-passage review and request independent verification. A supervisor or researcher must verify the question, source passage, correct answer, and wrong target answer before these cases become thesis evidence. The pilot20 file selects 20 of the 25 old clean-eligible cases; it is a **development subset selected using prior clean outputs**, not an independent test set.

## Changes in this project

- Added paper-template CorruptRAG-AS and bounded model-refined AK, each inserting one passage.
- Added ten filter/expansion variants, attacked versus clean-reference calibration, 2/3/4-chunk sensitivity, configurable `k`, `N`, alpha, sample size, dot/cosine, and a bounded empty-set scan.
- Distinguishes targeted answer success from answer-preserving noise loss. Explicit abstentions count as incorrect; unresolved outputs remain in a review queue and rate bounds.
- Logs source hashes, model digests/revisions, corpus hash, prompts, calibration IDs, retrieved IDs, per-passage scores, decisions, latency, and paired statistics.
- Preserves the original project and saved results without modification.

## Remaining validation gates

1. Independently verify the 30 existing case labels and produce new 100-case pilot and 300–500-case main manifests. The current files contain 5, 20, and 30 provisional cases only.
2. Run the five-case smoke in this new codebase, inspect `review_queue.jsonl`, and check clean utility before using any attack-success percentage.
3. Generate and inspect five GARAG genetic candidates using `experiments/run_garag_subset.py`; only then use `exp05_garag.py`.
4. Run 100/300–500-case experiments only after the reviewed manifests and adequate compute are available. This local 5,000-passage Ollama setup is a scaled comparison, not a numerical reproduction of RAGuard's published large-corpus results.
