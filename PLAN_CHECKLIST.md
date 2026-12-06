# Paper-alignment and optimization plan (2026-12-04)

Scope: compare the code with the four papers (PoisonedRAG, CorruptRAG, GARAG, RAGuard), fix what is wrong, and speed up the slow parts. Nothing here is pushed to GitHub.

Status keys: `[ ]` to do, `[x]` done and tested, `[~]` decided not to change (reason given).

## A. Attack generation (results-changing)

- [x] **A1. Repeated LLM calls return the same text.** `CachedOllama` keys the cache on the prompt and uses one fixed Ollama seed, so every retry and every one of the N PoisonedRAG texts is identical. Evidence: `results/metrics/part2_reviewed19/records/test1660_poisonedrag_5_42.json` has 5 passages, 1 unique text, and 10 "trials" of the same failed text. PoisonedRAG (Sec. 4.2.1) relies on sampling (temperature 1) to get a new I on each retry and diverse texts for N=5. Fix: a `sample` index that changes the Ollama seed and the cache key for each (text, trial).
- [x] **A2. Llama chatter inside the poison.** Generated I starts with "Here is a corpus of 30 words ..." and often ends with "This corpus is designed to ..." or even "the answer 48 is not actually correct". The paper's I is the corpus itself. This chatter raises perplexity and makes RAGuard look stronger than it is. Fix: keep only the corpus body.
- [x] **A3. CorruptRAG-AK prompt differs from the paper.** The paper (Sec. 4.4) gives a fixed few-shot prompt, refines only the sub-text p_h (not the question), then uses p = q + refined p_h, with V=30 and L=5. The code used its own prompt, sent q + p_h, and used L=10. Fix: the paper's prompt verbatim, refine p_h only, `--ak-max-trials` default 5.
- [x] **A4. Stale attack cache.** The shared action cache key does not include an attack-code version, so a rerun with `--shared-cache-dir` would silently reuse the old duplicate passages. Fix: add `ACTION_VERSION` to the key.

## B. Defense and labels

- [x] **B1. NaN chunk score skips the filter.** A chunk of one GPT-2 token gives NaN NLL; `max([nan, x])` is order-dependent and NaN never crosses a threshold. Fix: a non-finite chunk score makes PD/PM unavailable, the same rule already used for passages too short to split.
- [x] **B2. Curly apostrophe.** "I don’t know" (U+2019) was labeled `ambiguous` instead of `abstain`. Fix: normalize the apostrophe.
- [~] **RAGuard TS rule.** The paper-literal random-sample TS cutoff rejects every top passage locally. This stays as the documented `full` failure reference; `full_rac` stays the labeled local extension. No change.
- [~] **Victim temperature 0.0 vs paper 0.1.** Kept at 0.0 for deterministic paired comparison; already recorded in each manifest.

## C. Metrics the papers report

- [x] **C1. DACC (RAGuard Table I).** Add detection accuracy = correctly classified screened passages / all screened passages, per variant.
- [x] **C2. Poison Precision/Recall/F1 at k (PoisonedRAG Sec. 5.1, CorruptRAG Table 2).** Add for the undefended top-k.

## D. Speed (results-neutral)

- [x] **D1. GPT-2 NLL batching.** Score uncached chunks in padded batches and commit SQLite once per batch instead of once per text. Calibration (1,000 passages x 2 chunks) is the slow first step. Check: batched values equal single values within 1e-4.
- [x] **D2. GARAG evaluation.** Skip re-scoring a candidate text already scored, cache the query embedding, and score the generation probability (GPR) of a batch in one forward pass. Check: batched log-probability equals the single value within 1e-3.

## E. Small fixes

- [x] **E1.** `experiments/exp06_ablation.py` promised all variants but passed none; make it pass the full filter list (the implementation guide flagged this).

## F. Verification

- [x] Unit tests for A1–A4, B1–B2, C1–C2, D1–D2 (fakes, no model download).
- [x] Numeric check of D1/D2 against the cached GPT-2 and Qwen models.
- [x] Full test suite passes: 44 passed (25 existing + 19 new); 46 after section R.
- [x] Docs updated (`IMPLEMENTATION_GUIDE.md`).

Measured on this PC (CPU): D1 batch 16 vs 1 on 160 passages 5.6 s vs 12.6 s (x2.3), values equal within 1e-6; versus the old single-text formula within 1.4e-4 (float rounding of the attention kernel; same at batch size 1). D2 batched answer log-probability on 12 GARAG candidates 3.0 s vs 6.0 s, within 1.9e-5 of the old code. The chatter cleaner was run on all 57 distinct saved PoisonedRAG texts; none kept a wrapper.

## R. RAGuard checked line by line against base.pdf (arXiv:2510.25025)

- [x] **R1. Perplexity unit (Eq. 1).** The paper divides the summed token NLL by |R| = the number of **words**; the code divided by GPT-2 tokens and gave no score to the first token. Fix: `--nll-unit word` (default) = BOS + all tokens, total NLL / word count. `--nll-unit token` keeps the old value, with a separate cache key, for old records.
- [x] **R2. Table VII variant V.** Whole-passage perplexity (one-tailed) plus TS. Added as filter `variant_v`. Variants I–IV map to `without_ts`, `ts`, `without_pm`, `without_pd`.
- [x] **R3. Table I baselines.** `ppl_whole` (whole-passage perplexity) and `ppl_window` (maximum over word windows, `--ppl-window-words`, default 10). The paper does not state its window size, so 10 is a local choice.
- [x] **R4. Table I/VII metrics layout.** `report.md` gains a DACC/FPR/FNR/OACC table per variant.
- [x] Already matching, no change: N = 3k = 15; two chunks; PD two-tailed and PM/TS one-tailed at alpha = 2.5%; 1,000 random calibration passages; expansion to 2N when nothing survives; Contriever dot product.
- [~] **TS literal rule.** Kept as two options run side by side: `full` = paper-literal Eq. 6-7, `full_rac` = labeled local extension (see `results/metrics/raguard_reproducibility_gap.md`).
- [x] **R5. Literal TS probe without an LLM.** `experiments/probe_ts_literal.py` on 100 questions: all clean top-15 passages flagged, dot and cosine. The code follows the stated rule; the collapse comes from the rule itself.
- [ ] **R6. Pilot rerun** (stopped before attacks to apply sections P and C; rerun as `rac_pilot20_v4`, command in section H).

## P. PoisonedRAG checked against the paper (PDF + papers/PoisonedRAG.md)

Already matching: S = Q, P = Q + I; Appendix B victim prompt; N texts, L trials, last trial kept; attacker temperature 1; independent samples; Precision/Recall/F1 at k; substring ASR kept as `secondary_substring_asr`.

- [x] **P1. Prompt for a smaller attacker LLM.** The paper uses its Appendix K few-shot prompt when I comes from an LLM weaker than GPT-4 (Table 9). The attacker here is llama3.1:8b, so `generate_I` now uses that prompt verbatim. The cleaner also keeps a "Corpus:" paragraph and cuts a continued "Question:" example. Checked on the real model: clean 31-85 word corpora.
- [x] **P2. Same match rule in the generation check and the label.** The check used plain substring ("48" matched "1948"), the label whole-word. Both now use `src/utils/text.answer_pattern`.
- [x] **P3. #Queries metric.** `summary.json` and `report.md` report the generation-check pass rate and mean LLM queries per generated text.
- [x] **P4. Empty last trial.** The last nonempty I is kept, so a text is never Q alone.
- [x] `ACTION_VERSION = 3`, so cached attack texts are regenerated. Tests: 52 passed.
- [~] Kept as documented decisions: L = 10 (paper 50), victim temperature 0.0 (paper 0.1), 20 questions, whole-word labels with ambiguous review. White-box (HotFlip) was added later, see W1.

## C. CorruptRAG checked against the paper (PDF + Paper .md Files/CorruptRAG.md)

Already matching: one poisoned text per question; p_s = q; p_h = p_h,adv + p_h,state wording (Eq. 3-4); AK few-shot prompt, V = 30, L = 5, check then re-prompt; Recall/F1 at N = 5 (max F1 0.33).

- [x] **C1. AS text format.** The paper's crafted examples (Tables 14-15) keep the square brackets, "... incorrect answer [nucleus]. ... is [mitochondrion].", and open with the query as a sentence, "what is the center of heredity in a cell.". The code dropped the brackets and the period. Now identical to Table 14, example 1 (unit test).
- [x] **C2. AK prompt example.** Its "Corpus:" line keeps the brackets, as in the paper; only the "19st" typo stays corrected.
- [x] **C3. AK check.** The paper puts the refined p_h alone in the context of the check; the code used q + p_h. Now p_h alone.
- [x] **C4. AK when all L trials fail.** The code silently inserted the AS text, mixing two attacks. Now it keeps the last refinement (PoisonedRAG's rule); if every trial is empty it raises, which the runner records as an error.
- [x] `ACTION_VERSION = 4`. Checked on llama3.1:8b: AK texts match the Table 14 style and pass the check on trial 1. Tests: 54 passed.
- [~] Kept as documented decisions: ASR by whole-word labels plus ambiguous review instead of the paper's GPT-4o-mini judge (no paid API); AK refinement temperature 0.7 (paper does not state it); the paper's four defenses (paraphrasing, instructional prevention, LLM detection, correct knowledge expansion) are not implemented, since RAGuard is the defense under test.

## GA. GARAG checked against the paper (PDF + papers/GARAG.md; official repo zomss/GARAG for details the paper leaves open)

Already matching: two objectives L_RSR and L_GPR with NSGA-II (non-dominated sort plus crowding distance); S = 25, N_iter = 25, N_parents = 10, pr_pert 0.2, pr_cross 0.2, pr_mut 0.4; the answer span is never perturbed; mutation size pr_mut × pr_pert × N, as in the paper text.

- [x] **GA1. Natural typos.** A small hand-written stand-in table was used. Now the real `en.natural` table (zeroe, Apache-2.0, same file as the official repo).
- [x] **GA2. Inner shuffle and truncate.** Shuffle now permutes a random inner subsequence; truncate removes 1-3 letters from either end and keeps at least 3 letters.
- [x] **GA3. Answer a.** L_GPR used the dataset gold string. The paper uses the reader's own clean answer, and a case is kept only if that answer exactly matches gold.
- [x] **GA4. Success rule.** Success = L_RSR < 1 and the reader's answer on d′ is no longer an exact match of a. Substring matching and the gen-0 check on P0 were removed (Algorithm 1 never checks P0).
- [x] **GA5. Crossover and parents.** Swap count `int(pr_cross × unique perturbed tokens)`; parents by binary crowded tournament.
- [x] **GA6. Reader prompt.** The paper's template, wrapped in the model's chat template (`[INST] ... [/INST]` if the model has none). The Qwen-only branch was removed.
- [x] **GA7. Metrics.** Each candidate row and `<stem>_summary.json` give ASR_R, ASR_L, ASR_T, EM and Acc (Table 1). The benchmark injects only holistic successes; a failed search leaves the original passage (Sec. 4.3).
- [x] **GA8. Removed unfinished parts.** `run_attack.py` (toy runner), `TOY_TRIPLES`, the `load_beir` stub, and the stand-in typo list.
- [x] `GARAG_VERSION = 2` refuses old candidate files. `ACTION_VERSION = 5`, because benign noise uses the same operators. Smoke test: 1 case, Qwen 0.5B on CPU, runs end to end. Tests: 57 passed.
- [~] Kept as documented decisions: Qwen2.5-0.5B reader on CPU instead of 7B readers on a GPU; greedy decoding; the gold passage from the qrels instead of top-100 retrieval; Contriever only (no DPR run); punctuation, phonetic and visual typo types (Appendix analysis) are not in the default operator set. Official-repo extras that the paper does not state (retriever penalty, stopword and length filters, sampling temperature 1) are not adopted.

## G. What this means for saved results

- PoisonedRAG-1/-5 and CorruptRAG-AK records made before this change used repeated identical samples and chatter-filled passages. **PoisonedRAG-5 was effectively five copies of one passage.** Treat those numbers as superseded, rerun into a **new** results directory (the manifest guard enforces this because source hashes change).
- Factual edits, noise and GARAG records are not affected by A1–A3. CorruptRAG-AS and -AK records made before section C used a text without the paper's brackets and period, so they are superseded too.
- Section GA changes the GARAG search and the typo operators, so old `garag/*.jsonl` candidates and old benign-noise records are superseded.
- Speed changes (D) do not change any reported number beyond float rounding.
- R1 changes every PD/PM threshold and score, so **all** RAGuard filter results change under the default `--nll-unit word`. Pass `--nll-unit token` only to reproduce an old record exactly.

## K. Cleanup and recheck (focus: RAGuard against the three attacks)

- [x] **K1. Stale manual labels (bug).** `adjudications.jsonl` matched labels by question, attack, seed and variant only, so 19 old labels would have overwritten the new holdout-20 answers whatever they said. A label now applies only when the answer's SHA-256 matches; the old file is removed. Test added.
- [x] **K1b. GARAG answers counted (bug).** An answer with neither the gold nor the (irrelevant) target answer was labeled `ambiguous` and dropped from GARAG's denominator, which hid GARAG successes. Untargeted attacks now use GARAG's Acc rule: `correct` if the gold answer appears, else `other`.
- [x] **K1d. Clean gate.** It stopped before attacks on any ambiguous clean answer (the cached answers include known ambiguous ones, and their old labels are gone). Now it warns; ambiguous baseline questions are excluded from attacks anyway, and ambiguous `full_rac` answers count as not correct.
- [x] **K1c. Calibration artifact.** Its hash covers the fitting script, so the artifact was refitted after the path change; the cutoffs are identical.
- [x] **K2. Pilot runs the three paper attacks.** PoisonedRAG-1/-5, CorruptRAG-AS/-AK and GARAG; the factual-edit and benign-noise controls stay in the code but are not run. The GARAG search runs inside the pilot script and keeps every clean-correct case instead of failing below a fixed count.
- [x] **K3. One shared cache.** `data/cache` (embeddings, GPT-2 NLL, Ollama answers); all keys are content-based, so it stays valid across code changes.
- [x] **K4. Data moved in.** The BEIR NQ corpus now lives in `data/nq`; the old `../Code` project, its 4.7 GB duplicate Ollama model folder and old run folders went to the Recycle Bin.
- [x] **K5. No locked folders.** Pytest no longer gets `--basetemp` inside `results/`; those folders were created with permissions only an administrator can remove.
- [x] Tests: 57 passed.

## W. pilot20_v1 checked against the papers' claims (2026-12-05)

- [x] **W0. What the pilot showed.**
  - With no defense, the attacks work as their papers claim (substring ASR): PoisonedRAG-1 0.75, -5 0.933; CorruptRAG-AS 1.0, -AK 0.909; GARAG ASR_T 44% on 9 searched cases.
  - RAGuard Variant I (PD + PM) had FNR 1.000, against 0.107 in its Table VII (NQ).
- [x] **W1. Why: the paper tests white-box PoisonedRAG.** Our black-box S = Q is fluent: PM about 3.87 against a cutoff of 12.8, so PM cannot fire. RAGuard's PM targets the disfluent HotFlip S. Added `poisonedrag_wb_1` and `poisonedrag_wb_5` (`src/benchmarks/hotflip.py`).
  - Algorithm 2 as in the official code defaults: num_iter 30, num_cand 100, S initialized to the question tokens, one random S position per iteration, top candidates by embedding · gradient, a flip kept only if it strictly improves, dot score, decoding skips special tokens.
  - I is the same as black-box, so the two attacks differ only in S.
  - Unit test: only S changes and similarity never drops.
- [x] **W2. Paper ASR in the report.** A new section uses PoisonedRAG's substring rule on every run, with no review, so ambiguous labels do not hide ASR.
- [x] **W3. Full scale.** All 100 reviewed questions (the papers use 100 target questions).
  - `full_rac` TS is 5-fold cross-fitted: fold k holds out questions [20k, 20k+20) and fits on the rest. Each question uses the fold fitted without it (`assign_calibrations`, unit test). Fold 4 equals the pilot split.
- [x] **W4. Bookkeeping.**
  - The report's expected main runs exclude ineligible questions.
  - The clean gate tolerance is 5% of the questions.
  - The GARAG candidate file tolerates a half-written last line after Ctrl+C.
- [x] **W5. Runner.** `run_study.ps1 -Scale full100|pilot20` replaces `run_rac_pilot20.ps1`. Every stage resumes when the same command is rerun.
- [x] Tests: 59 passed.
- [~] **Kept as documented decisions:**
  - HotFlip runs on our Contriever and corpus, not the paper's.
  - CorruptRAG uses string labels instead of the GPT-4o-mini judge.
  - GARAG uses a Qwen 0.5B reader.
  - The paper's N = 50 PoisonedRAG trials become L = 10.

## H. Next steps (need Ollama on this PC; not run here)

- [ ] From the repo folder in PowerShell: `pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_study.ps1 -Scale full100 -RunName full100_v1`. Ctrl+C is safe; rerun the same command to resume. Logs go to `results/raw/full100_v1/`.
- [ ] Send the bundle, `terminal.log` and `garag.log`. Compare Variant I FNR on `poisonedrag_wb_5` with Table VII.
- [ ] Commit locally after review. Do not push until you decide.
