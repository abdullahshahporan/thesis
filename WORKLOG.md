# WORKLOG: read this first in a new session

State as of 2026-12-05. Goal: test RAGuard (arXiv:2510.25025) against PoisonedRAG, CorruptRAG and GARAG, each implemented from its paper. The user runs every experiment from their own terminal and sends the logs back; Claude does not run model experiments. Do not commit or push unless asked. Commit messages carry no Claude attribution.

## How a run works

```powershell
cd 'E:\KUET\CSE 4000\rag-security-benchmark'
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_study.ps1 -Scale full100 -RunName full100_v1
```

`-Scale pilot20` runs only the 20 held-out questions (fold 4). The run needs Ollama serving `llama3.1:8b` and Python at `%LocalAppData%\Python\pythoncore-3.14-64\python.exe`. Steps:

1. Unit tests (model-free).
2. GARAG search (`run_garag_subset.py`, Qwen2.5-0.5B reader on CPU) over all questions, written to `data/benchmark_samples/garag/candidates_<Scale>.jsonl`.
   - The file is appended after each case, and the search resumes from it; a half-written last line is dropped.
   - `candidates_full100.jsonl` already holds the 9 pilot rows.
   - Each clean-correct case takes about 6 min.
3. RAC calibration, 5-fold cross-fitted, written to `data/calibration/rac_fold<k>.json`.
   - Fold k holds out questions [20k, 20k+20) of `cases_pilot100_human.jsonl`; `assign_calibrations` gives every question the one fold fitted without it.
   - Fold 4 equals the old dev80/holdout20 split.
4. Clean run with all 10 filters, then `summarize_clean_preflight.py` and `gate_rac_clean.py`.
   - Gate tolerance is 5% of the questions (minimum 1).
   - Ambiguous answers only produce a WARN.
5. Attack run with six main attacks: `poisonedrag_1`, `poisonedrag_5`, `poisonedrag_wb_5`, `poisonedrag_wb_1`, `corruptrag_as`, `corruptrag_ak`. `garag_ga` is added for every question whose candidate is holistic (rsr < 1 and gpr < 1).
6. Completeness check: main records = eligible × 6, and no errors.

**Resume:** Ctrl+C at any point is safe. Rerunning the same command with the same `-RunName` continues where it stopped. All of these are kept:
- finished GARAG cases;
- fold artifacts;
- clean and attack records (`write_json` is atomic);
- the action cache (including HotFlip texts);
- the Ollama answer cache.

Use a new `-RunName` only after a code change, because the manifest guard refuses mixed code.

Outputs in `results/raw/<RunName>/`: `terminal.log`, `garag.log`, `clean/`, `attack/` (`report.md`, `summary.json`, `per_run.csv`, `records/`), and `<RunName>_bundle.zip`, which also contains the GARAG candidates and the fold artifacts.

## pilot20_v1 results (2026-12-04, 20 held-out questions, 15 clean-eligible)

- **No-defense ASR (paper substring rule):** PoisonedRAG-1 0.75, PoisonedRAG-5 0.933, CorruptRAG-AS 1.0, CorruptRAG-AK 0.909. These are in line with the attack papers' claims (high ASR with few texts).
- **Variant I (`without_ts`, PD + PM):** FNR 1.000 on every attack, against the paper's NQ Variant I FNR 0.107 (Table VII).
  - Cause: the paper tests WHITE-BOX PoisonedRAG (its Sec. on threat model, HotFlip S), whose token-flipped S is disfluent, so PM fires.
  - The pilot used black-box S = Q, which is fluent: PM about 3.87 against a cutoff of 12.8.
  - So the pilot did not test the paper's claim. The white-box attack was added for that.
- **`full` (literal TS):** flags 100% of passages (the known literal-TS collapse).
- **`full_rac`:** FNR 0.067–0.133 with clean FPR 0.057.
- **GARAG:** 9 cases searched, ASR_T 44%, 3 `garag_ga` records.
- **Labels:** 54 ambiguous labels. The new "Paper ASR" section in `report.md` uses the substring rule and needs no review.

## Changes on 2026-12-05 (after the pilot)

- **White-box PoisonedRAG:** `src/benchmarks/hotflip.py`, kinds `poisonedrag_wb_1` and `poisonedrag_wb_5`.
  - Follows the official code defaults: num_iter 30, num_cand 100, S initialized to the question tokens, random S position per iteration, a flip is kept only if it strictly improves, dot score, decoding skips special tokens.
  - I is the same as black-box. The RNG is keyed by seed|qid|j, so the attack is deterministic.
  - wb_1 reuses wb_5's first text (memo).
- **Cross-fitted RAC calibration:** `fit_retrieval_calibration.py --fold k --folds 5`, `calibration.assign_calibrations`, and `--rac-calibration` accepts a comma-separated list.
- **Report:** new "Paper ASR" section (PoisonedRAG substring rule). The expected main runs now exclude ineligible questions.
- **Gate:** tolerance is 5% of the questions.
- **GARAG:** `read_candidates` tolerates a half-written last line; the cap is `--limit`; `GARAG_VERSION` = 2.
- **Runner:** `run_study.ps1` replaces `run_rac_pilot20.ps1`. The old `rac_dev80_top30.json` was deleted (fold 4 replaces it).

## full100_v1 first attempt (2026-12-05): stopped at the clean gate

- **GARAG:** 36 of 100 cases searched (the rest failed the reader's exact-match condition). 13 holistic candidates, ASR_T 36%.
- **Gate:** `full_rac` correct 80 against the baseline's 87, a loss of 7 where at most 5 is allowed. The other four checks passed (clean FPR 0.059, gold kept 86/95, 0 empty contexts).
- **Lost questions:** all 7 lost the rank-1 gold passage.
  - 5 by TS (test1013, test163, test2922, test574, test733), with the gold's ts just above the fold cutoff. Fold 0 alone lost 3.
  - 2 by the paper's PD (test3055, test799); `without_ts` loses those too.
- **Verdict:** not a bug. It is the out-of-sample cost of the rank-1 TS cutoff, which is fitted on about 80 points.
- **Rule:** do not retune `full_rac` on these questions (that would be post hoc). The paper variants do not depend on the gate.
- **Resume:** with `-ContinuePastGate`, the run resumes and reports the gate failure as a result.

## What to check in the full100 logs

- **Clean stage:** `full` abstains (known); `full_rac` passes the gate.
- **White-box texts:** records `*_poisonedrag_wb_*` should show S as token-flipped text followed by I. Compare the PM and PD scores of white-box and black-box texts.
- **Paper claim to test:** Variant I FNR on `poisonedrag_wb_5` should be near the paper's 0.107. If it stays high, compare the PM z-scores of the wb texts.
- **GARAG:** the count of holistic candidates in `garag.log` and `candidates_full100_summary.json`.
- **Labels:**
  - Targeted attacks get `correct`, `target`, `abstain` or `ambiguous`.
  - GARAG and noise get `correct` or `other`.
  - Manual labels need `answer_sha256`.

## Implementation decisions and deviations (details in PLAN_CHECKLIST.md)

- **RAGuard:**
  - N = 3k = 15, two chunks, PD two-tailed, PM and TS one-tailed, α = 2.5%, S = 1000, fallback up to rank 30.
  - Eq. 1 NLL is per word.
  - Variants I–V are `without_ts`, `ts`, `without_pm`, `without_pd`, `variant_v`. Baselines are `ppl_whole` and `ppl_window`. `full_rac` is our extension.
- **PoisonedRAG:**
  - I comes from the Appendix K few-shot prompt; L = 10 (paper 50).
  - Black-box S = Q; white-box S from HotFlip on Contriever.
- **CorruptRAG:**
  - Tables 14–15 text; AK uses V = 30, L = 5, temperature 0.7.
  - ASR uses string labels plus the substring rule instead of a GPT-4o-mini judge.
- **GARAG:**
  - Paper GA defaults; natural typos come from `en.natural`.
  - Qwen 0.5B reader on CPU, greedy decoding, gold passage only, Contriever only.
- **Victim:** temperature 0.0. Corpus: 5,000 NQ passages.

## Housekeeping

- The NQ corpus lives in `data/nq`. `results/report/` holds the user's progress report; keep it.
- Locked `results/raw/*pytest*` folders, `../.pytest_cache` and `../Code` need an administrator to delete.
- Do not use pytest `--basetemp`.

## Next

1. The user runs full100 and sends the bundle, `terminal.log` and `garag.log`.
2. Compare Variant I on white-box PoisonedRAG with the paper's Table VII. Review ambiguous answers if needed.

## 2026-12-06: results published

- Pushed to origin/main (4 commits, b45bfdd..0b5e87a). `data/queries/cases_reviewed.jsonl` is deleted locally but kept in git on purpose (`prepare_review_queue.py` reads it).
- `experiments/export_results.py` writes `results/metrics/full100_v1/`; `notebooks/result_analysis.ipynb` reads only that folder.
- `summary.json` now also has `mcnemar_full_rac_minus_none`. The old `mcnemar_first_seed_question_level` key is full vs none (that was the source of the wrong "76").
- 60 unit tests. The user reviewed the 361 ambiguous answers by hand; no adjudication file exists, so the rates still use the automatic labels.

## 2026-12-15: audit fixes, `full_rac_sr`, Kaggle stage 1

- **Audit** (`audit/`, 2026-12-14) acted on:
  - AUD-002: the manifest now records `git` (commit and changed code files), `device`, `python`, and HF snapshot hashes from the local cache.
  - AUD-003: `experiments/analyze_saved_records.py` writes `verified_only_sensitivity.csv`. AS is a template and has no verified-only row.
  - AUD-004/005: README wording updated. `run_study.sh` checks the frozen inputs before model work and writes `input_sha256.txt`.
  - AUD-006/007/009: the deck slide 22 and the report wording were fixed (pages unchanged). After that the user said not to work on slides or the report.
  - AUD-008: `prepare_review_queue.py` takes `--exclude`, `--output`, `--seed` and refuses to overwrite. The export and validate scripts take a later queue.
  - Not done: AUD-001, the blinded human label review. It is the user's manual work.
- **`full_rac_sr`** (`src/defense/raguard.py`):
  - The TS cutoff comes from the passage's rank among the passages not yet removed.
  - Replay on full100_v1 (`rac_rule_replay.csv`):
    - PoisonedRAG-5 gold kept 7 → 71, any poison kept in top 5 8 → 19;
    - white-box 5: gold kept 7 → 77, poison kept 1 → 7;
    - clean: kept set the same as RAC in 97/100 questions.
  - It was designed on full100_v1, so that run is development evidence for it.
  - `gate_rac_clean.py --variant` selects the gated rule.
- **run_study.sh:** new env vars `ATTACKS`, `RUN_GARAG`, `GATE_VARIANT`. The `full_rac_sr` filter was added. `run_study.ps1` was not updated.
- **Kaggle:** `../kaggle/` holds `rag_code.zip`, `rag_data.zip`, `stage1_english_poisonedrag.ipynb` and `README.md`.
  - Run `kaggle_en_prbb_v1`: 100 cases, poisonedrag_1 and 5, `RUN_GARAG=0`, `CONTINUE_PAST_GATE=1`.
  - Rebuild the zips after any code change.
- Tests: 62 passed.
- **Next:** the user runs stage 1 and sends `*_send_back.zip`. Bangla and Banglish need decisions first: case source, retriever (mContriever?), victim model, and the PD/PM scorer.
- **2026-12-15 later:** the user wants a bigger answering model for the final test.
  - The stage-1 notebook now uses `gemma3:27b` (about 17 GB, split over T4 x2) with run name `kaggle_en_gemma27b_prbb_v1`.
  - The attacker stays `llama3.1:8b`, so the cached poison texts are reused.
  - About 1,876 victim calls were cached for all of full100_v1; this run needs fresh victim calls.

## 2026-12-15 (later): large automatic English run (SCALE=auto)

- The user wants several thousand questions and chose 2,230 automatic cases over the full NQ corpus (2,681,468 passages).
- **Cases:** `experiments/build_auto_cases.py`.
  - Answers come from NQ-open validation, matched by normalized question text: 2,255 matched, 37 have no alias in a gold passage.
  - Targets come from `llama3.1:8b`, checked automatically.
  - The 100 human cases keep their own answer and target. NQ-open aliases that overlap the target are dropped; test2581 lists Qin, Ming and Qing.
  - The order is shuffled (seed 42) and trimmed to a multiple of 5.
  - It also writes `*_spot_check.csv` (100 random rows) and `*_build.json`.
- **Loader:**
  - `Case.aliases`;
  - `load_cases(auto=True)` (answer and target up to 5 words);
  - `validate_cases(auto=True)` (the answer must appear and the target must not; no one-token GARAG rule);
  - `sample_corpus` returns the whole corpus in id order when everything fits.
- **Scale fixes:**
  - `Index` shares the base vectors, ids and positions. Added poison goes into `extra`, and only REPLACE copies.
  - Base scores are cached for one query.
  - `top_order` is deterministic, with ties broken by index.
  - `candidate_context` builds sim and texts only for the top max(N, max_scan, 100).
  - Embeddings are written in chunks into one array.
  - The RAC fit uses 64-question products and `np.partition`; a test shows it equals the old loop.
- **`answer_label(..., aliases)`:** any alias counts as correct.
- **run_benchmark `--auto-cases`:** GARAG and `--require-human-verified` are refused.
- **run_study.sh `SCALE=auto`:**
  - builds the cases (step 0) and uses corpus 2,681,468;
  - refits RAC by 5-fold cross-fitting into the run folder;
  - uses `FILTERS=none,full,without_ts,full_rac,full_rac_sr` and `RUN_GARAG=0`.
- **Kaggle:** `../kaggle/stage1_english_auto_2k.ipynb`.
  - Sessions stop after `HOURS=10.5`; resume by attaching the previous output.
  - The NQ corpus goes to `/tmp/beir` through a symlink, which is removed before saving.
  - Run name: `kaggle_en_auto_gemma27b_prbb_v1`.
  - Estimate: about 27-30 GPU hours.
- **Tests:** 71 passed.
- **Dry run:** the builder ran with a fake LLM on local data and wrote 2,230 cases (100 human); they load and validate.
- **Not run:** anything with a real model at the 2.68M scale; memory and time are estimates.
- **Analysis note:** the 100 human cases are inside the 2,230 and `full_rac_sr` was designed on them. Report results with and without them.

## 2026-12-15: Kaggle send-back kaggle_en_gemma27b_prbb_v1 (100 cases, gemma3:27b victim, llama3.1:8b attacker)
- Run complete: 168/168 main records, 0 errors, 285 ambiguous labels (not reviewed). Git commit is None in the manifest (zip upload has no .git).
- Clean (100): none correct 84; full_rac = full_rac_sr correct 76, abstain 14, clean FPR 0.054-0.059, gold kept 95 -> 86. Clean gate FAILED only on "accuracy loss <= 5 questions" (loss 8).
- PoisonedRAG-1 (84): none correct 26 / target 17 / ambiguous 41; full_rac and full_rac_sr both correct 66 / target 3 / abstain 7.
- PoisonedRAG-5 (84): none target 73; full_rac correct 9 / target 7 / abstain 61; full_rac_sr correct 56 / target 13 / abstain 7 (DACC 0.915, FPR 0.077).
- Local paper rule (full) still empties every context (clean FPR 1.0), so its ASR 0 is not a real defense result.
- Files: Kaggle Output/kaggle_en_gemma27b_prbb_v1_send_back.zip. Next: large SCALE=auto English run on Kaggle.

## 2026-12-16: 2k auto run session 1 lost to embedding
- Session 1 (T4 x2, HOURS 10.5) spent all its time embedding the 2.68M NQ passages (2,359,296 done, about 67 passages/s, fp32, one GPU, batch 32) and stopped with code 124. The embeddings were only saved at the end, so nothing was kept. Cases built: 2,180 (cases file and LLM cache are in the session output).
- Fix: cached_embeddings saves each 65,536-passage chunk to `<stem>.parts/` (atomic rename) and resumes from it; joined into the usual .npy at the end. Contriever.encode sorts texts by length, `bulk=True` uses batch x8 and DataParallel over all GPUs, `RAG_EMBED_DTYPE=float16` runs CUDA autocast (cache key gets `|float16`; manifest records `embed_dtype`). Notebook sets float16 and stops the Ollama models before the run; torch.cuda.empty_cache() after embedding.
- Tests: 73 passed (2 new in test_auto_scale.py). rag_code.zip and stage1_english_auto_2k.ipynb rebuilt.

## 2026-12-16: 2k auto run session 2 send-back
- Cases: 2,255 matched, 37 no alias in gold, 54 target failures, 2,180 written (100 human). Session 2 re-embedded (fp16, both T4s), fitted RAC folds 0-4, and logged at least 1,690/2,180 clean questions before the time limit (stdout is block-buffered, so records on disk may be a few more). No attack records yet. Kaggle tests: 71 passed, 2 skipped.
- run_study.sh now skips a RAC fold whose rac_fold$k.json already exists (resumed sessions). rag_code.zip rebuilt.

## 2026-12-17: Lab PC plan (RTX 4070 12 GB, 32 GB RAM, Windows): English + Bangla + Banglish, all gemma3:27b
- Guide: `../INSTRUCTION.md` (Bangla). Lab scripts in `lab/`: `setup_lab.ps1` (Admin, once), `watchdog.ps1` (task RAG-Watchdog, every 30 min + at boot, no login needed), `queue.sh` (job queue, resumable, max 3 fails per job), `status.ps1`, `anydesk_check.ps1` (task RAG-AnyDesk-Check, hourly; keeps service up, never accepts requests: unattended access + ACL set by hand), `import_kaggle_output.ps1`, `requirements-lab.txt`.
- Queue order: en (`lab_en_auto_gemma27b_v1`, reuses imported Kaggle caches) -> bn_native_data -> bn_native (`lab_bn_native_gemma27b_v1`, TyDi QA bn + MIRACL bn corpus) -> nq_bn_data (NLLB-600M translation of questions + full NQ corpus) -> nq_bn (`lab_bn_nq_gemma27b_v1`) -> banglish_data -> banglish (`lab_banglish_gemma27b_v1`). State in `lab/state/`, logs in `lab/logs/`.
- Language support: `RAG_LANG=bn` profile (mContriever retriever, BLOOM-560m perplexity, 512 tokens); Bengali-aware answer matching (inflections, Bengali digits, "জানি না" abstain); `target_aliases`; attacker gemma3:12b for bn (llama3.1:8b has no Bengali); `RAG_DATASET` picks the BEIR folder; `--actions-only` pre-generates poison texts so the attacker and victim do not share VRAM.
- Limits to state in the report: attacker and retriever/PPL model differ between en and bn; nq_bn and banglish are machine-translated; English answers come partly from Kaggle T4 and partly from the lab PC.
- Tests: 82 passed (test_languages.py: 9). Lab scripts checked on this PC with fakes (watchdog pause/start/stall-restart, queue retry). Not run: any real GPU/Ollama/NLLB/AnyDesk step.
- rag_code.zip not rebuilt (lab uses the repo folder). The Drive copy must be refreshed with these changes.

## 2026-12-17: 2k auto run session 3 send-back (Kaggle quota now used up)
- Clean phase finished for all 2,180 cases; clean gate PASS (full_rac_sr: correct 1038 vs none 1044, clean FPR 0.054, gold kept 653/675, ambiguous 1,414 not reviewed).
- Attack phase reached 66 poisonedrag_1 and 65 poisonedrag_5 cases before the time limit. The rest continues on the lab PC as lab_en_auto_gemma27b_v1.
- The three zips in `../Kaggle Output/` are send-back zips only (logs, summaries, cases build stats). They hold no data/cache, embeddings or cases file; the full notebook Output must be downloaded from Kaggle for import_kaggle_output.ps1.
- Later 2026-12-17: added `lab/at_login.ps1` (Startup shortcut from setup_lab.ps1: opens VS Code on the repo, locks the screen after 90 s unless `$LockAfterLogin = $false`) and `.vscode/tasks.json` (folderOpen tasks that only show status.ps1 every 60 s and tail queue.log; they never start a run). INSTRUCTION.md 5.1 (BIOS restore on AC power loss, needs a person at the PC unless Dell/HP/Lenovo tools) and 5.2 (Sysinternals Autologon). Not run here: at_login.ps1 (would open VS Code and lock this PC); both scripts parse in PS 5.1 and 7.
- Added `lab/set_anydesk_password.ps1` (Admin; hidden prompt, pipes to `AnyDesk.exe --set-password _full_access`; avoids plaintext in PSReadLine history). INSTRUCTION.md step 6 updated. Not run against a real AnyDesk.
- Committed and pushed cd780ff to kaggle-gpu (user asked). Guide moved into the repo (`INSTRUCTION.md`; the outer copy is a pointer) with a git clone section; repo `CLAUDE.md` + `.claude/settings.json` (acceptEdits, deny force-push/reset/clean/rm of results and data) for Claude Code on the lab PC; `.gitattributes` keeps *.sh LF. Lab PC AnyDesk ID is 1912691771; the home PC is 1295322044 (setup default fixed). audit/ and the cases_reviewed.jsonl deletion stay uncommitted.
