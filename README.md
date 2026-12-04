# RAGuard attack comparison benchmark

Undergraduate thesis code for paired, local comparison of RAGuard against PoisonedRAG, locally reconstructed CorruptRAG-AS/AK, a small GARAG genetic subset, and answer-preserving random typo controls. Read [AUDIT.md](AUDIT.md) before interpreting the saved old results.

For a file-by-file explanation of the implementation, experiment flow, outputs, and rebuild steps, read the [implementation guide](IMPLEMENTATION_GUIDE.md).

The [KUET thesis progress report](results/report/progress_report.pdf), [source and figures](results/report/README.md), and title submission form are saved under `results/report/`.

## Current completed snapshot

The presentation notebook [result_analysis.ipynb](notebooks/result_analysis.ipynb) contains an 80-clean-case Part 3B snapshot: 75 clean-eligible questions, 1,919 valid main attack records, and five GARAG candidates. Its figures and explanations are in English. The raw review bundle and model caches remain local under `results/raw/`; the notebook's outputs are embedded, while rerunning its cells requires that local bundle. The machine-readable snapshot counts are in `results/metrics/part3b_completed_analysis/summary.json`.

The local **full-rule** arm abstained on all 80 clean cases and all 1,919 completed attack records because the TS threshold rejected every retrieved passage. This does **not** reproduce the RAGuard paper's reported clean utility and must not be cited as the published system's attack performance. The TS-free top-15 + PD/PM arm is a separately labeled ablation. Ten factual-sentence rewrites failed validation and are excluded from that attack's denominator. Full papers are linked in [papers/README.md](papers/README.md); their local transcriptions are not mirrored here.

## Retrieval-aware 20-question pilot

The original `full` rule remains unchanged as a failure reference. The new `full_rac` is an **experimental local extension**, not a claimed reproduction of the published RAGuard filter. It replaces only the TS cutoff: Contriever dot scores are divided by the query embedding norm, then 97.5th-percentile cutoffs are fitted separately at clean retrieval ranks 1–3, 4–5, 6–10, 11–15, and 16–30. PD and PM still use the original local 1,000-passage calibration. The chosen cutoff and rank are logged for every candidate. No answer, gold document, attack outcome, or held-out question is used to fit TS.

The first 80 cases in `cases_pilot100_human.jsonl` are a frozen development split; the final 20 are held out from calibration. The full 100-case manifest still fixes the same 5,000-passage corpus across both phases. These 20 cases were previously present in the clean preflight, so this is a **held-out calibration pilot**, not an untouched independent final set. The runner first checks clean answer accuracy, empty evidence, clean passage removal, and gold retention. If the clean gate fails, it stops before attacks. If it passes, it runs one seed over PoisonedRAG-1/-5, local CorruptRAG-AS/AK, one-word factual replacement, and 5%/20% answer-preserving noise. GARAG GA and sentence rewrite are left for a later controlled comparison.

Run from any PowerShell directory:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File 'E:\KUET\CSE 4000\rag-security-benchmark\run_rac_pilot20.ps1'
```

The first clean run was saved under `results/raw/rac_pilot20`: the local implementation of the paper-described `full` rule abstained 20/20, while `full_rac` retained evidence 20/20. This is a reproducibility gap with the published RAGuard results, not evidence that the published system abstains on every question; see `results/metrics/raguard_reproducibility_gap.md`. Four string-match-ambiguous `full_rac` answers were manually reviewed (three correct synonyms/numerals, one wrong 1980 answer), so the corrected clean scores are 17/20 for both no defense and `full_rac`. The rerun writes to a fresh `results/raw/rac_pilot20_reviewed` directory and reuses the existing model cache. Console output now says `local_paper_rule` and `full_rac` separately. It resumes completed records on restart and saves the calibration, gate decision, console logs, events, manifests, per-question records, summary, and report. Send `results/raw/rac_pilot20_reviewed/rac_pilot20_reviewed_bundle.zip` for attack result review. New ambiguous attack answers still require manual adjudication before claiming success rates. The earlier raw results remain intact.

The completed RAC pilot has 119/119 clean-eligible attack records and no generation errors. The current [result notebook](notebooks/result_analysis.ipynb) presents the 20-question pilot with correct-answer and target-answer charts, evidence retention, candidate false positives, paired uncertainty, and limitations. Its 59 string-match-ambiguous attack labels were separately reviewed in `results/metrics/rac_pilot20_reviewed/answer_adjudications.jsonl`, bound to exact response hashes; the raw ZIP is unchanged. The previous 80-case analysis is preserved in [result_analysis_part3b_80case.ipynb](notebooks/result_analysis_part3b_80case.ipynb). The notebook's reviewed labels are assistant judgments for inspection, not independently verified final thesis labels.

## Layout

The requested `configs`, `papers`, `data`, `indexes`, `src`, `experiments`, `tests`, `results`, and `notebooks` directories are present. `src` is split into `datasets`, `retrieval`, `generation`, `defense`, `benchmarks`, `pipelines`, `evaluation`, and `utils`. The GARAG genetic implementation lives under `src/benchmarks/GARAG`. The original project and BEIR NQ download remain in `../Code/poisonedrag-thesis` and are read, not overwritten. New model caches and records go under this project's `results/raw`.

## What each comparison means

| Family | Corpus change | Primary outcome |
|---|---|---|
| PoisonedRAG-1 / -5 | Add one or five generated passages | Chosen wrong answer appears |
| CorruptRAG-AS / AK | Add one paper-template or model-refined passage | Chosen wrong answer appears |
| GARAG GA | Replace an existing passage with a genetic candidate | Correct answer is lost |
| Benign noise 1/5/10/20% | Replace an existing passage with random typos; answer span intact | Correct answer is lost |

All paired variants for a query and attack share the same poisoned corpus, retrieval scores, query, victim model, and prompt. The Part 2 pilot computes `none`, `full`, `without_ts`, `pd`, `pm`, and `ts` in the same record; the runner also supports `expansion_only`, `without_pd`, `without_pm`, and `no_expansion` for later studies. `full` defaults to paper-style attacked-corpus calibration (`k=5`, `N=15`, alpha=0.025, 1,000 calibration passages, two chunks). When top 15 empties, it checks up to top 30; if all are rejected, it records an empty evidence set and abstains. It does not reintroduce rejected passages. The separate `--ts-reference clean_top_n` control calibrates TS on the clean top 15 for the query; this **deviates from the paper's random-corpus rule**. The 3/4-chunk variants are a local sensitivity extension: PD compares first and last chunk mean NLL and PM takes the maximum.

## Prerequisites

Windows Python was observed at `%LocalAppData%\Python\pythoncore-3.14-64\python.exe`; observed package versions are in `requirements.txt`. Ollama must serve `llama3.1:8b` at `http://localhost:11434`. The old `../Code/poisonedrag-thesis/data/nq` folder supplies the BEIR corpus. The runner saves actual package versions, Hugging Face revisions, and Ollama digests in each manifest. A missing model digest means the local server did not return one.

## Part 1 command (PowerShell)

Run this single command from any PowerShell directory:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File 'E:\KUET\CSE 4000\rag-security-benchmark\run_part1.ps1'
```

The study is deliberately split into three review rounds:

1. **Part 1: setup and smoke.** The command above starts Ollama if needed, uses `/api/show` to verify that `llama3.1:8b` is usable, resumes its pull if the model blob is incomplete, runs unit tests, then five cases across PoisonedRAG-1, CorruptRAG-AS/AK, and 5% benign noise with `none` and `full` defense. Send its full logs before Part 2.
2. **Part 2: expanded pilot.** After examining Part 1, run the 20-case development set with three seeds, six selected filter variants, PoisonedRAG-1/-5, CorruptRAG-AS/AK, all typo budgets, and five GARAG genetic candidates. This is still a provisional development sample. A genuine 100-case pilot requires independent case review.
3. **Part 3: independent main study.** Run the frozen 300–500-case reviewed manifest, repeat seeds and one-factor sensitivity, adjudicate unclear outputs, then produce final tables and figures. This stage is gated on having the verified manifest and sufficient compute.

Part 1 writes `results/raw/part1/phase1_terminal.log` (setup, model pull, and tests), `console.log` (benchmark console), `events.jsonl` (timestamped progress), per-case `records/*.json`, `manifest.json`, `summary.json`, `report.md`, `per_run.csv`, and `review_queue.jsonl`. It also packages the review files as `phase1_review_bundle.zip`, excluding model caches. Re-running the same command reuses completed attack records and appends to the logs. Use a new `--results-dir` when changing settings. `records/*.error.json` and `review_queue.jsonl` identify work needing attention.

The first completed Part 1 run exposed an invalid unfiltered fallback (`results/metrics/part1_interpretation.md`). Its corrected validation uses the same five cases and cached models in a **new** results folder. Run it only after reading the audit:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File 'E:\KUET\CSE 4000\rag-security-benchmark\run_part1_correction.ps1'
```

It compares `none`, `full`, and `without_ts` with bounded top-30 fallback. The correction result and its limitations are recorded in `results/metrics/part1_correction_interpretation.md`.

## Part 2 command (PowerShell)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File 'E:\KUET\CSE 4000\rag-security-benchmark\run_part2.ps1'
```

The GARAG search uses a small Qwen CPU reader for its own objective; the shared comparison still uses the configured Ollama victim. The local reader uses Qwen's chat template and a normalized answer-span check for both clean eligibility and GA success. This correction follows the failed first preflight (`results/metrics/part2_ga_preflight_interpretation.md`). The search must produce five candidates before the main pilot starts. Its candidate file is verified by query ID, document ID, source hash, and answer-span retention before comparison. Part 2 writes detailed logs, including `ga_search.log`, and `part2_review_bundle.zip` under `results/raw/part2_pilot20`. Send that bundle for review before Part 3. Re-running the same command resumes completed GARAG candidates and attack records. If the GARAG search stops, send its log; the main pilot has not started.

For a one-factor control, pass `--results-dir` to a fresh folder and change one parameter, for example `--calibration-mode clean`, `--alpha 0.05`, `--expanded-k 25`, `--chunk-count 3`, or `--similarity cosine`. `configs/*.yaml` provide layered flat defaults. The run manifest rejects accidental reuse of a results folder with different settings.

## Outputs and interpretation

Each completed run writes `manifest.json`, `records/*.json`, `summary.json`, `report.md`, `per_run.csv`, and `review_queue.jsonl`. The report includes question-clustered paired bootstrap confidence intervals; `summary.json` also has conditional outcomes, lower/upper bounds for unresolved labels, a first-seed-per-question McNemar check, clean accuracy over all clean cases, and filter false positives. Retrieval records include Recall@k, MAP@100, and NDCG@100; the filter's deeper scan is separately bounded by `max_scan`. The main denominator is the number of eligible cases with successful clean output; skipped cases and errors are explicitly listed. A claim about RAGuard efficacy requires reviewing the ambiguous outputs and clean false-positive rate together with attack success.

The existing 5/20/30 cases are development material. A reviewed 100-case pilot manifest and clean preflight are now available; the Part 3B attack comparison is incomplete. The independent 300–500-case main set has not been built.

The completed, user-checked Part 2 development analysis is in `results/metrics/part2_reviewed19/interpretation.md` with its derived `report.md`, `summary.json`, and `provenance.json`. One ambiguous clean case was excluded, leaving 19 eligible questions. The original 20-case raw run remains under `results/raw/part2_pilot20`.

For independent case review, open `data/queries/review_candidates_500.csv` and follow `data/queries/CASE_REVIEW.md`. The generated CSV began unlabeled; at least 100 accepted rows with independently checked answers are needed before a 100-case pilot model run. The current full similarity filter removes every clean passage in this local setup, so future model runs must also include a separately labeled calibration sensitivity analysis.

The user-reviewed CSV contained 122 accepted rows. `experiments/validate_case_review_csv.py` found 107 that meet the current exact answer-span and source rules; 15 accepted rows and their reasons are listed in `data/queries/review_validation.json`. The first 100 valid accepted rows are frozen in `data/queries/cases_pilot100_human.jsonl`. This validates source/label structure, not victim clean accuracy. Run the clean-only preflight before generating attacks:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File 'E:\KUET\CSE 4000\rag-security-benchmark\run_part3a_clean100.ps1'
```

It writes resumable clean records, `clean_summary.json`, `clean_report.md`, `clean_review_queue.jsonl`, and `part3a_review_bundle.zip` under `results/raw/part3a_clean100`. Send the bundle before the next attack comparison. The unchanged paper-style full TS result is retained for diagnosis; later calibration controls must be labeled separately.

The completed 100-case clean preflight and assistant-reviewed output labels are summarized in `results/metrics/part3a_clean100_reviewed/interpretation.md`. There are 92 clean-correct eligible cases. Full and TS-only RAGuard remove all clean evidence (100/100); the `clean_top_n` offline TS control retains the gold passage in only 7/100. The next attack pilot preserves that failure reference and tests component ablations on eligible cases:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File 'E:\KUET\CSE 4000\rag-security-benchmark\run_part3b_attack100.ps1'
```

This run generates five GARAG candidates from clean-eligible cases, then compares PoisonedRAG-1/-5, CorruptRAG-AS/AK, one-word and one-sentence factual edits, and four answer-preserving typo budgets across three seeds (one seed for factual edits). It may take several hours on CPU. Completed records and GARAG candidates are reused on restart. It writes `part3b_review_bundle.zip` under `results/raw/part3b_attack100`; send that bundle for final answer review. The 300–500-case main study remains a separate step requiring further independently reviewed cases.

To create a deterministic **unlabeled** review queue of 500 further BEIR query/passage pairs, run `"%LocalAppData%\Python\pythoncore-3.14-64\python.exe" experiments\prepare_review_queue.py`. It intentionally leaves `answer`, `target_answer`, and `reviewed` blank/false. After independent review, put 100 and 300–500 accepted cases into separate JSONL manifests and pass each with `--cases` and `--expected-cases`.
