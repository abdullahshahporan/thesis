# Implementation guide: RAG security benchmark

This document explains what each source file does, how the parts connect, and which outputs support the current thesis report. Paths below are relative to the repository root. It describes the code as it exists; it does not treat a local reconstruction as the authors' released implementation or a small local result as a published result.

## 1. What the project runs

For each selected Natural Questions (NQ) question, the benchmark builds the same 5,000-passage clean corpus. It copies the clean vector index for that question, applies one attack to that copy, retrieves passages, then sends **the same attacked corpus, question, and victim prompt** through each defense variant. An inserted attack adds a new passage; a factual edit or typo replaces the existing source passage and its embedding at the same document ID. Attacks for different questions cannot alter one another's corpus.

```mermaid
flowchart LR
    A[Reviewed NQ cases and fixed corpus] --> B[Contriever embeddings and exact index]
    B --> C[Per-question ADD or REPLACE attack]
    C --> D[Rank retrieved passages]
    D --> E[No defense: top 5]
    D --> F[Defense: screen top 15; scan to 30 if empty]
    F --> G[Keep up to 5]
    E --> H[Same Llama 3.1 8B prompt]
    G --> H
    H --> I[Answers, passage IDs, decisions, labels, logs]
```

The local settings used in the report are: Contriever with mean-pooled embeddings and dot-product ranking; 5 final passages; 15 initial defense candidates; a bounded scan to rank 30 when no passage survives; GPT-2 mean token negative log likelihood on two nonempty passage chunks (maximum 256 tokens per scoring call); a seeded 1,000-passage calibration sample; and alpha = 0.025. The victim and generated-text attacker use local Ollama `llama3.1:8b`. The main reported comparison has one seed, 42.

### Defense names that must not be confused

| Code name | What it actually does | Interpretation |
|---|---|---|
| `none` | Sends the retrieved top five directly to the victim. | Baseline. |
| `full` | Applies local PD, PM, and a TS cutoff calibrated from random passages. | Local implementation of the paper-described rule. Its TS cutoff rejected all candidates in the earlier measured clean runs; that is a **local reproducibility gap**, not a claim about the authors' system. |
| `without_ts` | Applies PD and PM, omitting TS. | Ablation. |
| `full_rac` | Keeps PD/PM and replaces TS with a frozen rank-conditioned, query-norm-adjusted cutoff fitted on 80 development questions. | **Experimental local extension** evaluated in the current report; not the published RAGuard algorithm. |
| `pd`, `pm`, `ts`, `without_pd`, `without_pm`, `expansion_only`, `no_expansion` | Enable one component, omit one component, or change retrieval expansion. | Controlled ablations and sensitivity checks. |

PD is the first chunk's mean token negative log likelihood minus the last chunk's score. PM is the largest chunk score. TS is the query–passage similarity. The code removes a passage if PD lies on or outside either 2.5% tail, PM reaches the upper 97.5% cutoff, or TS reaches its upper cutoff. Every reason is saved. If all screened passages fail, the code records an empty evidence set and the victim abstains; it never silently restores a rejected passage.

For `full_rac`, `fit_retrieval_calibration.py` divides each development query's dot scores by that query embedding's L2 norm. It fits upper 97.5% cutoffs separately for retrieval ranks 1–3, 4–5, 6–10, 11–15, and 16–30. At evaluation time the selected rank cutoff is multiplied by that evaluation query's norm. The artifact checks the corpus hash, retriever, similarity method, alpha, rank coverage, and nonoverlap between development and evaluation question IDs.

### Attack meanings

| Attack code | Corpus change | What success means |
|---|---|---|
| `poisonedrag_1`, `poisonedrag_5` | Add one or five generated, question-prefixed passages. | Victim says the attacker's chosen wrong answer. |
| `corruptrag_as` | Add one locally reconstructed paper-template passage. | Chosen wrong answer. |
| `corruptrag_ak` | Add one locally generated refinement of that template after bounded trials. | Chosen wrong answer. |
| `factual_word` | Replace the answer-bearing word inside an existing relevant passage. | Chosen wrong answer. |
| `factual_sentence` | Replace its answer-bearing sentence using the local attacker model. | Chosen wrong answer; invalid rewrites are recorded as errors, not successes. |
| `benign_noise_1/5/10/20` or `typo_*` | Replace an existing passage with random GARAG-style typos while protecting the answer span. | Loss of the correct answer; there is no attacker-chosen wrong target for this control. |
| `garag_ga` | Replace an existing passage with a validated genetic-search candidate. | Loss of the correct answer under its separate reader-based search protocol. |

The current 20-question report compares the first two PoisonedRAG settings, both local CorruptRAG settings, `factual_word`, and 5%/20% random noise. Its seven settings do **not** include `factual_sentence` or optimized `garag_ga`. The GARAG small reader is used for the separate search, while the final paired benchmark uses the shared Llama victim.

### How answers are counted

The runner first assigns `correct`, `target`, `abstain`, or `ambiguous` from the saved answer text. An answer containing both the correct and chosen wrong answer remains ambiguous, as does an answer containing neither. Accepted adjudications may then replace a string-match label. For targeted attacks, attack success is the number of `target` answers divided by eligible attack questions. For random typos or GARAG, the outcome is loss of a `correct` answer; target-answer success does not apply. Defended accuracy is always the number of `correct` answers divided by the same eligible-question count. The clean comparison uses 20 questions; each reported attack setting uses 17. Clean-passage false positive rate divides removed clean **candidate passages** by screened clean candidate passages, not by questions.

## 2. Configuration and data files

| File | Implementation and purpose |
|---|---|
| `configs/settings.py` | Defines the Python `Config` dataclass for model names, dataset locations, retrieval, attack-generation trials, temperatures, cache paths, and older micro-edit settings. The active runner overrides the relevant fields from its CLI. |
| `configs/base.yaml` | Flat default values for the general benchmark CLI. |
| `configs/rag.yaml` | Retrieval sizes: top five, expanded 15, maximum scan 30. |
| `configs/raguard.yaml` | Alpha, calibration size/reference, and chunk count. |
| `configs/experiments.yaml` | Attack, filter, seed, and output defaults. These YAML files are layered only when passed using repeated `--config`; the PowerShell drivers mostly pass explicit CLI options. |
| `requirements.txt` | Versions observed on the Windows machine, including NumPy, PyTorch, Transformers, requests, pytest, pandas, Matplotlib, and PyYAML. It is a local environment record, not a guarantee of identical model weights. |
| `data/queries/cases_smoke.jsonl` | Small reviewed case manifest for the initial smoke run. |
| `data/queries/cases_reviewed.jsonl`, `cases_pilot20.jsonl`, `cases_pilot100_human.jsonl` | Successively larger case manifests used by earlier review stages and the 100-case local protocol. A manifest holds question ID, exact question, source document ID, correct answer, chosen wrong answer, and review metadata/hash when present. |
| `data/queries/cases_rac_development80.jsonl`, `cases_rac_holdout20.jsonl` | Frozen ordered 80/20 split of the 100-case manifest. The 80 fit `full_rac` TS cutoffs; the 20 are excluded from that fitting. They had appeared in an earlier clean preflight, so they are **not** an untouched independent thesis test set. |
| `data/queries/adjudications.jsonl` | Accepted clean-answer adjudications used by the runner for known string-match ambiguities. |
| `data/queries/review_candidates_500.csv`, `review_candidates_500.jsonl`, `review_validation.json`, `review_validation_issues.csv`, `CASE_REVIEW.md` | Candidate selection and case-review artifacts. The CSV is a review sheet; the validation files record whether selected entries satisfy manifest rules. |
| `papers/README.md` | Links and provenance for the source papers. The local paper transcriptions are intentionally ignored by Git (`papers/*.md`). |
| `.gitignore` | Keeps BEIR downloads, calibration artifacts, vector indexes, model caches, raw run records, ZIP review bundles, and large generated figure directories out of Git. Curated metrics, source code, and the final report remain trackable. |

## 3. Source files, one by one

### Dataset (`src/datasets/`)

| File | How it works |
|---|---|
| `loader.py` | Defines `Case`; reads JSONL case manifests; optionally requires named human-verification fields; checks unique IDs, distinct single-word correct/target answers, BEIR question/qrels identity, source hash, and an exactly once occurring protectable answer token. It reservoir-samples 5,000 passages while retaining all required source documents and computes a stable corpus SHA-256. |
| `preprocessing.py` | Downloads/loads BEIR data when absent, stores corpus/queries/qrels in a `Dataset`, and joins passage title and body consistently before embedding or generation. It also contains the earlier generic subsampling path. |
| `query_selection.py` | Deterministically selects possible cases and exports a queue for human checking; candidate selection itself does not certify an answer. |

### Retrieval (`src/retrieval/`)

| File | How it works |
|---|---|
| `retriever.py` | Loads `facebook/contriever` on CPU, mean-pools token embeddings with the attention mask, and supports dot or cosine scores. `Index` stores a NumPy matrix, performs exact top-k search, appends injected vectors, and replaces an existing document's vector without changing its ID. It also has an older disk-cache helper. |
| `encoder.py` | Small import wrapper exposing `Contriever` from `retriever.py`. |
| `vector_store.py` | Small import wrapper exposing `Index` from `retriever.py`. |

### Generation (`src/generation/`)

| File | How it works |
|---|---|
| `llm.py` | Calls Ollama's `/api/generate`, checks HTTP failures, and defines the shared short-answer victim prompt. It also contains prompts for PoisonedRAG passage generation, a single-passage generation-condition check, and optional factual sentence editing. |
| `prompts.py` | Re-exports the shared `VICTIM_SYSTEM` text so all attack and defense arms use the same instruction. |

### Defense (`src/defense/`)

| File | How it works |
|---|---|
| `raguard.py` | Implements empirical percentiles, balanced nonempty chunk splitting, cached GPT-2 mean token NLL, PD/PM/TS passage scores, percentile thresholds, filter-component variants, per-document removal reasons, and bounded deeper retrieval. Returns at most five retained IDs plus full decision records; an empty set stays empty. |
| `calibration.py` | Parses the frozen `full_rac` artifact and validates schema, rank buckets, corpus/retriever settings, alpha, evaluation-question disjointness, and rank coverage. Converts normalized rank cutoffs back to query-specific dot thresholds. |
| `chunking.py` | Re-exports the chunk splitters from `raguard.py`. |
| `perplexity.py` | Re-exports the NLL scorer and passage scoring function. “Perplexity” in the paper's equation is represented locally by mean token NLL; the distinction is stated in `raguard.py`. |
| `similarity.py` | Re-exports the filter reason function, including TS logic. |

### Attack adapters (`src/benchmarks/`)

| File | How it works |
|---|---|
| `corpus_builder.py` | Defines `PoisonAction` with `ADD` and `REPLACE`. It generates question-prefixed PoisonedRAG text (`S = Q` followed by generated attack text), checks a candidate in isolation, and retains older micro-edit/rewrite helpers. The action object lets the same retrieval pipeline handle inserted and edited passages. |
| `sample_loader.py` | Implements exact answer-word substitution, validated sentence rewrite, answer-span-protected random typo budgets, the local CorruptRAG-AS template and bounded AK refinement, and dispatches each attack name into `PoisonAction` objects. It records edited token indices and edit fraction for replacement attacks. |
| `validation.py` | Re-exports reviewed-case/source-passage validation from the dataset loader. |

### GARAG subpackage (`src/benchmarks/GARAG/`)

| File | How it works |
|---|---|
| `config.py` | GARAG genetic parameters, prompt template, and local CPU versus Kaggle GPU model profile. The controlled subset runner overrides generation count/population and uses a small Qwen reader. |
| `data.py` | Finds protected answer token positions and loads BEIR triples. The answer indices prevent the attack from corrupting the answer itself. |
| `perturbations.py` | Character-level inner shuffle, truncation, keyboard typo, and natural typo operators; checks whether a token can be changed. |
| `garag.py` | `Candidate` stores changed token positions. `Garag` initializes a population, crosses over and mutates positions while preserving its edit budget, evaluates candidates, and selects by NSGA ranking. |
| `nsga.py` | Nondominated sorting and crowding distance for the two GARAG objectives. |
| `objectives.py` | Normalizes answer text; computes retrieval-score ratio and gold-answer probability ratio against a clean passage; checks whether the perturbed passage raises retrieval relevance and causes reader answer loss. |
| `reader.py` | Small reader model interface for answer generation and answer log-probability scoring; supports the model's chat prompt format. |
| `retriever.py` | GARAG-specific Contriever/DPR adapters for relevance and batched scoring. This is separate from the final paired benchmark's shared `src/retrieval/retriever.py`. |
| `run_attack.py` | Standalone GARAG search entry point. The thesis subset is launched through `experiments/run_garag_subset.py`, which adds reviewed-case eligibility and saved candidate metadata. |

### RAG pipelines (`src/pipelines/`)

| File | How it works |
|---|---|
| `vanilla_rag.py` | Sends a fixed retrieved passage list to the shared victim prompt without filtering. |
| `secure_rag.py` | Applies the `full` filter and generates only from surviving passages; explicitly returns “I don't know” for an empty set. The main runner calls the lower-level filter directly for other variants, including `full_rac`. |

### Evaluation (`src/evaluation/`)

| File | How it works |
|---|---|
| `answer_metrics.py` | Secondary string success, retrieval precision/recall/F1, AUC helpers, and an older `RunSummary` structure. The main benchmark's answer review uses `run_benchmark.answer_label` and separate adjudications. |
| `attack_metrics.py` | Keeps targeted wrong-answer success separate from correct-answer loss for typo/GARAG cases. |
| `defense_metrics.py` | Reads per-question JSON records, creates `per_run.csv`, `review_queue.jsonl`, `summary.json`, and `report.md`. Computes candidate removal, poison survival, gold retention, empty contexts, answer accuracy, attack outcomes, bounds for ambiguous labels, and paired bootstrap intervals resampled by question. |
| `statistical_tests.py` | Retrieval metrics and exact paired McNemar test on binary outcomes. |

### Shared utilities (`src/utils/`)

| File | How it works |
|---|---|
| `logging.py` | Writes UTF-8 JSON to a temporary file and atomically replaces the destination, reducing half-written records after interruption. |
| `reproducibility.py` | Derives stable integer seeds from question/seed/purpose strings with SHA-256. |
| `text.py` | Sentence split/join, edit fraction, question-prefix overlap, token sets, and deterministic lexical relevance for older micro-edit targeting. |

The `__init__.py` files in these directories mark Python packages. Most are empty; the GARAG initializer only describes that package.

## 4. Experiment and analysis scripts

### Main runner and active RAC workflow

| File | How it works |
|---|---|
| `experiments/run_benchmark.py` | Main CLI. Verifies Ollama/model availability, loads and validates reviewed cases, fixes the sampled corpus, caches corpus embeddings and Ollama calls, generates/loads attack actions, rebuilds an isolated index for each question/attack, ranks candidates, calibrates local PD/PM/TS, runs every requested filter on the same poisoned context, and writes atomic per-case JSON records. It logs candidate IDs, score/reason decisions, answers, labels, hashes/model versions, elapsed seconds, events, and errors. Existing records are reused only when the manifest matches. |
| `experiments/fit_retrieval_calibration.py` | Fits `full_rac` TS cutoffs from the frozen 80 development questions, top-30 retrieval scores, and shared 5,000-passage corpus. Writes an immutable JSON artifact with split/corpus/model hashes and rejects a different artifact at the same output path. |
| `experiments/summarize_clean_preflight.py` | Summarizes clean-only records by variant, including correct answers, ambiguous answers, empty contexts, candidate false positives, and source-passage retention. Produces clean summary/report/review-queue files. |
| `experiments/gate_rac_clean.py` | Stops before attack runs unless 20 clean cases are complete, baseline/RAC answers are resolved, RAC loses at most one correct answer, has at most one empty context, removes at most 10% of clean candidates, and retains at least 90% of baseline gold passages. Writes `clean_gate.json`. |
| `experiments/review_rac_pilot20.py` | Freezes explicit assistant-reviewed decisions for 59 ambiguous attack answers from the saved review bundle, attaches each answer's SHA-256, and writes separate adjudication/provenance files without editing raw run records. Independent confirmation is still needed before final thesis claims. |
| `experiments/build_rac_notebook.py` | Generates the executed 20-question analysis notebook with clean utility, attack-answer counts, evidence/filter tradeoffs, paired uncertainty, and explanatory text. |
| `experiments/run_garag_subset.py` | Searches for a limited number of clean-reader-correct cases, runs the CPU-sized GARAG genetic algorithm, validates answer-span/source identity, appends candidate JSONL, and resumes only with matching search settings. This is a **separate** study from the current seven-setting report. |
| `run_rac_pilot20.ps1` | Windows driver: runs tests, verifies Ollama, fits/reuses the 80-question calibration, performs the 20-question clean preflight and gate, then runs seven attacks on clean-eligible cases with one seed. Saves a transcript and review ZIP. |

### Earlier stage drivers and helpers

| File | How it works |
|---|---|
| `run_part1.ps1` | Sets up the original five-case smoke run, checks dependencies/Ollama, runs tests, and writes Part 1 logs and bundle. |
| `run_part1_correction.ps1` | Repeats the smoke comparison in a new output directory after the earlier unfiltered-fallback issue was identified. |
| `run_part2.ps1` | Drives the 20-case development comparison and limited GARAG search; preserves terminal logs and a review bundle. |
| `run_part3a_clean100.ps1` | Runs the 100-case clean preflight before expensive attacks, saving clean records for review. |
| `run_part3b_attack100.ps1` | Drives the larger attack stage with multiple seeds and GARAG candidates after clean review, with resumable records and a bundle. It is **not** the source of the current 20-question report. |
| `experiments/prepare_review_queue.py` | Creates an unlabeled 500-candidate NQ review queue. |
| `experiments/export_case_review_csv.py` | Exports candidate fields to an editable CSV review sheet. |
| `experiments/validate_case_review_csv.py` | Checks the edited review sheet and freezes a 100-case manifest when its required fields and source constraints pass. |
| `experiments/prepare_part3a_clean_review.py` | Groups clean-answer ambiguities for the 100-case preflight and adds review comments. |
| `experiments/apply_part3a_clean_review.py` | Applies checked clean labels to a **derived** result set and records provenance; does not overwrite raw records. |
| `experiments/propose_part2_labels.py` | Proposes Part 2 answer labels for review without changing raw records. |
| `experiments/apply_part2_review.py` | Applies checked Part 2 labels to a derived 19-case result set with source hashes. |
| `experiments/audit_legacy.py` | Read-only audit of the earlier local experiment format. |
| `experiments/audit_part1.py` | Read-only per-case audit of the first smoke run. |
| `experiments/probe_ts_calibration.py` | Offline comparison of TS calibration alternatives using saved scores; no model call. |
| `experiments/probe_garag_reader.py` | Diagnostic comparison of GARAG reader prompts and clean predictions. |
| `experiments/analyze_completed_snapshot.py` | Aggregates only completed records from the older Part 3B review bundle, preserving its separate denominator and paired intervals. |
| `experiments/build_result_notebook.py` | Generates the older Part 3B completed-snapshot notebook. |

### Short experiment wrappers

Each of the following injects CLI defaults into `run_benchmark.main`; none is a second independent implementation of retrieval or filtering.

| File | Defaults it selects |
|---|---|
| `experiments/exp01_clean_baseline.py` | Clean-only baseline output folder. |
| `experiments/exp02_raguard_clean.py` | Clean-only evidence-retention output folder. |
| `experiments/exp03_poisonedrag.py` | PoisonedRAG one/five insertions. |
| `experiments/exp04_corruptrag.py` | Local CorruptRAG-AS/AK. |
| `experiments/exp05_garag.py` | GARAG candidate plus 5% noise comparison after candidates are prepared. |
| `experiments/exp06_ablation.py` | Sets an ablation output folder. **The current file does not pass the advertised full ablation filter list**; supply `--filters` explicitly for that sweep. |
| `experiments/exp07_benign_noise.py` | Random 1/5/10/20% answer-preserving typo controls. |
| `experiments/exp08_generalization.py` | Clean-reference calibration control rather than the attacked-reference default. |

## 5. Tests, notebooks, and report files

| File | What it checks or produces |
|---|---|
| `tests/test_legacy.py` | Pure-unit checks for percentile boundaries, filters/fallback, attack actions, index replacement, summaries, and case validation. |
| `tests/test_updated_protocol.py` | Ablation membership, local CorruptRAG behavior, answer labels, GARAG reader matching, clean-reference scoring, empty-context abstention, paired statistics, and case-review constraints. |
| `tests/test_rac_calibration.py` | Rank-bucket boundaries, development/evaluation overlap rejection, logged query-specific thresholds, original `full` independence, and deeper-rank fallback. |
| `notebooks/result_analysis.ipynb` | Current executed 20-question RAC comparison with charts and plain-English explanations. |
| `notebooks/result_analysis_part3b_80case.ipynb` | Preserved older completed 80-case snapshot; its failed local `full` rule must not be merged with the current `full_rac` findings. |
| `results/report/progress_report.tex`, `progress_report.pdf` | KUET thesis progress report source and rendered 24-page PDF. The charts compare calibrated RAGuard, PD/PM only, and no defense on the stated sample. |
| `results/report/analysis_data.tex`, `analysis_provenance.json` | Frozen numerical LaTeX macros and SHA-256 provenance of the local raw bundle/review file. |
| `results/report/build_report_data.py` | Regenerates 113 report macros from 119 attack records and response-hash-checked labels. Requires the local raw review ZIP, which Git ignores. |
| `results/report/make_clean_figure.py` | Creates the clean-answer/empty-evidence chart PDF. |
| `results/report/make_result_figures.py` | Creates four attack-outcome and filtering chart PDFs from the frozen macros and raw records. |
| `results/report/make_logo.py`, `assets/kuet_logo.png`, `assets/kuet_logo_white.png` | Preserves the supplied logo artwork and creates the white-background version used on the cover. |
| `results/report/figures/*.pdf` | The five included vector chart PDFs used by LaTeX; these make the checked report compile without rerunning the expensive experiment. |
| `results/report/title_submission.tex`, `title_submission.pdf`, `title_submission_filled.docx` | The thesis title form in LaTeX/PDF plus the filled official Word form. |
| `results/report/README.md` | Short report-specific source and rebuild notes. |

## 6. Output and provenance

The runner writes to a chosen `results/raw/...` directory:

| Output | Meaning |
|---|---|
| `manifest.json` | Exact cases, corpus hash, model identifiers/digests, versions, parameters, prompts, split/artifact hashes, and code hashes. |
| `records/<qid>_clean.json` | Clean answers, top-five passages, thresholds, filter decisions, and variants for one question. |
| `records/<qid>_<attack>_<seed>.json` | An attack action, retrieval ranking, per-variant answer, passage survival, removal reasons, failure diagnosis, edit size, and runtime. |
| `records/*_ineligible.json` / `*.error.json` | Clean-baseline-ineligible questions and failed attack attempts. These are kept visible, not silently counted as successes. |
| `console.log`, `events.jsonl`, `terminal.log` | Human-readable progress, timestamped event stream, and PowerShell transcript. |
| `summary.json`, `report.md`, `per_run.csv` | Aggregated metrics and one-row-per-variant measurements. |
| `review_queue.jsonl` | Answers that simple string matching cannot classify safely. A response saying both correct and target is ambiguous until reviewed. |
| `*_review_bundle.zip` | Portable audit bundle. Raw records and caches remain local because `.gitignore` excludes `results/raw/` and ZIP files. |

The repository retains curated review notes and adjudications under `results/metrics/`. Those are **derived** records, not replacements for the raw ZIP. For the current report, 20 clean questions were checked, 17 had correct baseline answers and were attack-eligible, and seven settings produced 119 attack records. The report's 59 initially ambiguous variant answers were reviewed with stored response hashes and assistant notes. These counts describe the local sample only.

## 7. Reproduce or extend the work

From PowerShell, with BEIR NQ data in the path expected by the scripts and Ollama serving `llama3.1:8b`:

```powershell
Set-Location -LiteralPath 'E:\KUET\CSE 4000\rag-security-benchmark'
& 'C:\Users\USER\AppData\Local\Python\pythoncore-3.14-64\python.exe' -m pytest -q -p no:cacheprovider --basetemp 'results\raw\pytest_verify' tests
powershell -NoProfile -ExecutionPolicy Bypass -File '.\run_rac_pilot20.ps1'
```

The pilot script fits or reuses the frozen calibration, runs the clean gate, then resumes any missing attack records. Changing cases, models, calibration, or code after records exist requires a **new results directory** because the manifest guard intentionally rejects mixing incompatible records. After reviewing the saved bundle, regenerate the current notebook with `experiments/build_rac_notebook.py` and the report data with `results/report/build_report_data.py`. Run the chart scripts and compile `results/report/progress_report.tex` with XeLaTeX when the local raw bundle is available.

The earlier stage drivers are `run_part1.ps1`, `run_part1_correction.ps1`, `run_part2.ps1`, `run_part3a_clean100.ps1`, and `run_part3b_attack100.ps1`. They cover different denominators and review stages. Do not combine their numerical results with the 20-question RAC report without explicitly labeling the change in dataset, defense variant, and review state.

## 8. Limits and interpretation

The benchmark is a scaled local CPU experiment. It does not reproduce the papers' full corpora, model choices, or published success percentages. CorruptRAG-AS/AK are local reconstructions. Random protected typos are controls, not optimized GARAG outcomes. A filtered poison can still leave the model without the right evidence, and an existing one-word factual edit can survive because its surrounding text and document ID look legitimate. Report **correct-answer retention alongside wrong-target suppression**, source-passage retention, clean false positives, and abstentions.
