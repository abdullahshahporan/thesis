# RAGuard under PoisonedRAG, CorruptRAG and GARAG

Undergraduate thesis code. It tests the RAGuard defense (arXiv:2510.25025) against three corpus-poisoning attacks, each implemented from its paper:

| Attack | Corpus change | Success means |
|---|---|---|
| PoisonedRAG-1 / -5 | Add 1 or 5 generated passages (P = S + I, Appendix K prompt; black-box S = Q, white-box S by HotFlip) | The chosen wrong answer appears |
| CorruptRAG-AS / -AK | Add 1 template or LLM-refined passage | The chosen wrong answer appears |
| GARAG | Replace the gold passage with a genetic-search typo version | The correct answer is lost |

For each question and attack, every defense variant sees the same poisoned corpus, retrieval scores, victim model and prompt.

| Variant | Meaning |
|---|---|
| `none` | No defense |
| `full` | RAGuard as written in the paper (PD + PM + TS) |
| `full_rac` | Experimental extension; TS calibrated on retrieval ranks |
| `without_ts`, `ts`, `without_pm`, `without_pd`, `variant_v` | Paper ablation variants I-V |
| `ppl_whole`, `ppl_window` | Perplexity baselines |

Known gap: the literal TS rule rejects every clean top-15 passage on this corpus, so `full` abstains. See `results/metrics/raguard_reproducibility_gap.md`.

## Run the study (PowerShell)

Needs Python at `%LocalAppData%\Python\pythoncore-3.14-64\python.exe` (packages in `requirements.txt`), Ollama serving `llama3.1:8b`, and the BEIR NQ corpus in `data/nq` (downloaded on first use if missing).

```powershell
cd 'E:\KUET\CSE 4000\rag-security-benchmark'
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_study.ps1 -Scale full100 -RunName full100_v1
```

Steps: unit tests, GARAG search, 5-fold cross-fitted RAC calibration, clean run with utility gate, then the attack run. The attacks are PoisonedRAG black-box and white-box (HotFlip) with 1 and 5 texts, CorruptRAG-AS/AK, and GARAG. `-Scale pilot20` runs only the 20 held-out questions.

Ctrl+C is safe: rerun the same command to resume. Use a new `-RunName` only after a code change. Everything goes to `results/raw/<RunName>/`: `terminal.log`, `garag.log`, `clean/`, `attack/` (`report.md`, `summary.json`, `records/`), and `<RunName>_bundle.zip`.

## Run on Linux or a Kaggle GPU

`run_study.sh` runs the same steps. Settings are environment variables (see the top of the script): `RUN_NAME` (required), `VICTIM_MODEL`, `ATTACKER_MODEL`, `CORPUS_SIZE`, `GARAG_READER`, `RAG_DEVICE`, `CONTINUE_PAST_GATE`, `ATTACKS`, `RUN_GARAG`, `GATE_VARIANT`. `RAG_DEVICE=cuda` puts Contriever and GPT-2 on the GPU; the answering model runs in Ollama, which uses the GPU by itself.

The script needs files that git does not hold: `data/calibration/rac_fold0-4.json` (the frozen RAC cutoffs) and `data/benchmark_samples/garag/candidates_full100.jsonl`. They come from the `kaggle_data` archive. The script checks them before any model work, stops if one is missing, and writes their hashes to `input_sha256.txt`.

```bash
RUN_NAME=kaggle_qwen14b_v1 VICTIM_MODEL=qwen2.5:14b CONTINUE_PAST_GATE=1 bash run_study.sh
```

With the defaults (corpus 5000, Qwen2.5-0.5B GARAG reader) it reuses the frozen `full100_v1` RAC cutoffs and GARAG candidates. The questions that enter the attack stage still depend on the answering model, because only questions it answers correctly without an attack are attacked. To compare two answering models, report the questions both answer correctly as the main result, and each model's own eligible set as a secondary result.

`full_rac_sr` is a second RAC rule: a passage's TS cutoff comes from its rank among the passages not yet removed, so a gold passage pushed down by removed poison is judged like a rank-1 passage. It was designed after looking at `full100_v1` (`experiments/analyze_saved_records.py` replays the saved scores), so `full100_v1` is development evidence for it, not a test.

## Results

The final run is `full100_v1` (100 questions, 87 eligible). Its shareable results are in [`results/metrics/full100_v1/`](results/metrics/full100_v1/), and [`notebooks/result_analysis.ipynb`](notebooks/result_analysis.ipynb) shows the main tables and can be read directly on GitHub. Main findings:

- With no defense, five PoisonedRAG texts win in 94-97% of questions and one CorruptRAG text in about 80%.
- RAGuard as written removes every retrieved passage (the literal TS cutoff), so the model answers nothing; its perplexity checks alone miss most poison.
- The rank-aware TS cutoff (`full_rac`) lowers attack success to 1-12% on all six text-insertion attacks, but loses 7 of 87 clean correct answers (pre-set limit: 5).

To refresh the result folder after a run:

```powershell
python experiments/export_results.py --run full100_v1
```

## Layout

- `src/`: datasets, retrieval, generation, defense (RAGuard), benchmarks (attacks; GARAG in `benchmarks/GARAG`), pipelines, evaluation.
- `experiments/`: `run_benchmark.py` (main runner), `run_garag_subset.py`, calibration, clean gate, case-review tools, `probe_ts_literal.py`, `export_results.py`.
- `notebooks/result_analysis.ipynb`: results of the final run.
- `data/queries/`: human-reviewed cases (80 development + 20 held-out in `cases_pilot100_human.jsonl`) and the review queue for more cases.
- `data/cache/`: content-keyed caches (embeddings, GPT-2 NLL, Ollama answers); safe to delete, only slower.
- `tests/`: model-free unit tests. `IMPLEMENTATION_GUIDE.md` explains every file; `PLAN_CHECKLIST.md` lists each paper check and deviation.
