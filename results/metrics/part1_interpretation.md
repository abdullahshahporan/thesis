# Part 1 smoke audit — provisional, before correction

The saved `results/raw/part1` run completed 20/20 attack records on five clean-eligible questions with seed 42, no execution errors, and an empty string-match review queue. Unit tests passed (17 at run time). The raw files and bundle are preserved.

The printed attack outcomes **cannot be interpreted as RAGuard protection**. In 4/5 clean cases and 16/20 attacked cases, the TS criterion rejected every passage among the 100 ranks scanned. The previous fallback then put unfiltered top-5 passages back into the victim context. Thus, for those cases, `full` often reproduced `none` by bypassing the detector. The reported clean FPR was 1.0; clean answer accuracy was 5/5 without defense and 4/5 with the previous fallback. The remaining clean case lost its gold evidence and the victim abstained.

The old `poison_fnr=0` refers to flags at the screening step, while `poison_survival_fraction` includes the unfiltered fallback. These measure different events. Their apparent contradiction is a sign that the fallback must be reported explicitly.

The paper specifies random-corpus percentile calibration and top-N retrieval (`k=5`, `N=15`, 1,000 sampled passages, alpha=2.5%) and says to retrieve deeper when filtering leaves an empty set. It does **not** specify returning rejected passages when the deeper set also empties. The revised code checks at most top-30 (2N) and records empty evidence and abstention if no passage survives. It also reports an explicit `without_ts` ablation and offers a separately labeled clean-top-N TS calibration control for later sensitivity analysis. These changes do not alter the preserved Part 1 records.

The revised correction run must be read as a new experiment. Part 1's 5 cases are a development smoke test, not an independent thesis result. The 30 preselected case labels still require independent human verification.
