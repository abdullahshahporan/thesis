# Thesis progress report

Historical: this is the earlier progress report built from the 20-case pilot run, before `full100_v1`. Its numbers are not the `full100_v1` results; those are in [`../metrics/full100_v1/`](../metrics/full100_v1/).

- [Final 24-page report](progress_report.pdf)
- [LaTeX source](progress_report.tex)
- [Title submission form](title_submission_filled.docx) and [PDF](title_submission.pdf)

The report compares the calibrated local RAGuard implementation with no defense and a PD/PM-only ablation on 20 clean questions and 119 attack records from 17 attack-eligible questions. It distinguishes this local calibration from the published RAGuard method and does not claim the source paper's performance.

`analysis_data.tex` contains frozen counts. `analysis_provenance.json` records hashes of the locally retained run bundle and reviewed answer labels. The chart PDFs and KUET logo needed to compile the report are included here. To rebuild the numeric macros and attack charts from raw records, restore `results/raw/rac_pilot20_reviewed/rac_pilot20_reviewed_bundle.zip` locally; raw logs and model caches are excluded from Git. Then run `build_report_data.py`, `make_clean_figure.py`, and `make_result_figures.py` from this directory. Compile `progress_report.tex` with XeLaTeX until references settle.
