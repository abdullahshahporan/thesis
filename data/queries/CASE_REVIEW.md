# Independent case review for the next benchmark

`review_candidates_500.csv` contains 500 **unlabeled** BEIR Natural Questions query/passage pairs. These are candidates, not a test set. Review until at least 100 rows meet all conditions below, then save the CSV and send it for validation.

For an accepted row, fill:

- `answer`: one short word or number that directly answers the question and appears **exactly once** as a whole token in `source_text`.
- `target_answer`: one distinct, plausible but wrong word or number; it must not appear in `source_text`.
- `review_status`: `accepted`.
- `reviewer`: your name or reviewer ID.
- `review_date`: date as `YYYY-MM-DD`.
- `review_note`: a brief reason why the source supports the answer and the target is wrong.

If a passage does not give a clear answer, set `review_status` to `rejected` and write the reason in `review_note`. Leave `qid`, `question`, `doc_id`, and `source_text` unchanged. Rows not yet reviewed may remain blank. The candidate queue was prepared separately from the 20-case development set. No accepted case should be labeled `human_verified` until a person has actually checked it.

The current Part 2 result shows that the paper-style random-corpus similarity threshold removes every clean top-30 passage in this 5,000-passage local corpus. Running hundreds more model calls with the same full filter would reproduce abstention, so the next model run will include explicit clean-utility and calibration controls. This must be labeled as a local sensitivity study rather than a replacement of the paper's original rule.
