# Mathematical and statistical revision, 6 December 2026

## Scope and exposure

This is a writing, CPU-recomputation and PDF-layout revision of an exploratory technical report. All retained experiment outcomes were already available before revision. No protocol, model weight, runtime engine, input source, calibration decision, raw timing or existing result figure was changed. No GPU/model experiment was run and no new holdout was created. This revision does not retroactively turn the pilot into a preregistered confirmatory study.

The previous Markdown, manually laid out TeX, nine-page PDF, Chinese report, evidence map, blueprint, QA JSON, manifest and verifier are retained under `docs/history/paper-pre-math-20261206/`. Stable delivery paths point to the revised files.

## What changed and why

| Location | Change | Evidence and limitation |
|---|---|---|
| English 2.2 / Chinese knowledge section | Random-sampling mass identity, greedy prefix/correction mechanism, expected accepted length, approximate cost condition | Original papers [1]-[2]; no acceptance-rate fit or observed draft/verify cost decomposition |
| English 3.2 / Chinese calibration | Explicit seconds/token rule and repeat/pool checks | Frozen selector implementation and raw calibration; 0.95 is an engineering rule, not a statistical guarantee |
| English 4.3-4.4 / Chinese metrics | Total tokens/total time; source medians; two distinct estimands and exact weights; repeat ranges and paired signs | Rebuilt from all 80 observation rows; no CI, test or population inference |
| English 5.3 / Chinese numerical diagnosis | Sufficient margin condition, local ULP derivation and round-to-nearest qualification | FP32 margin is 67 local spacings; no complete-network perturbation bound; diagnostic paths do not identify a unique faulty kernel |
| English 6.2 | Explicit within-FP32 reference | FP32 AR token 12 is 7016, old FP16 AR is 1469; passing exact-ID is not cross-precision equality |
| English 6.3 / Chinese figures | Traceable latency, throughput, degradation, weights and observed-repeat calculations | Both aggregation directions can differ without noise; repeated measurements separately document timing variation |
| English 6.5 / Chinese payback | Cost boundary, net-saving equation, integer break-even, conditional inverse interval | Acquisition outer time differs from sum of generation timers; 17,916 is only a point division, not reliable payback |
| Discussion and authorship | Explicit distinction between no established stable benefit and proving no benefit; personal mastery remains unassessed | AI assistance and exposed data remain disclosed |

## Independent verification

- Raw arithmetic: `scripts/recompute_paper_math_20261206.py` and `results/paper-math-20261206/`; independently rebuilt all original method summaries, paired comparisons and payback fields, with 25 input hashes. Standard library CPU only; no torch/transformers import.
- Citations and mathematics: `docs/reviews/acceptance/math-citation-review-20261206.md`. Initial conditional review required round-to-nearest, bounded FP16 explanation and removal of pure-noise attribution. Author corrections are recorded in that report's follow-up review; only the reviewer sets its conclusion.
- PDF: `scripts/build_math_revision_pdf.py` preserves three manual tables, compiles twice; `scripts/inspect_full_paper_pdf.py` renders every page. Final visual status and PDF SHA-256 are in `evidence/verification/full-paper-pdf-qa/qa.json`.
- Delivery verification: `scripts/verify_full_paper.py` checks raw evidence hashes, formula numbering, reference count, retained data/figure identities, review hashes, PDF/QA identity and artifact existence. The resulting manifest binds final outputs.

## Reproduction commands

Run from `D:\AI-Projects\SpecDecode-Lab` with the existing project environment:

```powershell
.\.venv\Scripts\python.exe -I scripts\recompute_paper_math_20261206.py
.\.venv\Scripts\python.exe -I scripts\build_math_revision_pdf.py
.\.venv\Scripts\python.exe -I scripts\inspect_full_paper_pdf.py
# Inspect the newly rendered pages; a rebuild resets visual approval.
# Re-review changed manuscript hashes before final verification.
.\.venv\Scripts\python.exe -I scripts\verify_full_paper.py
```

Unexecuted work remains explicit: new GPU/model runs, fresh input acquisition, independent holdout testing, best-fixed-k development selection, inferential statistics and user learning exercises. The Chinese report is a draft for the consultant and has not been sent.

## Final observed checks

On 6 December 2026, the existing-log recomputation passed all assertions; independent final checks bound both manuscript hashes. XeLaTeX produced 12 pages with no Overfull boxes, missing characters or fatal errors. All 12 final rendered pages were visually inspected, including equations (1)-(12), four figures, three tables and 15 references. Two nonfatal Underfull table-cell spacing warnings were checked visually. `verify_full_paper.py` returned `status: passed` for 26 artifacts, including current PDF/QA identity, all 25 input hashes and unchanged original figure/summary hashes.

Rerunning the arithmetic script regenerates its audit.md and removes the separately appended human-readable agent recheck section. Preserve or renew that manuscript-bound review before rerunning final delivery verification; the verifier intentionally refuses stale or absent review hashes.
