# Calibration and observation
## Sub-features
Shared calibration, policy persistence, randomized baselines, original JSONL and costs, failure stop.
## How to get to it (user POV)
README calibrate/run commands, only after C gate2 approval for frozen inputs/code/runtime.
## Driving it with PowerShell
Require16calibrationrows and80observationrows, completion.json, no errors, exact matching IDs, same fingerprints, both GLOBAL/BUCKET referring same calibration IDs. Analyze with scripts/analyze_pilot.py after C result review.
## Gotchas
Actual:16 calibration rows completed; observation stopped after first five-row block due exact-token mismatch,75 requests unrun. failure.json/failure-status and strict run-audit preserved. Do not resume this frozen run. Formal holdout requires new review. No performance plots or payback estimates for this run.
