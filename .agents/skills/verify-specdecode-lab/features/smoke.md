# Frozen-model correctness
## Sub-features
AR/fixed4/native dynamic same IDs; repeat reset; remaining length1; controlled EOS; invalid policy and recovery.
## How to get to it (user POV)
`scripts/run.ps1 smoke --out evidence/verification/smoke-NN` after weight SHA verification.
## Driving it with PowerShell
Expect exit0 and all smoke checks true; inspect exact token arrays and memory peaks. Any mismatch blocks calibration.
## Gotchas
Actual v3.5 CLI natural8-token/remaining1/EOS and nonpilot controlled16-token/cache/injection tests passed. The later O-S-P1 observation fails fixed-k4 versus AR exact IDs, despite finite logits. Smoke success is scoped, not universal correctness; performance gate now closed.
