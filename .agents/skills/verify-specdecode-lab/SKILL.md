---
name: verify-specdecode-lab
description: Drive the SpecDecode-Lab PowerShell CLI, retain CPU/CUDA/model correctness evidence, and enforce review gates before exploratory performance runs.
---

# Launch

Work in `D:\AI-Projects\SpecDecode-Lab`. The project `.venv\Scripts\python.exe` is the only interpreter. `scripts\run.ps1` sets project cache/temp/PYTHONPATH. No server remains running. One GPU process at a time, scheduled by A; C independent rerun requires explicit handoff. Never terminate unrelated processes.

# Doctor

`scripts\run.ps1 doctor --out evidence/verification/doctor-NN` with a fresh NN directory. Expect exit0 and doctor.json cuda=true, correct=true, matrix [[7,10],[15,22]], frozen runtime versions. This is a real GPU allocation; cumulative GPU budget is45min in evidence/runtime/gpu-budget.json. It does not load model weights or prove model correctness. Do not overwrite prior evidence.

# Drive

1. `.venv\Scripts\python.exe scripts\verify_cpu.py`: actual CLI parsing/invalid command, policy logic and fresh-process config reload. Evidence includes exit codes.
2. Run Doctor; inspect JSON and command exit code.
3. `.venv\Scripts\python.exe scripts\verify_hf_tiny.py evidence/verification/tiny-hf-NN` with a new directory: actual CPU tiny-random-model HF generation and controlled upstream ROC branch. Never use as Pythia capacity or performance evidence.
4. After verified frozen weights exist, `scripts\run.ps1 smoke --out evidence/verification/smoke-NN`. Expect all checks true for8-token and1-token same IDs, controlled EOS, expected invalid-policy failure, recovery and config reset.
5. Only after C gate2 permits the exact code/config/data, run calibrate/run commands in README to fresh directories. Compare completeness16/80rows, JSONL outputs, version fingerprints, no failure file, and retained calibration cost. Correctness/invalid data stops performance conclusions.

# Evidence

Capture exact commands, exit codes, file SHA256, runtime/config/data versions, expected and actual fields and failure logs. The feature map marks unexecuted journeys. `evidence/verification/skill-proof.json` proves only journeys actually listed there. CPU pass cannot stand in for model correct output. Never generate fake performance charts from synthetic timing fixtures.

# Cleanup

CLI commands exit on completion. No persistent server/process to kill. Preserve output and logs. The CPU fresh-process test deletes only its own temporary fixture via TemporaryDirectory; it never deletes retained proof. Check proof JSON/log files remain after commands exit.

# Helpers

`scripts/verify_cpu.py` and `scripts/verify_hf_tiny.py` are executable helpers described above. `scripts/run.ps1` drives the production CLI. Keep this skill and feature map current after behavior changes; rerun affected journeys and bind their code hash.
