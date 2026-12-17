# Policy and config
## Sub-features
AR/k4 two branches; GLOBAL/BUCKET synthetic counterexample; boundaries; missing/invalid data; JSON reload.
## How to get to it (user POV)
`.venv/Scripts/python.exe scripts/verify_cpu.py`.
## Driving it with Python
Expect tests exit0, CLI help exit0, invalid command exit2, no output-directory side effect. Read result.json and underlying logs.
## Gotchas
Synthetic timing values are unit fixtures, never empirical performance. Configuration hash must bind actual runtime before calibration.
