# Environment doctor
## Sub-features
CUDA availability, actual matrix kernel, memory/disk/version report.
## How to get to it (user POV)
PowerShell `scripts/run.ps1 doctor --out evidence/verification/doctor-NN`.
## Driving it with PowerShell
Expect exit0, doctor.json correct=true/cuda=true. Record SHA256 and command transcript.
## Gotchas
This uses GPU but no model. It cannot establish Pythia capacity. Current runtime is amended2.8.0cu126, not old2.9.1plan.
