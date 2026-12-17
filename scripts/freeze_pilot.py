"""Freeze reviewable code/config/data before calibration; no GPU or generation."""
import sys,json,hashlib,datetime,shutil
from pathlib import Path
root=Path(__file__).resolve().parents[1]
out=root/'evidence/freezes'/('pilot-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));out.mkdir(parents=True)
paths=list((root/'src/specdecode_lab').glob('*.py'))+list((root/'tests').glob('*.py'))
paths += [root/'scripts'/name for name in ('analyze_pilot.py','validate_pilot.py','verify_analysis_guards.py','run.ps1','verify_v36_regression.py','freeze_pilot.py')]
paths += list((root/'docs/plans').glob('*protocol-v3*.md'))+[root/'docs/plans/2026-11-28-contribution-plan-v3.md',root/'data/manifest.json',root/'requirements-lock.txt',root/'evidence/runtime/model-verification.json']
smoke_config=root/(sys.argv[1] if len(sys.argv)>1 else 'evidence/verification/cli-v35-smoke-20261129')/'config.json'
shutil.copy2(smoke_config,out/'config.json')
snapshot={'scope':'exploratory 4 calibration + 8 distinct observation sources; no performance seen','protocol':(sys.argv[2] if len(sys.argv)>2 else 'v3.5'),'smoke_config_source':str(smoke_config.relative_to(root)),'frozen_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':[{'path':str(path.relative_to(root)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()} for path in sorted(paths)],'config_sha256':hashlib.sha256((out/'config.json').read_bytes()).hexdigest()}
(out/'manifest.json').write_text(json.dumps(snapshot,indent=2));print(str(out))
