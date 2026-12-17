"""Independent C negative audit probes. No performance estimates or plots."""
import sys, tempfile, json, hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(root/'scripts'),str(root/'src')]
import validate_pilot as validation
ns={}
exec(compile((root/'scripts/verify_analysis_guards.py').read_text().split('\nresults=[]',1)[0], 'fixture-definitions','exec'),ns)
results=[]
for case in ('negative_calibration_cost','truncated_failure_file'):
    with tempfile.TemporaryDirectory(dir=root/'docs/reviews/v3') as directory:
        cal,obs,out=ns['fixture'](Path(directory),'valid')
        if case=='negative_calibration_cost':
            policy=json.loads((cal/'policy.json').read_text())
            policy['cost']={'acquisition_seconds':-1.0,'warmup_seconds':0.0}
            (cal/'policy.json').write_text(json.dumps(policy))
            (cal/'serialization.json').write_text('{"seconds":0.0}')
        else:
            (obs/'failure.json').write_text('{"truncated":')
        try:
            validation.load_verified_pilot(cal,obs,out)
            actual,reason='accepted',None
        except Exception as error:
            actual,reason='rejected',repr(error)
        results.append({'case':case,'actual':actual,'reason':reason,'audit_preserved':(out/'run-audit.json').exists()})
record={'scope':'C independent negative guard probes, synthetic fixtures only; no performance',
        'validation_sha256':hashlib.sha256((root/'scripts/validate_pilot.py').read_bytes()).hexdigest(),'cases':results}
output=root/'docs/reviews/v3/independent-analysis-negative-probes-20261129.json'
if output.exists():raise FileExistsError('preserve previous independent evidence')
output.write_text(json.dumps(record,indent=2))
print(json.dumps(record))
