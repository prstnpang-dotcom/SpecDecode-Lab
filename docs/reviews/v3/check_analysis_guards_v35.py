"""C independent execution of audit guards; synthetic fixtures, no performance charts."""
import sys, tempfile, json, hashlib
from pathlib import Path
root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root/'scripts'))
sys.path.insert(0, str(root/'src'))
import validate_pilot as validation
source = (root/'scripts/verify_analysis_guards.py').read_text()
definitions = source.split('\nresults=[]', 1)[0]
namespace = {'__file__': str(root/'scripts/verify_analysis_guards.py')}
exec(compile(definitions, 'author-fixture-definitions', 'exec'), namespace)
results = []
for case in ('valid','wrong_manifest_hash','bad_output_count','wrong_metadata','missing_observation','unreconstructable_policy','wrong_calibration_ids','changed_input_length','failed_calibration','duplicate_observation','malformed_jsonl','negative_cost','nonfinite_fit','cost_metadata_mismatch','acquisition_below_requests','truncated_failure_file','false_finite_guard','false_mask_guard','changed_min_tokens'):
    with tempfile.TemporaryDirectory(dir=root/'docs/reviews/v3') as directory:
        cal, obs, out = namespace['fixture'](Path(directory), case)
        try:
            validation.load_verified_pilot(cal, obs, out)
            actual, reason = 'accepted', None
        except ValueError as error:
            actual, reason = 'rejected', str(error)
        expected = 'accepted' if case == 'valid' else 'rejected'
        audit = json.loads((out/'run-audit.json').read_text())
        assert actual == expected, (case, actual)
        assert not list(out.glob('*.png')) and not list(out.glob('*.pdf'))
        results.append({'case':case,'expected':expected,'actual':actual,'reason':reason,
                        'status':audit['status'],'passed':True})
record = {'scope':'C independent CPU rerun of author fixtures; not measured performance',
          'validation_sha256':hashlib.sha256((root/'scripts/validate_pilot.py').read_bytes()).hexdigest(),
          'cases':results,'passed':True}
output=root/'docs/reviews/v3/independent-analysis-guards-v35.json'
if output.exists():raise FileExistsError('preserve prior review evidence')
output.write_text(json.dumps(record,indent=2))
print('C independently ran 19 validation fixtures; no plots; all expected outcomes matched')

