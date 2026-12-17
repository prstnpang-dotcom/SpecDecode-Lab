"""Prove provenance rejection/failure accounting with temporary fixtures, never performance charts."""
import json,copy,tempfile,sys,hashlib
from pathlib import Path
from validate_pilot import ROOT,load_verified_pilot,read
from specdecode_lab.policy import calibrate,choose,fingerprint

manifest=read(ROOT/'data/manifest.json');data_hash=hashlib.sha256((ROOT/'data/manifest.json').read_bytes()).hexdigest()
def save(path,value):path.write_text(json.dumps(value))
def save_rows(path,rows):path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
def fixture(folder,mutation):
    cal=folder/'cal';obs=folder/'obs';out=folder/'audit'
    for path in (cal,obs,out):path.mkdir()
    config={'scope':'controlled validation fixture, not measured data'}
    def row(prompt,repeat,method,policy=None):
        selected,uncertain=choose(method,prompt['input_tokens'],policy,config,data_hash)
        return {'source_id':prompt['id'],'repeat':repeat,'method':method,'input_tokens':prompt['input_tokens'],'max_new_tokens':32,'min_new_tokens':0,'raw_logits_all_finite':True,'binary_attention_mask_valid':True,'seconds':1.0 if selected=='AR' else .5,'output_tokens':4,'output_ids':[1,2,3,0],'error':None,'config_hash':fingerprint(config),'data_hash':data_hash,'selected':selected,'uncertain':uncertain}
    calibration=[row(prompt,repeat,method) for prompt in manifest if prompt['role']=='calibration' for repeat in (0,1) for method in ('AR','FIXED_K4')]
    policy=calibrate(calibration,config,data_hash);policy['calibration_run_ids']=[f"{r['source_id']}:{r['repeat']}:{r['method']}" for r in calibration]
    observations=[row(prompt,repeat,method,policy) for prompt in manifest if prompt['role']=='observation' for repeat in (0,1) for method in ('AR','FIXED_K4','HF_DYNAMIC','GLOBAL','BUCKET')]
    meta={'data_hash':data_hash,'config':config,'acquisition_seconds':sum(r['seconds'] for r in calibration)+5,'warmup_seconds':2,'model_load_seconds':1,'row_count':16,'mode':'calibrate'}
    obs_meta={**meta,'acquisition_seconds':sum(r['seconds'] for r in observations)+5,'row_count':80,'mode':'run'}
    total_fit=sum(policy['fit_seconds'].values())+.001
    policy['cost']={'acquisition_seconds':meta['acquisition_seconds'],'warmup_seconds':2,'total_fit_seconds':total_fit,'inclusive_seconds_before_serialization':meta['acquisition_seconds']+total_fit+2}
    if mutation=='wrong_manifest_hash':policy['data_hash']='different'
    if mutation=='bad_output_count':observations[0]['output_tokens']=3
    if mutation=='wrong_metadata':obs_meta['data_hash']='different'
    if mutation=='missing_observation':observations.pop()
    if mutation=='unreconstructable_policy':policy['GLOBAL']['costs_by_repeat_and_pooled'][0]['AR']=99
    if mutation=='wrong_calibration_ids':policy['calibration_run_ids'][0]='wrong'
    if mutation=='changed_input_length':observations[0]['input_tokens']=96
    if mutation=='failed_calibration':calibration[0]['error']='controlled failure'
    if mutation=='duplicate_observation':observations.append(copy.deepcopy(observations[0]))
    if mutation=='negative_cost':policy['cost']['acquisition_seconds']=-1
    if mutation=='nonfinite_fit':policy['fit_seconds']['GLOBAL']=float('nan')
    if mutation=='cost_metadata_mismatch':meta['acquisition_seconds']+=1
    if mutation=='acquisition_below_requests':obs_meta['acquisition_seconds']=1
    if mutation=='false_finite_guard':observations[0]['raw_logits_all_finite']=False
    if mutation=='false_mask_guard':observations[0]['binary_attention_mask_valid']=False
    if mutation=='changed_min_tokens':observations[0]['min_new_tokens']=16
    save_rows(cal/'runs.jsonl',calibration);save_rows(obs/'runs.jsonl',observations)
    if mutation=='malformed_jsonl':
        with (obs/'runs.jsonl').open('a') as file:file.write('not-json\n')
    save(cal/'policy.json',policy)
    save(cal/'serialization.json',{'seconds':.001})
    if mutation=='truncated_failure_file':(obs/'failure.json').write_text('{broken')
    for path in (cal,obs):save(path/'config.json',config);save(path/'completion.json',{'status':'complete fixture'})
    save(cal/'metadata.json',meta);save(obs/'metadata.json',obs_meta)
    return cal,obs,out

results=[]
for mutation in ('valid','wrong_manifest_hash','bad_output_count','wrong_metadata','missing_observation','unreconstructable_policy','wrong_calibration_ids','changed_input_length','failed_calibration','duplicate_observation','malformed_jsonl','negative_cost','nonfinite_fit','cost_metadata_mismatch','acquisition_below_requests','truncated_failure_file','false_finite_guard','false_mask_guard','changed_min_tokens'):
    with tempfile.TemporaryDirectory(dir=ROOT/'.cache/tmp') as directory:
        cal,obs,out=fixture(Path(directory),mutation)
        try:
            load_verified_pilot(cal,obs,out);actual='accepted'
        except ValueError as error:actual='rejected';reason=str(error)
        expected='accepted' if mutation=='valid' else 'rejected'
        assert actual==expected,(mutation,actual)
        audit=read(out/'run-audit.json')
        if mutation=='missing_observation':assert audit['observation']['unrecorded_planned_requests']==1
        if mutation=='failed_calibration':assert audit['calibration']['recorded_failed_requests']==1
        if mutation=='truncated_failure_file':assert 'parse_error' in audit['observation']['failure_files']['failure.json']
        assert not list(out.glob('*.png')) and not list(out.glob('*.pdf'))
        results.append({'case':mutation,'expected':expected,'actual':actual,'passed':True})
output=ROOT/(sys.argv[1] if len(sys.argv)>1 else 'evidence/verification/analysis-guards-01.json')
if output.exists():raise FileExistsError('preserve prior verification')
output.write_text(json.dumps({'scope':'temporary synthetic validation fixtures only; no performance plots or empirical claims','cases':results,'validation_sha256':hashlib.sha256((ROOT/'scripts/validate_pilot.py').read_bytes()).hexdigest(),'passed':True},indent=2));print(f'{len(results)} validation/failure-accounting cases passed; no charts generated')
