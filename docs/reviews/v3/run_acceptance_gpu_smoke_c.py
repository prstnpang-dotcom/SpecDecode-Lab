"""C independent one-shot doctor then smoke. No production edits, no pilot."""
import datetime,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
root=Path(__file__).resolve().parents[3]
out=root/'evidence/verification/acceptance-gpu-smoke-c-20261130'
out.mkdir(exist_ok=False)
expected='2b65c52ed061e9b0fe801cfae13a8a3eb4dbc27767f5ff8b3336ccd68eb42703'
def code_hash():
    h=hashlib.sha256()
    for p in sorted((root/'src/specdecode_lab').glob('*.py')):h.update(p.name.encode()+p.read_bytes())
    return h.hexdigest()
def write(name,value):(out/name).write_text(json.dumps(value,indent=2),encoding='utf-8')
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
status={'scope':'C independent GPU doctor + frozen-model smoke only; no pilot or performance','started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'expected_code_hash':expected,'commands':[]}
try:
    assert code_hash()==expected,'unexpected current code'
    budget_before=sum(r['seconds'] for r in read(root/'evidence/runtime/gpu-budget.json'))
    assert budget_before<2700,'GPU budget exhausted'
    status['budget_before_seconds']=budget_before
    write('snapshot-before.json',[{'path':str(p.relative_to(root)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in list((root/'src/specdecode_lab').glob('*.py'))+[root/'data/manifest.json',root/'requirements-lock.txt',root/'scripts/run.ps1',root/'docs/plans/2026-11-30-protocol-v3.6-fp32.md']])
    write('resource-before.json',{'nvidia_smi':subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.free,memory.total,temperature.gpu','--format=csv,noheader'],capture_output=True,text=True).stdout})
    for name in ('doctor','smoke'):
        command=['powershell.exe','-NoProfile','-File',str(root/'scripts/run.ps1'),name,'--out',str((out/name).relative_to(root))]
        with (out/(name+'-stdout.log')).open('w',encoding='utf-8') as stdout,(out/(name+'-stderr.log')).open('w',encoding='utf-8') as stderr:
            began=time.perf_counter();p=subprocess.run(command,cwd=root,stdout=stdout,stderr=stderr,timeout=180)
        status['commands'].append({'command':command,'exit_code':p.returncode,'wall_seconds':time.perf_counter()-began})
        write('execution-status.json',status)
        assert p.returncode==0,f'{name} failed; stop without retry'
        if name=='doctor':
            d=read(out/'doctor/doctor.json')
            assert d['cuda'] and d['correct'] and d['matrix']==[[7.,10.],[15.,22.]],'doctor result failed'
    s=read(out/'smoke/smoke.json');c=read(out/'smoke/config.json')
    success=s['rows']+s['one_token']+s['forced_eos']+[s['recovery']]
    checks={'doctor_cuda_matrix':True,'cli_checks_6_of_6':len(s['checks'])==6 and all(s['checks'].values()),'actual8_equal':all(not r['error'] and r['output_tokens']==len(r['output_ids'])==8 and r['output_ids']==s['rows'][0]['output_ids'] for r in s['rows']),'actual1_equal':all(not r['error'] and r['output_tokens']==len(r['output_ids'])==1 and r['output_ids']==s['one_token'][0]['output_ids'] for r in s['one_token']),'forced_eos':all(not r['error'] and r['output_ids']==[0] for r in s['forced_eos']),'expected_invalid_policy':bool(s['failure']['error']) and 'missing or invalid policy' in s['failure']['error'] and s['failure']['forward_counts']=={'target':0,'draft':0},'recovery_exact':not s['recovery']['error'] and s['recovery']['output_ids']==s['rows'][0]['output_ids'] and s['recovery']['forward_counts']==s['rows'][0]['forward_counts'],'config_reset':s['checks']['config_reset'],'all_raw_finite_and_masks':all(r['raw_logits_all_finite'] is True and r['binary_attention_mask_valid'] is True for r in success),'frozen_code_unchanged':code_hash()==expected==c['code_hash'],'fp32_current':c['dtype']=='float32' and c['protocol']=='v3.6' and c['cuda_matmul_allow_tf32'] is False,'two_models_cuda_fp32':len(c['parameter_placement'])==2 and all(set(x)=={'cuda:0/torch.float32'} for x in c['parameter_placement'])}
    status.update(checks=checks,passed=all(checks.values()),actual8_ids=s['rows'][0]['output_ids'],actual1_ids=s['one_token'][0]['output_ids'],budget_after_seconds=sum(r['seconds'] for r in read(root/'evidence/runtime/gpu-budget.json')),config=c,peak_allocated_bytes=max(r['peak_allocated'] for r in success))
    assert status['passed'],'raw smoke verification failed'
except Exception as e:
    status.update(passed=False,error=repr(e),traceback=traceback.format_exc());raise
finally:
    status['ended_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    write('execution-status.json',status)
    write('evidence-hashes.json',[{'path':str(p.relative_to(root)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in out.rglob('*') if p.is_file() and p.name!='evidence-hashes.json'])
    print(json.dumps({k:v for k,v in status.items() if k not in ('config','commands')},indent=2))
