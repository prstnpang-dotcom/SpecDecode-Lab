"""A-owned bounded setup watcher: correctness only, never starts performance experiments."""
import json,time,subprocess,hashlib,datetime,sys,os,traceback
from pathlib import Path
root=Path(__file__).resolve().parents[1];os.environ['PYTHONPATH']=str(root/'src')
sys.path.insert(0, str(root/'src'))
started=time.monotonic();deadline=started+7200
attempt=root/'evidence/runtime'/('setup-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));attempt.mkdir()
results=[]
def write(value):
    value.update(attempt=str(attempt.relative_to(root)),elapsed_seconds=time.monotonic()-started,pid=os.getpid())
    text=json.dumps(value,indent=2);(attempt/'status.json').write_text(text);(root/'evidence/runtime/setup-watcher.json').write_text(text)
def remaining():
    value=deadline-time.monotonic()
    if value<=0:raise TimeoutError('two-hour total setup watcher bound reached; not hardware insufficiency')
    return value
def validate_models(rows):
    from specdecode_lab.runner import MODELS,WEIGHT_SHAS
    if not isinstance(rows,list) or len(rows)!=2:raise ValueError('invalid model manifest schema')
    for row,(name,revision),expected,size in zip(rows,MODELS,WEIGHT_SHAS,[2930002184,374998696]):
        if not isinstance(row,dict) or row.get('model')!=name or row.get('revision')!=revision or row.get('weight_sha256')!=expected or row.get('bytes')!=size:raise ValueError('model manifest identity/revision/hash/size mismatch')
        folder=Path(row['path']).resolve();folder.relative_to((root/'.cache/huggingface').resolve())
        if folder.name!=revision:raise ValueError('snapshot path revision mismatch')
        weight=folder/'model.safetensors'
        if weight.stat().st_size!=size:raise ValueError('actual weight size mismatch')
        digest=hashlib.sha256()
        with weight.open('rb') as f:
            while block:=f.read(8*1024*1024):remaining();digest.update(block)
        if digest.hexdigest()!=expected:raise ValueError('actual weight SHA mismatch')
try:
    while True:
        remaining();manifest=root/'evidence/runtime/model-verification.json'
        try:rows=json.loads(manifest.read_text()) if manifest.exists() else []
        except json.JSONDecodeError:rows=[]
        if isinstance(rows,list) and len(rows)==2:validate_models(rows);break
        if rows and (not isinstance(rows,list) or len(rows)>2):raise ValueError('malformed model manifest')
        write({'status':'waiting for complete model artifacts','scope':'no GPU task and no performance; two-hour total setup limit'})
        time.sleep(min(10,remaining()))
    paths=list((root/'src').rglob('*.py'))+list((root/'tests').glob('*.py'))+list((root/'scripts').glob('*.py'))+[root/'data/manifest.json',root/'docs/plans/2026-11-28-contribution-plan-v3.md',root/'docs/plans/2026-11-28-protocol-v3.1-execution.md',root/'docs/plans/2026-11-28-protocol-v3.2-runtime.md',manifest]
    (attempt/'pre-gate2-snapshot.json').write_text(json.dumps([{'path':str(p.relative_to(root)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths],indent=2))
    relative=attempt.relative_to(root).as_posix()
    commands=[['scripts/verify_cpu.py',relative+'/cpu'],['-m','specdecode_lab','doctor','--out',relative+'/doctor'],['-m','specdecode_lab','smoke','--out',relative+'/smoke']]
    for index,args in enumerate(commands):
        log=attempt/f'step-{index}.log';before=time.monotonic();limit=min(600,remaining())
        budget=root/'evidence/runtime/gpu-budget.json';prior=json.loads(budget.read_text()) if budget.exists() else []
        if index:limit=min(limit,2700-sum(x['seconds'] for x in prior))
        if limit<=0:raise TimeoutError('cumulative GPU budget exhausted')
        with log.open('w') as f:
            process=subprocess.Popen([sys.executable,*args],cwd=root,stdout=f,stderr=f)
            write({'status':'running correctness only','child_pid':process.pid,'command':[sys.executable,*args],'timeout_seconds':limit,'steps':results})
            try:code=process.wait(timeout=limit)
            except subprocess.TimeoutExpired:
                process.kill();process.wait()
                if index:
                    now=json.loads(budget.read_text()) if budget.exists() else []
                    if len(now)==len(prior):
                        now.append({'argv':args,'seconds':time.monotonic()-before,'status':'watcher killed its own timed-out child; charged GPU budget conservatively'});budget.write_text(json.dumps(now,indent=2))
                raise
        results.append({'command':[sys.executable,*args],'exit_code':code,'log':str(log.relative_to(root))})
        if code:raise RuntimeError('correctness step failed; performance blocked')
        if index and not json.loads((attempt/('doctor' if index==1 else 'smoke')/('doctor.json' if index==1 else 'smoke.json')).read_text())['correct']:raise RuntimeError('correctness artifact false despite process exit')
    write({'status':'ready for independent C gate2; not approved for performance','steps':results,'finished_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()});print('READY_FOR_C_GATE2',flush=True)
except BaseException as exc:
    write({'status':'setup stopped/failed; no hardware insufficiency or performance conclusion','steps':results,'error':repr(exc),'traceback':traceback.format_exc(),'finished_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()});raise
