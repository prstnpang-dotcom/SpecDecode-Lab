import argparse,json,time,random,hashlib,sys,traceback,datetime,copy
from pathlib import Path
from .runner import ROOT,Runner,telemetry
from .policy import calibrate
LAST_OUTPUT=None
GPU_START=None
GPU_PREVIOUS=0.0

def start_gpu_budget():
    global GPU_START,GPU_PREVIOUS
    ledger=ROOT/'evidence/runtime/gpu-budget.json'
    GPU_PREVIOUS=sum(x['seconds'] for x in json.loads(ledger.read_text())) if ledger.exists() else 0.0
    if GPU_PREVIOUS>=2700:raise RuntimeError('cumulative 45 minute GPU budget exhausted')
    GPU_START=time.perf_counter()

def check_gpu_budget():
    if GPU_START is not None and GPU_PREVIOUS+time.perf_counter()-GPU_START>2700:raise RuntimeError('cumulative 45 minute GPU budget exceeded')

def write(path,value):
    p=ROOT/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    global LAST_OUTPUT
    p=argparse.ArgumentParser();p.add_argument('command',choices=['doctor','smoke','calibrate','run']);p.add_argument('--out',required=True);p.add_argument('--policy');a=p.parse_args()
    out=(ROOT/a.out).resolve();out.relative_to(ROOT.resolve());out.mkdir(parents=True,exist_ok=True)
    if a.policy:(ROOT/a.policy).resolve().relative_to(ROOT.resolve())
    LAST_OUTPUT=out
    if (out/'runs.jsonl').exists() or (out/'smoke.json').exists():raise FileExistsError('refusing to overwrite prior run')
    write(out/'session.json',{'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'argv':sys.argv,'code_hash':Runner.code_hash(),'status':'started'})
    if a.command=='doctor':
        import torch,shutil,psutil,importlib.metadata as md
        start_gpu_budget()
        x=torch.tensor([[1.,2.],[3.,4.]],device='cuda'); result=x@x;torch.cuda.synchronize()
        report={'gpu':telemetry(),'cuda':torch.cuda.is_available(),'matrix':result.tolist(),'correct':result.tolist()==[[7.,10.],[15.,22.]],'ram_total':psutil.virtual_memory().total,'ram_available':psutil.virtual_memory().available,'disk_free':shutil.disk_usage(ROOT).free,'versions':{k:md.version(k) for k in ['torch','transformers','scikit-learn']}}
        write(out/'doctor.json',report);print(json.dumps(report));return
    start_gpu_budget();runner=Runner()
    write(out/'config.json',runner.config)
    write(out/'loading.json',{'seconds':runner.load_seconds,'file_verification_seconds':runner.verification_seconds,'cuda_peak_allocated':runner.load_peak_allocated,'cuda_peak_reserved':runner.load_peak_reserved,'host_memory':runner.load_host_memory,'parameter_placement':runner.parameter_placement})
    if a.command=='smoke':
        prompt={'id':'smoke-not-pilot','input_ids':runner.tokenizer.encode('The lighthouse keeper opened the logbook and wrote the following observation:')}
        rows=[runner.run(prompt,m,new_tokens=8) for m in ['AR','FIXED_K4','HF_DYNAMIC','AR']]
        one=[runner.run(prompt,m,new_tokens=1) for m in ['AR','FIXED_K4','HF_DYNAMIC']]
        failure=runner.run(prompt,'GLOBAL',policy=None,new_tokens=8)
        recovery=runner.run(prompt,'AR',new_tokens=8)
        saved=copy.deepcopy(runner.base)
        for base in runner.base:base.forced_eos_token_id=0
        eos=[runner.run(prompt,m,new_tokens=1) for m in ['AR','FIXED_K4','HF_DYNAMIC']]
        runner.base=saved
        for model,base in zip(runner.models,saved):model.generation_config=copy.deepcopy(base)
        reset=all(model.generation_config.to_dict()==base.to_dict() for model,base in zip(runner.models,runner.base))
        checks={'same_tokens_8':all(not r['error'] and r['output_ids']==rows[0]['output_ids'] for r in rows),'same_tokens_1':all(not r['error'] and r['output_ids']==one[0]['output_ids'] and r['output_tokens']==1 for r in one),'forced_eos':all(not r['error'] and r['output_ids']==[0] for r in eos),'expected_failure':bool(failure['error']),'recovery':not recovery['error'] and recovery['output_ids']==rows[0]['output_ids'],'config_reset':reset}
        report={'config':runner.config,'load_seconds':runner.load_seconds,'rows':rows,'one_token':one,'forced_eos':eos,'failure':failure,'recovery':recovery,'checks':checks,'correct':all(checks.values()),'scope':'correctness diagnostics, not benchmark'}
        write(out/'smoke.json',report);print('correct',report['correct']);sys.exit(0 if report['correct'] else 2)
    manifest_path=ROOT/'data/manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    data_hash=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    policy=json.loads((ROOT/a.policy).read_text(encoding='utf-8')) if a.policy else None
    role='calibration' if a.command=='calibrate' else 'observation'
    prompts=[r for r in manifest if r['role']==role]
    methods=['AR','FIXED_K4'] if a.command=='calibrate' else ['AR','FIXED_K4','HF_DYNAMIC','GLOBAL','BUCKET']
    warm={'id':'warmup','input_ids':runner.tokenizer.encode('A clear explanation of the algorithm starts with the input sequence and then')}
    ws=time.perf_counter();warm_rows=[runner.run(warm,m,new_tokens=8) for m in ['AR','FIXED_K4','HF_DYNAMIC']];warm_seconds=time.perf_counter()-ws
    write(out/'warmup.json',warm_rows)
    if any(r['error'] or r['output_ids']!=warm_rows[0]['output_ids'] for r in warm_rows):raise RuntimeError('warmup correctness failed')
    rng=random.Random(1729 if a.command=='calibrate' else 1730)
    rows=[];source_outputs={};start=time.perf_counter()
    with (out/'runs.jsonl').open('w',encoding='utf-8') as f:
        for prompt in prompts:
            for rep in (0,1):
                order=methods.copy();rng.shuffle(order);paired=[]
                for order_index,method in enumerate(order):
                    check_gpu_budget()
                    r=runner.run(prompt,method,rep,policy,data_hash);r.update(order_index=order_index,config_hash=hashlib.sha256(json.dumps(runner.config,sort_keys=True).encode()).hexdigest(),data_hash=data_hash)
                    rows.append(r);paired.append(r);f.write(json.dumps(r)+'\n');f.flush()
                    write(out/'progress.json',{'completed_rows':len(rows),'elapsed_seconds':time.perf_counter()-start,'last_source':prompt['id'],'last_method':method})
                    if r['error']: write(out/'failure.json',r);raise RuntimeError('failure; stop comparison')
                if any(r['output_ids']!=paired[0]['output_ids'] for r in paired):
                    write(out/'failure.json',{'reason':'token mismatch','rows':paired});raise RuntimeError('correctness failure; stop')
                if prompt['id'] in source_outputs and paired[0]['output_ids']!=source_outputs[prompt['id']]:
                    write(out/'failure.json',{'reason':'cross-repeat token mismatch','rows':paired});raise RuntimeError('cross-repeat correctness failure; stop')
                source_outputs[prompt['id']]=paired[0]['output_ids']
                check_gpu_budget()
    acquisition=time.perf_counter()-start
    write(out/'metadata.json',{'config':runner.config,'data_hash':data_hash,'model_load_seconds':runner.load_seconds,'warmup_seconds':warm_seconds,'acquisition_seconds':acquisition,'row_count':len(rows),'mode':a.command})
    if a.command=='calibrate':
        s=time.perf_counter();fitted=calibrate(rows,runner.config,data_hash);fit=time.perf_counter()-s
        fitted['cost']={'acquisition_seconds':acquisition,'total_fit_seconds':fit,'warmup_seconds':warm_seconds,'inclusive_seconds_before_serialization':acquisition+fit+warm_seconds}
        fitted['calibration_run_ids']=[f"{r['source_id']}:{r['repeat']}:{r['method']}" for r in rows]
        s=time.perf_counter();write(out/'policy.json',fitted);write(out/'serialization.json',{'seconds':time.perf_counter()-s})
    print('completed',len(rows))
    write(out/'completion.json',{'ended_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'complete','row_count':len(rows)})
if __name__=='__main__':
    try:main()
    except Exception as exc:
        if LAST_OUTPUT:write(LAST_OUTPUT/'failure-status.json',{'ended_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'error':repr(exc),'traceback':traceback.format_exc(),'status':'failed; no performance conclusion'})
        raise
    finally:
        if GPU_START is not None:
            ledger=ROOT/'evidence/runtime/gpu-budget.json'
            entries=json.loads(ledger.read_text()) if ledger.exists() else []
            entries.append({'argv':sys.argv,'seconds':time.perf_counter()-GPU_START,'ended_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
            write(ledger,entries)
