"""CPU verification: real CLI parsing, fresh-process configuration and policy tests."""
import os,subprocess,sys,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1];os.environ['PYTHONPATH']=str(root/'src')
sys.path.insert(0,str(root/'src'))
from specdecode_lab.runner import Runner
out=root/(sys.argv[1] if len(sys.argv)>1 else 'evidence/verification/cpu');out.mkdir(parents=True,exist_ok=True)
if len(sys.argv)>1 and (out/'result.json').exists():raise FileExistsError('preserve prior verification')
commands=[(['-m','unittest','discover','-s','tests','-p','test_core_stdlib.py','-v'],0),(['-m','specdecode_lab','--help'],0),(['-m','specdecode_lab','not-a-command','--out','never-created'],2)]
results=[]
for i,(args,expected) in enumerate(commands):
    run=subprocess.run([sys.executable,*args],cwd=root,capture_output=True,text=True)
    (out/f'{i}.log').write_text(run.stdout+run.stderr,encoding='utf-8')
    results.append({'command':[sys.executable,*args],'expected_exit':expected,'actual_exit':run.returncode,'passed':expected==run.returncode})
if (root/'never-created').exists():raise RuntimeError('invalid command produced output side effect')
record={'code_hash':Runner.code_hash(),'checks':results,'all_passed':all(x['passed'] for x in results),'scope':'CPU only; CUDA/model correctness blocked until environment ready'}
(out/'result.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))
raise SystemExit(0 if record['all_passed'] else 1)
