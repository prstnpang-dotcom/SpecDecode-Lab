import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for key,tail in [('HF_HOME','.cache/huggingface'),('PIP_CACHE_DIR','.cache/pip'),('TEMP','.cache/tmp'),('TMP','.cache/tmp')]:
    os.environ[key]=str(ROOT/tail)
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
import copy,json,time,subprocess,hashlib,platform
from .policy import choose,fingerprint

PROTOCOL='v3.6'
DTYPE='float32'  # v3.6: both models, all methods; v3.5 was float16
MODELS=[('EleutherAI/pythia-1.4b','fedc38a16eea3bd36a96b906d78d11d2ce18ed79'),('EleutherAI/pythia-160m','50f5173d932e8e61f858120bcb800b97af589f46')]
WEIGHT_SHAS=['ad4388632e922d0c58c23cb315292d516deb70af0573f9c1543ce84158bff59c','29d2e457a664e41c12c735f20a36dc0956a665f614a54ce5db21a32e75965270']
def telemetry():
    r=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,memory.free,driver_version,temperature.gpu,power.draw,clocks.sm','--format=csv,noheader'],capture_output=True,text=True)
    return r.stdout.strip() or r.stderr.strip()

class Runner:
    def __init__(self):
        import torch,transformers
        from transformers import AutoTokenizer,AutoModelForCausalLM
        if transformers.__version__!='5.24.1': raise RuntimeError('frozen Transformers version mismatch')
        if torch.__version__!='2.8.0+cu126':raise RuntimeError('v3.2 frozen PyTorch version mismatch')
        self.torch=torch
        from .attention_fp32 import install
        from .numerics import FiniteLogitGuard
        backend=install(DTYPE)
        preflight=time.perf_counter()
        verified=json.loads((ROOT/'evidence/runtime/model-verification.json').read_text())
        if len(verified)!=2:raise RuntimeError('both frozen weights must be verified before model loading')
        small_files=json.loads((ROOT/'evidence/upstream/pythia-manifest.json').read_text(encoding='utf-8'))
        paths=[]
        for (name,revision),expected,row,small in zip(MODELS,WEIGHT_SHAS,verified,small_files):
            if row['model']!=name or row['revision']!=revision or row['weight_sha256']!=expected:raise RuntimeError('model manifest revision/SHA mismatch')
            path=Path(row['path']).resolve();path.relative_to(ROOT.resolve());weight=path/'model.safetensors'
            if weight.stat().st_size!=row['bytes']:raise RuntimeError('weight size changed')
            h=hashlib.sha256()
            with weight.open('rb') as file:
                while block:=file.read(8*1024*1024):h.update(block)
            if h.hexdigest()!=expected:raise RuntimeError('weight content changed')
            for filename,metadata in small['files'].items():
                if hashlib.sha256((path/filename).read_bytes()).hexdigest()!=metadata['sha256']:raise RuntimeError('model/tokenizer file hash mismatch')
            paths.append(path)
        self.verification_seconds=time.perf_counter()-preflight
        self.tokenizer=AutoTokenizer.from_pretrained(paths[0],local_files_only=True)
        draft_tokenizer=AutoTokenizer.from_pretrained(paths[1],local_files_only=True)
        if self.tokenizer.get_vocab()!=draft_tokenizer.get_vocab() or self.tokenizer.eos_token_id!=0 or draft_tokenizer.eos_token_id!=0:raise RuntimeError('tokenizer compatibility failed')
        start=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        self.models=[AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=getattr(torch,DTYPE),attn_implementation='eager',use_safetensors=True,device_map={'':'cuda:0'}).eval() for path in paths]
        torch.cuda.synchronize()
        self.load_seconds=time.perf_counter()-start
        self.load_peak_allocated=torch.cuda.max_memory_allocated()
        self.load_peak_reserved=torch.cuda.max_memory_reserved()
        import psutil
        self.load_host_memory=psutil.Process().memory_info()._asdict()
        self.parameter_placement=[]
        for model in self.models:
            placement={}
            for parameter in model.parameters():
                key=f'{parameter.device}/{parameter.dtype}'
                placement[key]=placement.get(key,0)+parameter.numel()
                if parameter.device.type!='cuda' or parameter.dtype!=getattr(torch,DTYPE):raise RuntimeError('unexpected CPU/meta/offload or parameter dtype')
            self.parameter_placement.append(placement)
        self.base=[copy.deepcopy(m.generation_config) for m in self.models]
        self.guard=FiniteLogitGuard(self.models)
        self.config={'models':MODELS,'torch':torch.__version__,'transformers':transformers.__version__,'dtype':DTYPE,'protocol':PROTOCOL,'attention':'eager','batch':1,'do_sample':False,'max_new_tokens':32,'eos':0,'device':torch.cuda.get_device_name(),'capability':torch.cuda.get_device_capability(),'driver':telemetry().split(',')[3].strip(),'code_hash':self.code_hash()}
        self.config['tokenizer_vocab_hash']=fingerprint(self.tokenizer.get_vocab())
        self.config['cuda_matmul_allow_tf32']=torch.backends.cuda.matmul.allow_tf32
        self.config['deterministic_algorithms']=torch.are_deterministic_algorithms_enabled()
        self.config['loading_device_map']={'':'cuda:0'}
        import importlib.metadata as md
        self.config['accelerate']=md.version('accelerate')
        self.config['parameter_placement']=self.parameter_placement
        self.config['weight_sha256']=WEIGHT_SHAS
        self.config['attention']='repaired_eager_fp32_scores_binary_mask'
        self.config['attention_backend']=backend
        self.config['numerical_guard']=self.guard.identity()
        self.config['min_new_tokens']=0
    @staticmethod
    def code_hash():
        h=hashlib.sha256()
        for p in sorted((ROOT/'src/specdecode_lab').glob('*.py')): h.update(p.name.encode()+p.read_bytes())
        return h.hexdigest()
    def run(self,prompt,method,repeat=0,policy=None,data_hash='',new_tokens=32,min_new_tokens=0):
        torch=self.torch
        target,draft=self.models
        kwargs=dict(max_new_tokens=new_tokens,min_new_tokens=min_new_tokens,do_sample=False,pad_token_id=0,eos_token_id=0,use_cache=True)
        start=time.perf_counter();phase='input_setup'
        record={'source_id':prompt['id'],'repeat':repeat,'method':method,'input_tokens':len(prompt['input_ids']),'max_new_tokens':new_tokens,'min_new_tokens':min_new_tokens}
        self.guard.counts={'target':0,'draft':0}
        try:
            ids=torch.tensor([prompt['input_ids']],device='cuda')
            for m,c in zip(self.models,self.base): m.generation_config=copy.deepcopy(c)
            record['before']=telemetry()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize();start=time.perf_counter();phase='selector_and_generation'
            self.guard.start()
            selected,uncertain=choose(method,len(prompt['input_ids']),policy,self.config,data_hash)
            if selected!='AR':
                draft.generation_config.num_assistant_tokens=4 if selected=='FIXED_K4' else 20
                draft.generation_config.num_assistant_tokens_schedule='constant'
                draft.generation_config.assistant_confidence_threshold=0.0 if selected=='FIXED_K4' else .4
                kwargs['assistant_model']=draft
            with torch.inference_mode(): output=target.generate(ids,**kwargs)
            torch.cuda.synchronize()
            record['raw_logits_all_finite']=self.guard.finish()
            record['binary_attention_mask_valid']=self.guard.mask_valid()
            seconds=time.perf_counter()-start
            if not record['binary_attention_mask_valid']:raise ValueError('Unsupported non-binary additive attention mask')
            if not record['raw_logits_all_finite']:raise FloatingPointError('non-finite raw model logits detected')
            out=output[0,len(prompt['input_ids']):].tolist()
            record.update(seconds=seconds,selected=selected,uncertain=uncertain,output_tokens=len(out),output_ids=out,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),assistant_config_after=draft.generation_config.to_dict(),error=None)
        except Exception as exc:
            record.update(seconds=time.perf_counter()-start,error=repr(exc),failure_phase=phase,output_tokens=0,output_ids=[])
        finally:
            record['forward_counts']=dict(self.guard.counts)
            self.guard.stop()
            for m,c in zip(self.models,self.base): m.generation_config=copy.deepcopy(c)
        record['after']=telemetry()
        return record
