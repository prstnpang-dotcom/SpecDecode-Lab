"""Actual HF CPU generation semantics with random tiny GPTNeoX; never benchmark evidence."""
import os,sys,json,copy,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src'))
from specdecode_lab.runner import ROOT
import torch,transformers
from transformers import GPTNeoXConfig,GPTNeoXForCausalLM,GenerationConfig,LogitsProcessor
from transformers.generation.candidate_generator import AssistedCandidateGenerator
torch.set_num_threads(1);torch.manual_seed(1729)
cfg=GPTNeoXConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,max_position_embeddings=128,bos_token_id=1,eos_token_id=63,pad_token_id=63)
target=GPTNeoXForCausalLM(cfg).eval();target.config._attn_implementation='eager'
same=copy.deepcopy(target);torch.manual_seed(1730);different=GPTNeoXForCausalLM(cfg).eval();different.config._attn_implementation='eager'
ids=torch.tensor([[1,3,5,7]])
trace=[]
class EndAfterOne(LogitsProcessor):
    def __call__(self,input_ids,scores):
        if input_ids.shape[-1]>=ids.shape[-1]+1:
            scores[:]=float('-inf');scores[:,63]=0
        return scores
original_get=AssistedCandidateGenerator.get_candidates;original_update=AssistedCandidateGenerator.update_candidate_strategy
def get(self,input_ids,**kwargs):
    result=original_get(self,input_ids,**kwargs);self._diagnostic_draft_count=result[0].shape[-1]-input_ids.shape[-1];self._diagnostic_candidates=result[0][0,input_ids.shape[-1]:].tolist();return result
def update(self,input_ids,scores,num_matches):
    trace.append({'draft_tokens':self._diagnostic_draft_count,'candidate_ids':self._diagnostic_candidates,'accepted':int(num_matches),'threshold_before':float(self.assistant_generation_config.assistant_confidence_threshold)})
    return original_update(self,input_ids,scores,num_matches)
AssistedCandidateGenerator.get_candidates=get;AssistedCandidateGenerator.update_candidate_strategy=update
cases=[]
try:
    for label,draft,threshold,k,new,eos in [('same-fixed',same,0.,4,8,None),('different-fixed',different,0.,4,8,None),('different-native-dynamic',different,.4,20,8,None),('remaining-one',same,0.,4,1,None),('forced-eos',same,0.,4,1,63),('accepted-candidate-eos',same,0.,4,8,None)]:
        target.generation_config=GenerationConfig.from_model_config(cfg);draft.generation_config=GenerationConfig.from_model_config(cfg)
        draft.generation_config.num_assistant_tokens=k;draft.generation_config.num_assistant_tokens_schedule='constant';draft.generation_config.assistant_confidence_threshold=threshold
        kwargs=dict(max_new_tokens=new,do_sample=False,forced_eos_token_id=eos)
        if label=='accepted-candidate-eos':kwargs['logits_processor']=[EndAfterOne()]
        with torch.inference_mode():expected=target.generate(ids,**kwargs)
        trace.clear()
        with torch.inference_mode():actual=target.generate(ids,assistant_model=draft,**kwargs)
        cases.append({'case':label,'expected_ids':expected.tolist(),'actual_ids':actual.tolist(),'correct':torch.equal(expected,actual),'trace':copy.deepcopy(trace)})
finally:
    AssistedCandidateGenerator.get_candidates=original_get;AssistedCandidateGenerator.update_candidate_strategy=original_update
# The real upstream method on an exact-class controlled state: proves ROC branch is available.
probe=object.__new__(AssistedCandidateGenerator)
probe.assistant_generation_config=GenerationConfig(num_assistant_tokens_schedule='constant',assistant_confidence_threshold=.4)
probe.generation_config=copy.deepcopy(probe.assistant_generation_config)
probe.probs=[.1,.2,.8,.9,.3,.7];probe.matches=[0,0,1,1,0]
original_update(probe,ids,torch.zeros(1,2,64),1)
roc={'controlled_probabilities':probe.probs,'controlled_labels':probe.matches,'before':.4,'after':float(probe.assistant_generation_config.assistant_confidence_threshold),'synced':bool(probe.generation_config.assistant_confidence_threshold==probe.assistant_generation_config.assistant_confidence_threshold)}
checks={'all_ids_equal':all(c['correct'] for c in cases),'all_accept_observed':any(x['draft_tokens']>0 and x['accepted']==x['draft_tokens'] for x in cases[0]['trace']),'rejection_observed':any(x['accepted']<x['draft_tokens'] for x in cases[1]['trace']),'forced_eos':cases[-1]['actual_ids'][0][-1]==63,'roc_updates':roc['after']!=roc['before'] and roc['synced']}
checks['eos_inside_candidate']=any(x['draft_tokens']>=2 and x['candidate_ids'][-1]==63 for x in cases[-1]['trace']) and len(cases[-1]['actual_ids'][0])==6
result={'scope':'CPU random tiny GPTNeoX semantic diagnostics; not frozen Pythia correctness/capacity/performance','torch':torch.__version__,'transformers':transformers.__version__,'cases':cases,'controlled_native_roc':roc,'checks':checks,'passed':all(checks.values())}
out=root/(sys.argv[1] if len(sys.argv)>1 else 'evidence/verification/tiny-hf');out.mkdir(parents=True,exist_ok=True)
if (out/'result.json').exists():raise FileExistsError('new tiny verification output directory required')
(out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(checks));raise SystemExit(0 if result['passed'] else 1)
