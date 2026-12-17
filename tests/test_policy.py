import copy
import pytest
from specdecode_lab.policy import bucket,calibrate,choose

def rows():
    return [dict(source_id=s,repeat=r,method=m,input_tokens=n,seconds=1 if m=='AR' else .8,output_tokens=4,output_ids=[1,2,3,4],error=None) for s,n in [('a',32),('b',32),('c',96),('d',96)] for r in (0,1) for m in ('AR','FIXED_K4')]

def test_select_and_reload(tmp_path):
    import json
    p=calibrate(rows(),{'x':1},'data');f=tmp_path/'policy.json';f.write_text(json.dumps(p));p=json.loads(f.read_text())
    assert choose('GLOBAL',32,p,{'x':1},'data')==('FIXED_K4',False)
    assert choose('BUCKET',96,p,{'x':1},'data')==('FIXED_K4',False)
    with pytest.raises(ValueError):choose('GLOBAL',32,p,{'x':2},'data')
    with pytest.raises(ValueError):choose('GLOBAL',32,None,{'x':1},'data')

def test_tie_and_reversal():
    r=rows()
    for x in r:x['seconds']=1
    p=calibrate(r,{},'d');assert p['GLOBAL']['selected']=='AR' and p['GLOBAL']['uncertain']
    r=rows();r[3]['seconds']=1.2
    p=calibrate(r,{},'d');assert p['GLOBAL']['rank_reversal'] and p['GLOBAL']['selected']=='AR'

def test_boundaries():
    assert bucket(64)=='short' and bucket(65)=='long'
    for n in (0,129):
        with pytest.raises(ValueError):bucket(n)

@pytest.mark.parametrize('change',['missing','zero','error','mismatch','duplicate'])
def test_invalid(change):
    r=rows()
    if change=='missing':r.pop()
    if change=='zero':r[0]['output_tokens']=0
    if change=='error':r[0]['error']='OOM'
    if change=='mismatch':r[0]['output_ids']=[9]
    if change=='duplicate':r.append(copy.deepcopy(r[0]))
    with pytest.raises(ValueError):calibrate(r,{},'d')
