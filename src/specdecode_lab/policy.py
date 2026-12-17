import hashlib
import json
import math
import time

def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def bucket(length):
    if 1 <= length <= 64: return 'short'
    if 65 <= length <= 128: return 'long'
    raise ValueError('input outside frozen 1..128 range')

def fit_pool(rows, expected_sources):
    if any(r['source_id'] not in expected_sources or r['repeat'] not in (0,1) or r['method'] not in ('AR','FIXED_K4') for r in rows):raise ValueError('unexpected calibration membership')
    index = {(r['source_id'], r['repeat'], r['method']): r for r in rows}
    if len(index) != len(rows): raise ValueError('duplicate calibration row')
    for sid in expected_sources:
        for rep in (0,1):
            a, b = [index.get((sid,rep,m)) for m in ('AR','FIXED_K4')]
            if not a or not b: raise ValueError('missing calibration pair')
            for r in (a,b):
                if r.get('error') or r['output_tokens'] <= 0 or r['output_tokens']!=len(r['output_ids']) or not math.isfinite(r['seconds']) or r['seconds'] <= 0:
                    raise ValueError('invalid calibration pair')
            if a['output_ids'] != b['output_ids']: raise ValueError('calibration token mismatch')
        if index[sid,0,'AR']['output_ids'] != index[sid,1,'AR']['output_ids']:raise ValueError('cross-repeat calibration token mismatch')
        if len({index[sid,r,m]['input_tokens'] for r in (0,1) for m in ('AR','FIXED_K4')})!=1:raise ValueError('source input length changed')
    costs=[]
    for rep in (0,1,None):
        c={}
        for method in ('AR','FIXED_K4'):
            selected=[r for r in rows if r['method']==method and (rep is None or r['repeat']==rep)]
            c[method]=sum(r['seconds'] for r in selected)/sum(r['output_tokens'] for r in selected)
        costs.append(c)
    reversal=False
    for sid in expected_sources:
        differences=[index[sid,rep,'AR']['seconds']-index[sid,rep,'FIXED_K4']['seconds'] for rep in (0,1)]
        reversal |= (differences[0]>0)-(differences[0]<0) != (differences[1]>0)-(differences[1]<0)
    confident=not reversal and all(c['FIXED_K4'] <= .95*c['AR'] for c in costs)
    return {'selected':'FIXED_K4' if confident else 'AR','uncertain':not confident,'rank_reversal':bool(reversal),'costs_by_repeat_and_pooled':costs,'source_ids':sorted(expected_sources)}

def calibrate(rows, config, data_hash):
    sources=sorted({r['source_id'] for r in rows})
    if len(sources)!=4: raise ValueError('requires four calibration sources')
    start=time.perf_counter();global_policy=fit_pool(rows,sources);global_seconds=time.perf_counter()-start
    result={'schema':1,'config_hash':fingerprint(config),'data_hash':data_hash,'GLOBAL':global_policy,'BUCKET':{}}
    start=time.perf_counter()
    for name in ('short','long'):
        sub=[r for r in rows if bucket(r['input_tokens'])==name]
        s=sorted({r['source_id'] for r in sub})
        if len(s)!=2: raise ValueError('requires two sources per bucket')
        result['BUCKET'][name]=fit_pool(sub,s)
    result['fit_seconds']={'GLOBAL':global_seconds,'BUCKET':time.perf_counter()-start}
    return result

def choose(method,length,policy,config,data_hash):
    if method in ('AR','FIXED_K4','HF_DYNAMIC'): return method,False
    if method not in ('GLOBAL','BUCKET'): raise ValueError('unknown method')
    if not policy or policy.get('schema')!=1: raise ValueError('missing or invalid policy')
    if policy['config_hash'] != fingerprint(config) or policy['data_hash'] != data_hash:
        raise ValueError('stale calibration config/data fingerprint')
    entry=policy['GLOBAL'] if method=='GLOBAL' else policy['BUCKET'][bucket(length)]
    if entry['selected'] not in ('AR','FIXED_K4'): raise ValueError('invalid selected method')
    return entry['selected'],entry['uncertain']
