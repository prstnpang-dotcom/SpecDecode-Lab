import unittest,copy,json,math,subprocess,sys,tempfile
from pathlib import Path
from specdecode_lab.policy import calibrate,choose,bucket,fit_pool

def sample():
    return [dict(source_id=s,repeat=r,method=m,input_tokens=n,seconds=1.0 if m=='AR' else (.5 if n==32 else 1.6),output_tokens=4,output_ids=[1,2,3,4],error=None) for s,n in [('a',32),('b',32),('c',96),('d',96)] for r in (0,1) for m in ('AR','FIXED_K4')]

class CoreTests(unittest.TestCase):
    def test_fresh_process_reload(self):
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=root/'.cache/tmp') as directory:
            policy=Path(directory)/'policy.json';policy.write_text(json.dumps(calibrate(sample(),{'v':1},'d')))
            code="import json,sys;from specdecode_lab.policy import choose;p=json.load(open(sys.argv[1]));print(json.dumps(choose('BUCKET',32,p,{'v':1},'d')))"
            result=subprocess.run([sys.executable,'-c',code,str(policy)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr);self.assertEqual(json.loads(result.stdout),['FIXED_K4',False])
    def test_global_bucket_counterexample(self):
        p=calibrate(sample(),{'model':'frozen'},'data')
        self.assertEqual(p['GLOBAL']['selected'],'AR')
        self.assertEqual(p['BUCKET']['short']['selected'],'FIXED_K4')
        self.assertEqual(p['BUCKET']['long']['selected'],'AR')
        loaded=json.loads(json.dumps(p))
        self.assertEqual(choose('BUCKET',32,loaded,{'model':'frozen'},'data'),('FIXED_K4',False))
    def test_membership_and_duplicates(self):
        for field,value in [('repeat',2),('method','HF_DYNAMIC'),('seconds',float('nan')),('seconds',float('inf')),('seconds',0),('output_tokens',0),('output_tokens',5),('error','OOM')]:
            with self.subTest(field=field,value=value):
                r=sample();r[0][field]=value
                with self.assertRaises(ValueError):calibrate(r,{},'d')
        r=sample();r.append(copy.deepcopy(r[0]))
        with self.assertRaises(ValueError):calibrate(r,{},'d')
        with self.assertRaises(ValueError):calibrate(sample()[:-1],{},'d')
    def test_token_mismatch(self):
        r=sample();r[0]['output_ids']=[9]*4
        with self.assertRaises(ValueError):calibrate(r,{},'d')
    def test_tie_reversal(self):
        r=sample()
        for x in r:x['seconds']=1
        p=calibrate(r,{},'d');self.assertTrue(p['GLOBAL']['uncertain'])
        r[3]['seconds']=.5
        p=calibrate(r,{},'d');self.assertTrue(p['GLOBAL']['rank_reversal']);self.assertEqual(p['GLOBAL']['selected'],'AR')
    def test_config_guard(self):
        p=calibrate(sample(),{'v':1},'d')
        for config,data in [({'v':2},'d'),({'v':1},'other')]:
            with self.assertRaises(ValueError):choose('GLOBAL',32,p,config,data)
        with self.assertRaises(ValueError):choose('GLOBAL',32,None,{},'d')
    def test_boundary(self):
        self.assertEqual(bucket(64),'short');self.assertEqual(bucket(65),'long')
        for n in (0,129):
            with self.assertRaises(ValueError):bucket(n)

if __name__=='__main__':unittest.main()
