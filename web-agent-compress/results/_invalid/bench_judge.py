import sys, time, json, io
sys.path[:0]=['/work/src','/work/scripts']
import numpy as np
from wac.input import overlap as O
cfg=json.load(open('/work/results/mm_mind2web_dev_vpdom/generic_current/qwen3vl_8b/run0/run_config.json'))
jp=cfg['judge_params']; jp.pop('max_area_per_char',None)
p=O.JudgeParams(**jp)
rng=np.random.default_rng(0); img=rng.integers(0,255,(720,1280,3),dtype=np.uint8)
els=[O.Element(str(i),'div',(rng.uniform(0,1200),rng.uniform(0,700),rng.uniform(10,400),rng.uniform(10,300)),'x'*int(rng.integers(0,60)),is_text_leaf=bool(i%2),text_in_dom=True) for i in range(250)]
O.judge(img,els,22,40,p); t=time.perf_counter()
for _ in range(10): O.judge(img,els,22,40,p)
print('judge ms', (time.perf_counter()-t)*100)
import cProfile, pstats
cProfile.run('for _ in range(5): O.judge(img,els,22,40,p)', '/tmp/prof')
pstats.Stats('/tmp/prof').sort_stats('tottime').print_stats(8)
