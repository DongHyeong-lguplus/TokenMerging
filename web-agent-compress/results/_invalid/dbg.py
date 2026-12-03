import json, io, sys
sys.path[:0]=['/work/src','/work/scripts']
import numpy as np
from PIL import Image
from lxml import html as lxml_html
import m2w_pilot as P, m2w_patchdrop as R
from wac.input import overlap as O
cfg=json.load(open('/work/results/mm_mind2web_dev_vpdom/generic_current/qwen3vl_8b/run0/run_config.json'))
params=O.JudgeParams(**cfg['judge_params'])
files=P.split_files('test_task'); rows=[json.loads(l) for l in open('/work/results/mm_mind2web_dev_vpdom/generic_current/qwen3vl_8b/run0/steps.jsonl')]
want={rows[2]['action_uid']}
for row in P.iter_steps(files,{rows[2]['task_id']}):
    if row['action_uid'] not in want: continue
    pos=[json.loads(c) for c in row['pos_candidates']]; bbox=json.loads(pos[0]['attributes'])['bounding_box_rect']
    img=P.crop_image(row['screenshot']['bytes'],bbox,1280,720,'target'); fh=Image.open(io.BytesIO(row['screenshot']['bytes'])).size[1]
    x,y,w,h=(float(v) for v in bbox.split(',')); top=int(min(max(y+h/2-360,0),max(fh-720,0)))
    tree=lxml_html.fromstring(row['cleaned_html'])
    els,lines=R.viewport_elements(row,tree,top,1280,720,150)
    g=np.asarray(img).astype(float).mean(-1)
    print(row['website'], 'n_el',len(els),'lines',len(lines),'text_el',sum(O.is_text_element(e,params) for e in els), 'leaf', sum(e.is_text_leaf for e in els))
    for e in sorted(els,key=lambda e:-e.bbox[2]*e.bbox[3])[:12]:
        x,y,w,h=e.bbox; print(e.tag,e.bid,[int(v) for v in e.bbox],'desc',e.n_desc,'leaf',e.is_text_leaf,'len',len(e.text),'dom',e.text_in_dom, repr(e.text[:50]))
    for e in [e for e in els if e.is_text_leaf][:10]:
        print('  LEAF',e.tag,[int(v) for v in e.bbox], len(e.text), round(e.bbox[2]*e.bbox[3]/max(len(e.text),1)), e.text_in_dom, repr(e.text[:40]))
    img.save('/work/results/_invalid/dbg.png')
