# -*- coding: utf-8 -*-
"""N8 cross-eval (all models): evaluate trained models in runs_clean/<name>
against GT boxes at inflate 1.00 / 1.10 / 1.25 / 1.50.

Usage:
  python n8_cross_eval_all.py <out_json> [model1 model2 ...]
Default models = 8 newly trained runs; writes <out_json> after every (model, gt)
so it can resume if the SSH session drops.
"""
import json
import sys
from pathlib import Path
from ultralytics import YOLO

ROOT = Path('/home/user/ZHAO/kolektor_yolo')
out_path = Path(sys.argv[1])
NEW = ['tight_s2', 'tight_s3', 't110_s0', 't110_s1',
       'loose_s2', 'loose_s3', 't150_s0', 't150_s1']
models = sys.argv[2:] if len(sys.argv) > 2 else NEW
gts = ['gt100', 'gt110', 'gt125', 'gt150']

res = {}
if out_path.exists():
    try:
        res = json.loads(out_path.read_text())
    except Exception:
        res = {}

for m in models:
    if m in res and all(g in res[m] for g in gts):
        print('skip', m, flush=True)
        continue
    w = ROOT / 'runs_clean' / m / 'weights' / 'best.pt'
    if not w.exists():
        print('missing', w, flush=True)
        continue
    mdl = YOLO(str(w))
    res[m] = {}
    for g in gts:
        v = mdl.val(data=str(ROOT / f'eval_{g}.yaml'), imgsz=640, device=0,
                    verbose=False, plots=False)
        res[m][g] = dict(map50=round(float(v.box.map50), 4),
                         map5095=round(float(v.box.map), 4),
                         precision=round(float(v.box.mp), 4),
                         recall=round(float(v.box.mr), 4))
        print(m, g, res[m][g], flush=True)
        out_path.write_text(json.dumps(res, indent=1))
print('CROSS_EVAL_ALL_DONE', flush=True)
