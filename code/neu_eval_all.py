# -*- coding: utf-8 -*-
"""Evaluate all NEU-DET convention models on gt100/gt110/gt125 -> eval_all.json.
Run on A100 after all 6 training runs finished: python neu_eval_all.py
"""
import json
from pathlib import Path
from ultralytics import YOLO

ROOT = Path('/home/user/ZHAO/neu_conv')
out = ROOT / 'eval_all.json'
res = {}
for v in ('tight', 'l110', 'l125'):
    for s in (0, 1):
        name = f'{v}_s{s}'
        w = ROOT / 'runs' / name / 'weights' / 'best.pt'
        if not w.exists():
            res[name] = dict(error='missing best.pt')
            print('MISSING', name, flush=True)
            continue
        m = YOLO(str(w))
        res[name] = dict(variant=v, seed=s)
        for g in ('gt100', 'gt110', 'gt125'):
            r = m.val(data=str(ROOT / f'eval_{g}.yaml'), imgsz=640, device=0, verbose=False, plots=False)
            res[name][g] = dict(map50=round(float(r.box.map50), 4), map5095=round(float(r.box.map), 4))
        json.dump(res, open(out, 'w'), indent=1)
        print('EVAL', name, res[name], flush=True)
print('NEU_EVAL_ALL_DONE')
