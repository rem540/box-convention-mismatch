# -*- coding: utf-8 -*-
"""Fix eval GT dirs: ultralytics resolves labels from the image path, and a symlinked
*images dir* resolved back to val/labels (so all gt sets gave identical results).
Replace each gtX/images with a real dir of per-file symlinks to the images.
"""
import os, glob
from pathlib import Path

ROOT = Path('/home/user/ZHAO/kolektor_yolo')
SRC = Path('/home/user/ZHAO/datasets/KolektorSDD2/extracted/test')
for g in ('gt100', 'gt110', 'gt125', 'gt150'):
    d = ROOT / g / 'images'
    if d.is_symlink():
        os.unlink(d)
    d.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(glob.glob(str(SRC / '*.png'))):
        b = os.path.basename(p)
        if b.endswith('_GT.png'):
            continue
        t = d / b
        if not t.exists():
            os.symlink(p, t)
        n += 1
    lab = ROOT / g / 'labels'
    print(g, 'images linked', n, 'labels', len(list(lab.glob('*.txt'))), flush=True)
print('FIX DONE')
