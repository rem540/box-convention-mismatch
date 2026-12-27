# -*- coding: utf-8 -*-
"""N8 dose-response setup (2026-12-27): build extra box-tightness conventions t110/t150
(train labels at inflate 1.10 / 1.50, val labels = standard tight GT) and
cross-eval GT sets gt110 / gt125 / gt150 (test labels at the given inflate).

Run: /home/user/venv/yolo/bin/python n8_dose_setup.py
"""
import os, glob
from pathlib import Path
import numpy as np
import cv2

ROOT = Path('/home/user/ZHAO/kolektor_yolo')
SRC = Path('/home/user/ZHAO/datasets/KolektorSDD2/extracted')


def boxes_from_mask(path, inflate=1.0):
    m = (cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
    H, W = m.shape
    n, lab = cv2.connectedComponents(m, connectivity=8)
    out = []
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        if len(ys) < 4:
            continue
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        if inflate != 1.0:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            w, h = (x1 - x0) * inflate, (y1 - y0) * inflate
            x0, x1 = max(0, cx - w / 2), min(W, cx + w / 2)
            y0, y1 = max(0, cy - h / 2), min(H, cy + h / 2)
        out.append((x0 / W, y0 / H, x1 / W, y1 / H))
    return out


def write_labels(gt_path, out_txt, inflate):
    lines = []
    if gt_path.exists():
        for b in boxes_from_mask(gt_path, inflate):
            lines.append('0 %.6f %.6f %.6f %.6f' % ((b[0]+b[2])/2, (b[1]+b[3])/2, b[2]-b[0], b[3]-b[1]))
    out_txt.write_text('\n'.join(lines) + ('\n' if lines else ''))
    return len(lines)


def link_images(split, img_dir):
    img_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(glob.glob(str(SRC / split / '*.png'))):
        name = os.path.basename(p)
        if name.endswith('_GT.png'):
            continue
        d = img_dir / name
        if not d.exists():
            os.symlink(p, d)


def build_train_variant(name, inflate):
    d = ROOT / name
    link_images('train', d / 'images' / 'train')
    (d / 'labels' / 'train').mkdir(parents=True, exist_ok=True)
    nb = 0
    for p in sorted(glob.glob(str(SRC / 'train' / '*.png'))):
        base = os.path.basename(p)
        if base.endswith('_GT.png'):
            continue
        stem = base[:-4]
        nb += write_labels(SRC / 'train' / f'{stem}_GT.png', d / 'labels' / 'train' / f'{stem}.txt', inflate)
    # validation labels stay tight (standard GT)
    if not (d / 'images' / 'val').exists():
        os.symlink(ROOT / 'val' / 'images', d / 'images' / 'val')
    if not (d / 'labels' / 'val').exists():
        os.symlink(ROOT / 'val' / 'labels', d / 'labels' / 'val')
    (ROOT / f'{name}.yaml').write_text(
        f'path: {d}\ntrain: images/train\nval: images/val\nnc: 1\nnames:\n  - defect\n')
    print('train variant', name, 'inflate', inflate, 'boxes', nb, flush=True)


def build_eval_gt(name, inflate):
    d = ROOT / name
    d.mkdir(parents=True, exist_ok=True)
    if not (d / 'images').exists():
        os.symlink(ROOT / 'val' / 'images', d / 'images')
    (d / 'labels').mkdir(parents=True, exist_ok=True)
    nb = 0
    for p in sorted(glob.glob(str(SRC / 'test' / '*.png'))):
        base = os.path.basename(p)
        if base.endswith('_GT.png'):
            continue
        stem = base[:-4]
        nb += write_labels(SRC / 'test' / f'{stem}_GT.png', d / 'labels' / f'{stem}.txt', inflate)
    (ROOT / f'eval_{name}.yaml').write_text(
        f'path: {d}\nval: images\nnc: 1\nnames:\n  - defect\n')
    print('eval gt', name, 'inflate', inflate, 'boxes', nb, flush=True)


if __name__ == '__main__':
    for nm, inf in (('t110', 1.10), ('t150', 1.50)):
        build_train_variant(nm, inf)
    for nm, inf in (('gt100', 1.00), ('gt110', 1.10), ('gt125', 1.25), ('gt150', 1.50)):
        build_eval_gt(nm, inf)
    print('SETUP DONE')
