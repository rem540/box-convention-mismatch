# -*- coding: utf-8 -*-
"""Build YOLO dataset for KolektorSDD2 with two box conventions:
  tight = mask bbox (connected components of the GT mask)
  loose = each tight box expanded x1.25 around its centre (clip to image)
Val/test always uses the TIGHT labels (standard GT) for both variants.
Run on A100: python build_kolektor_yolo.py
"""
import os, glob, json
from pathlib import Path
import numpy as np
import cv2

SRC = Path('/home/user/ZHAO/datasets/KolektorSDD2/extracted')
OUT = Path('/home/user/ZHAO/kolektor_yolo')


def boxes_from_mask(path, inflate=1.0):
    m = (cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
    H, W = m.shape
    n, lab = cv2.connectedComponents(m, connectivity=8)
    out = []
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        if len(ys) < 4:      # ignore specks
            continue
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        if inflate != 1.0:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            w, h = (x1 - x0) * inflate, (y1 - y0) * inflate
            x0, x1 = max(0, cx - w / 2), min(W, cx + w / 2)
            y0, y1 = max(0, cy - h / 2), min(H, cy + h / 2)
        out.append((x0 / W, y0 / H, x1 / W, y1 / H))
    return out, (W, H), len(out)


def write_split(split, variant, inflate):
    img_dir = OUT / variant / 'images' / split
    lab_dir = OUT / variant / 'labels' / split
    img_dir.mkdir(parents=True, exist_ok=True); lab_dir.mkdir(parents=True, exist_ok=True)
    stats = dict(images=0, with_gt=0, boxes=0, empty=0)
    for p in sorted(glob.glob(str(SRC / split / '*.png'))):
        name = os.path.basename(p)
        if name.endswith('_GT.png'):
            continue
        stem = name[:-4]
        dst_img = img_dir / name
        if not dst_img.exists():
            os.symlink(p, dst_img)
        gt = SRC / split / f'{stem}_GT.png'
        lines = []
        if gt.exists():
            bs, (W, H), n = boxes_from_mask(gt, inflate)
            for b in bs:
                lines.append('0 %.6f %.6f %.6f %.6f' % ((b[0]+b[2])/2, (b[1]+b[3])/2, b[2]-b[0], b[3]-b[1]))
            stats['with_gt'] += 1; stats['boxes'] += len(lines)
        if not lines:
            stats['empty'] += 1
        (lab_dir / f'{stem}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''))
        stats['images'] += 1
    return stats


def main():
    allstats = {}
    for split, variant, inflate in [('train', 'tight', 1.0), ('train', 'loose', 1.25),
                                    ('test', 'val', 1.0)]:
        st = write_split(split, variant, inflate)
        allstats[f'{variant}/{split}'] = st
        print(variant, split, st, flush=True)
    for variant in ('tight', 'loose'):
        y = OUT / f'{variant}.yaml'
        y.write_text(
            f'path: {OUT / variant}\ntrain: images/train\nval: {OUT}/val/images\n'
            f'names:/n  0: defect\n')
    json.dump(allstats, open(OUT / 'dataset_stats.json', 'w'), indent=1)
    print('WROTE', OUT)


if __name__ == '__main__':
    main()
