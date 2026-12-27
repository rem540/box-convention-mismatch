# -*- coding: utf-8 -*-
"""NEU-DET box-convention replication setup (N8b, 2026-12-27).

Variants: tight (identity), l110 (x1.10), l125 (x1.25). Train labels use the variant
convention; val labels are always tight (selection convention fixed, as in Kolektor run).
Eval GT sets for test: gt100 / gt110 / gt125 (test images copied once, labels per convention).
Run: /home/user/venv/yolo/bin/python neu_conv_setup.py
"""
import os, glob, shutil
from pathlib import Path

SRC = Path('/home/user/ZHAO/yolo_data/NEU-DET')
OUT = Path('/home/user/ZHAO/neu_conv')


def inflate_line(line, f):
    t = line.split()
    if len(t) < 5:
        return None
    c, cx, cy, w, h = t[0], float(t[1]), float(t[2]), float(t[3]), float(t[4])
    w2, h2 = w * f, h * f
    # keep inside frame (normalised centre stays the same, clip w/h to 2*min(c,1-c))
    cx2 = min(max(cx, w2 / 2), 1 - w2 / 2) if w2 < 1 else 0.5
    cy2 = min(max(cy, h2 / 2), 1 - h2 / 2) if h2 < 1 else 0.5
    return '%s %.6f %.6f %.6f %.6f' % (c, cx2, cy2, min(w2, 1.0), min(h2, 1.0))


def write_labels(src_dir, dst_dir, f):
    dst_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(glob.glob(str(src_dir / '*.txt'))):
        out = []
        for line in open(p):
            line = line.strip()
            if not line:
                continue
            s = inflate_line(line, f)
            if s:
                out.append(s); n += 1
        (dst_dir / os.path.basename(p)).write_text('\n'.join(out) + ('\n' if out else ''))


def copy_images(src_dir, dst_dir):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(glob.glob(str(src_dir / '*'))):
        t = dst_dir / os.path.basename(p)
        if not t.exists():
            shutil.copy2(p, t)


def make_yaml(path_yaml, root, val_split='val', train_split='train'):
    path_yaml.write_text(
        'path: %s\ntrain: images/%s\nval: images/%s\nnc: 6\nnames: [crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches]\n'
        % (root, train_split, val_split))


def main():
    variants = {'tight': 1.0, 'l110': 1.10, 'l125': 1.25}
    # eval GT dirs (test)
    for gname, f in (('gt100', 1.0), ('gt110', 1.10), ('gt125', 1.25)):
        d = OUT / gname
        copy_images(SRC / 'images/test', d / 'images')
        write_labels(SRC / 'labels/test', d / 'labels', f)
        make_yaml(OUT / f'eval_{gname}.yaml', d, 'images')
        print('eval gt', gname, flush=True)
    # training variant dirs
    for v, f in variants.items():
        d = OUT / v
        copy_images(SRC / 'images/train', d / 'images/train')
        write_labels(SRC / 'labels/train', d / 'labels/train', f)
        copy_images(SRC / 'images/val', d / 'images/val')
        write_labels(SRC / 'labels/val', d / 'labels/val', 1.0)   # selection on tight val
        make_yaml(OUT / f'neu_{v}.yaml', d, 'val')
        print('train variant', v, f, flush=True)
    print('NEU_SETUP_DONE')


if __name__ == '__main__':
    main()
