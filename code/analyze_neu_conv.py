# -*- coding: utf-8 -*-
"""NEU-DET box-convention 3x3 summary from neu_conv/eval_all.json.
Rows = training convention (tight x1.00, l110 x1.10, l125 x1.25);
Cols = evaluation GT (gt100, gt110, gt125). Reports seed mean +/- sd (ddof=1).
"""
import json, statistics as st
from pathlib import Path

D = Path(__file__).parent
ev = json.load(open(D / 'neu_conv' / 'eval_all.json'))
variants = ['tight', 'l110', 'l125']
gts = ['gt100', 'gt110', 'gt125']
metrics = ['map50', 'map5095']

runs = {}
for v in variants:
    for s in (0, 1):
        runs[f'{v}_s{s}'] = ev[f'{v}_s{s}']

mat = {}
for v in variants:
    mat[v] = {}
    for g in gts:
        cell = {}
        for m in metrics:
            vals = [ev[f'{v}_s{s}'][g][m] for s in (0, 1)]
            cell[m] = dict(mean=round(st.mean(vals), 4),
                           sd=round(st.stdev(vals), 4),
                           vals=vals)
        mat[v][g] = cell

mismatch = {}
for v in variants:
    for g in gts:
        if g == gts[variants.index(v)]:
            continue
        row = {}
        for m in metrics:
            base = mat[v][gts[variants.index(v)]][m]['mean']
            cur = mat[v][g][m]['mean']
            row[m] = dict(delta=round(cur - base, 4),
                          rel_pct=round((cur - base) / base * 100, 1))
        mismatch[f'{v}_at_{g}'] = row

opt = {}
for v in variants:
    m5095 = {g: mat[v][g]['map5095']['mean'] for g in gts}
    m50 = {g: mat[v][g]['map50']['mean'] for g in gts}
    opt[v] = dict(
        best_gt_map5095=max(m5095, key=m5095.get),
        diagonal_is_best_map5095=(max(m5095, key=m5095.get) == gts[variants.index(v)]),
        best_gt_map50=max(m50, key=m50.get),
        diagonal_is_best_map50=(max(m50, key=m50.get) == gts[variants.index(v)]),
    )

def diff(a, b, g, m):
    return round(mat[a][g][m]['mean'] - mat[b][g][m]['mean'], 4)

ranking = {
    'gt100_l125_minus_tight': {m: diff('l125', 'tight', 'gt100', m) for m in metrics},
    'gt125_l125_minus_tight': {m: diff('l125', 'tight', 'gt125', m) for m in metrics},
    'gt110_l110_minus_tight': {m: diff('l110', 'tight', 'gt110', m) for m in metrics},
}

raw = {k: {g: {m: v[g][m] for m in metrics} for g in gts} for k, v in runs.items()}

out = dict(
    source='neu_conv/eval_all.json',
    note='YOLOv8n, imgsz 640, 100 epochs, seeds 0/1; rows=training convention, cols=evaluation GT; mean +/- sd (ddof=1, n=2)',
    matrix={v: {g: {m: mat[v][g][m]['mean'] for m in metrics} for g in gts} for v in variants},
    matrix_sd={v: {g: {m: mat[v][g][m]['sd'] for m in metrics} for g in gts} for v in variants},
    matrix_pm={v: {g: {m: '%.4f\u00b1%.4f' % (mat[v][g][m]['mean'], mat[v][g][m]['sd']) for m in metrics} for g in gts} for v in variants},
    per_run_values=mat,
    diagonal_optimality=opt,
    mismatch_vs_diagonal=mismatch,
    ranking_comparison=ranking,
    raw=raw,
)
json.dump(out, open(D / 'neu_conv_summary.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print(json.dumps({k: out[k] for k in ('matrix_pm', 'diagonal_optimality', 'mismatch_vs_diagonal', 'ranking_comparison')}, indent=1, ensure_ascii=False))
