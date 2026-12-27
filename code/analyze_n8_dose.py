# -*- coding: utf-8 -*-
"""N8 dose-response summary: group trained runs by box convention
(tight=x1.00, t110=x1.10, loose=x1.25, t150=x1.50) and summarise
mAP50 / mAP50-95 (mean ± sd, ddof=1) on each eval GT (gt100/110/125/150).

Reads cross_eval_all.json + runs_clean/*/results.csv, updates n8_summary.json
(adds "dose_response") and writes n8_dose_summary.json.
"""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CE = json.loads((ROOT / 'cross_eval_all.json').read_text())

GROUPS = {
    'tight_x1.00': ['tight_s0', 'tight_s1', 'tight_s2', 'tight_s3'],
    't110_x1.10': ['t110_s0', 't110_s1'],
    'loose_x1.25': ['loose_s0', 'loose_s1', 'loose_s2', 'loose_s3'],
    't150_x1.50': ['t150_s0', 't150_s1'],
}
GTS = ['gt100', 'gt110', 'gt125', 'gt150']
MATCH = {'tight_x1.00': 'gt100', 't110_x1.10': 'gt110',
         'loose_x1.25': 'gt125', 't150_x1.50': 'gt150'}


def mean_sd(vals):
    n = len(vals)
    m = sum(vals) / n
    if n < 2:
        return m, None
    var = sum((v - m) ** 2 for v in vals) / (n - 1)
    return m, math.sqrt(var)


def r4(x):
    return None if x is None else round(x, 4)


models = {}
for g, names in GROUPS.items():
    for n in names:
        r = json.loads((ROOT / 'results_clean' / f'{n}.json').read_text())
        csvp = ROOT / 'runs_clean' / n / 'results.csv'
        peak = {}
        if csvp.exists():
            rows = list(csv.DictReader(open(csvp, encoding='utf-8')))
            k50 = [k for k in rows[0] if k.strip() == 'metrics/mAP50(B)'][0]
            k95 = [k for k in rows[0] if k.strip() == 'metrics/mAP50-95(B)'][0]
            v50 = [float(x[k50]) for x in rows]
            v95 = [float(x[k95]) for x in rows]
            peak = dict(n_epochs=len(rows),
                        best_epoch_map50=1 + max(range(len(v50)), key=v50.__getitem__),
                        best_csv_map50=round(max(v50), 4),
                        best_epoch_map5095=1 + max(range(len(v95)), key=v95.__getitem__),
                        best_csv_map5095=round(max(v95), 4))
        models[n] = dict(group=g, seed=r['seed'], results_clean=r, csv_peak=peak)

table = {}
for g, names in GROUPS.items():
    table[g] = {'n_seeds': len(names), 'matched_gt': MATCH[g], 'runs': names, 'by_gt': {}}
    for gt in GTS:
        cell = {}
        for metric in ('map50', 'map5095'):
            vals = [CE[n][gt][metric] for n in names]
            m, sd = mean_sd(vals)
            cell[metric] = dict(per_seed=[round(v, 4) for v in vals],
                                mean=round(m, 4), sd=r4(sd))
        cell['precision_mean'] = round(mean_sd([CE[n][gt]['precision'] for n in names])[0], 4)
        cell['recall_mean'] = round(mean_sd([CE[n][gt]['recall'] for n in names])[0], 4)
        table[g]['by_gt'][gt] = cell

diag = {}
for g in GROUPS:
    gt = MATCH[g]
    diag[g] = dict(gt=gt,
                   map50=table[g]['by_gt'][gt]['map50'],
                   map5095=table[g]['by_gt'][gt]['map5095'])

out = dict(groups=GROUPS, gts=GTS, match=MATCH, table=table,
           matched_diagonal=diag, models=models)

(ROOT / 'n8_dose_summary.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))

# merge into n8_summary.json
sp = ROOT / 'n8_summary.json'
summ = json.loads(sp.read_text())
summ['dose_response'] = dict(groups=GROUPS, gts=GTS, match=MATCH,
                             table=table, matched_diagonal=diag)
summ['new_runs_clean'] = {n: models[n] for n in
                          ['tight_s2', 'tight_s3', 't110_s0', 't110_s1',
                           'loose_s2', 'loose_s3', 't150_s0', 't150_s1']}
sp.write_text(json.dumps(summ, indent=1, ensure_ascii=False))

# print matrix
print('group        ' + ''.join(f'{gt:>18s}' for gt in GTS))
for g in GROUPS:
    line = f'{g:12s} '
    for gt in GTS:
        c = table[g]['by_gt'][gt]
        line += f" {c['map50']['mean']:.4f}±{c['map50']['sd']:.4f} /{c['map5095']['mean']:.4f}±{c['map5095']['sd']:.4f}"
    print(line)
print()
for g in GROUPS:
    d = diag[g]
    print(g, 'at', d['gt'], 'mAP50', d['map50']['mean'], '+/-', d['map50']['sd'],
          'mAP50-95', d['map5095']['mean'], '+/-', d['map5095']['sd'])
