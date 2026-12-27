# box-convention-mismatch (private)

Code, derived tables and manuscript for **论文 4** — *Box convention mismatch: how annotation tightness changes
reported mAP in defect detection* (target: Journal of Electronic Imaging).

- `code/` — evaluation matrix builder (`n8_cross_eval_all.py`), dose analysis (`analyze_n8_dose.py`),
  NEU-DET replication analysis (`analyze_neu_conv.py`), figure/tex builders
- `data/` — per-run cross-evaluation JSONs, dose summary, NEU-DET eval_all + summary
- `figures/` — Fig. 1 (cross-convention matrix) and Fig. 2 (ranking reversal)
- `manuscript/` — `manuscript_v2.md` and the JEI submission source (`paper.tex`, `cover_letter.tex`)

Datasets (KolektorSDD2, NEU-DET) are public and not redistributed. Derived label files can be regenerated
with `build_kolektor_yolo.py` / `n8_dose_setup.py` + `neu_conv_setup.py`.

Private backup — switch to public only at submission time.
