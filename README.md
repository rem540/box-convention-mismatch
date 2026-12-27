# box-convention-mismatch

Code, derived tables and manuscript for *Box convention mismatch: how annotation tightness changes reported mAP in defect detection* (submitted to the Journal of Electronic Imaging).

- `code/` - evaluation-matrix builder (`n8_cross_eval_all.py`), dose analysis (`analyze_n8_dose.py`),
  NEU-DET replication analysis (`analyze_neu_conv.py`), label/dataset setup (`n8_dose_setup.py`,
  `neu_conv_setup.py`, `build_kolektor_yolo.py`), figure and LaTeX builders
- `data/` - per-run cross-evaluation JSONs, dose summary, NEU-DET evaluation JSONs and summary
- `figures/` - Fig. 1 (cross-convention matrix) and Fig. 2 (ranking reversal)
- `manuscript/` - `manuscript_v2.md`, `paper.tex`, `paper.pdf`, `cover_letter.tex`, `cover_letter.pdf`

Datasets (KolektorSDD2, NEU-DET) are public and are not redistributed. The derived YOLO-format label files
can be regenerated from the public ground truth with `code/build_kolektor_yolo.py`, `code/n8_dose_setup.py`
and `code/neu_conv_setup.py`.
