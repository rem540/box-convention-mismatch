# Box convention mismatch: how annotation tightness changes reported mAP in defect detection

> **Draft v2 (2026-12-27)** — target venue: *Journal of Electronic Imaging* (SPIE; SCIE, 中科院 4 区, IF 1.0, subscription/free). Changes v1→v2: two arithmetic corrections (+62% not +38%; 12% not 15%), citations added ([5]–[11]), claims softened, data statement updated. Status: not submitted.
> Evidence base: KolektorSDD2 12 training runs × 4 evaluation-GT conventions (`n8_dose_summary.json`, `cross_eval_all.json`); NEU-DET replication 6 runs × 3 conventions × 3 evaluation GT (`neu_conv/eval_all.json`, `neu_conv_summary.json`; Section 4.4 filled 2026-12-27 17:10). Source records: `../N8_KolektorSDD2_2026-12-27/README_结果.md` §7–§8.

---

## Abstract

Detection papers quote mAP as if it were a property of the detector and the dataset. In defect detection the ground-truth boxes are themselves a convention: tight mask-derived boxes and looser hand-drawn boxes both occur across KolektorSDD2, BTAD, NEU-DET and MVTec AD 2. We measure what this convention is worth. On KolektorSDD2 we train YOLOv8n under four box conventions (the mask-derived tight box, ×1.00, and boxes inflated by ×1.10, ×1.25 and ×1.50) in 12 runs, and evaluate every model against all four GT conventions (48 evaluations). With the training and evaluation conventions matched, mAP@0.5:0.95 is the highest for every convention; a ×1.25 mismatch on a tight-trained model costs 9.3 points of mAP@0.5 (−13%) and 48% of mAP@0.5:0.95 (0.354→0.182), and ×1.50 costs 90% (0.354→0.036). Scored on matched looser GT, the ×1.25-trained model reaches 0.670/0.324 against 0.610/0.182 for the tight model, so loose-trained models are not worse. A mild inflation (×1.10) is the most robust convention across mismatches. A six-run replication on NEU-DET (six classes, 200 × 200 px) reproduces the pattern: the diagonal is best on mAP@0.5:0.95 in every training row (6/6 runs), a ×1.25 mismatch costs 37–42% of mAP@0.5:0.95, and the ×1.25 versus ×1.00 ranking reverses with the evaluation GT. Box tightness is therefore a hidden variable in defect-detection benchmarks: comparisons should align conventions or report both, and every mAP should state its annotation convention.

**Keywords:** defect detection, mAP, annotation convention, box tightness, evaluation protocol, KolektorSDD2

---

## 1 Introduction

Bounding-box mean average precision (mAP) is the standard currency of object-detection papers, and it is compared across papers, datasets and backbone generations as if it measured the detector alone. In defect detection the ground truth has a second dimension that is rarely reported: what a box is. Some benchmarks release pixel-level masks and derive boxes as the axis-aligned bounding box of the mask; others release boxes drawn directly by annotators, which tend to be looser than the object they enclose. The gap is large. Measuring the mask-to-box ratio on three public defect datasets gives a median ratio of 0.621 on KolektorSDD2, 0.322 on BTAD (0.102 for its thin class 01) and 1.0 by definition on NEU-DET, whose labels are boxes (unpublished audit; `gt_audit.json`).

IoU thresholds might be expected to absorb a modest box offset. Three questions follow: how much of a reported mAP a convention shift can produce; how that compares with the one to four points that module papers claim; and whether the training convention interacts with it, because a detector trained on loose boxes learns a loose convention and is scored against whatever GT the benchmark supplies.

We run a controlled experiment. We hold the dataset (KolektorSDD2) and the model (YOLOv8n, 640 px, 100 epochs) fixed, and vary only the annotation convention: the tight mask-derived box (×1.00) and the same box inflated about its centre by ×1.10, ×1.25 and ×1.50. We train 12 runs in total (4, 2, 4 and 2 seeds) and evaluate each against all four GT conventions. We then apply the same measurement to a second dataset, NEU-DET (200 × 200 px, six classes, labels supplied as boxes), with the same model and three training conventions × two seeds, to check that the effect is not specific to one dataset.

The diagonal wins every row. In every training convention the matched evaluation GT gives the highest mAP@0.5:0.95. Moving the GT away from the training convention lowers mAP@0.5:0.95 by up to 90% (tight-trained model, ×1.50 GT) and 64% in the opposite direction (×1.50-trained model, tight GT). At the same time, the "tight vs loose" ranking of models flips with the evaluation convention: scored against tight GT the ×1.25 model looks 12% worse than the tight model on mAP@0.5; scored against ×1.25 GT it looks 6 points (10% relative) better on mAP@0.5 and 78% better on mAP@0.5:0.95. The NEU-DET replication preserves the pattern: the matched GT gives the highest mAP@0.5:0.95 in all three training conventions (and in all six runs), a ×1.25 mismatch costs 37–42% of mAP@0.5:0.95, and the ×1.25 model is 10% worse than the tight model on mAP@0.5 against tight GT but 5% better against ×1.25 GT.

Our contributions are: (i) a cross-convention matrix on KolektorSDD2 and its replication on NEU-DET that separate the training and evaluation effects and show that the diagonal is optimum for every convention; (ii) a quantification of convention mismatch penalties (up to 90% of mAP@0.5:0.95) of the same order as the multi-point gains that modules are claimed to deliver; (iii) the finding that a light inflation (×1.10) is the most mismatch-tolerant training convention, whereas ×1.50 destabilises training; and (iv) a direct recommendation for how to report and compare detection numbers across annotation conventions.

---

## 2 Background and related work

**Defect-detection benchmarks and their annotations.** KolektorSDD2 [5] provides 2,333 training and 1,004 test images with pixel masks, 246 and 110 of them defective. BTAD [6] has three classes with masks for defects. NEU-DET [7] supplies box labels for six surface-defect classes at 200 × 200 px. MVTec AD 2 [8] provides pixel masks and a public/private test split with illumination shifts (following MVTec AD [9]). The three conventions (pixel mask, tight mask-bbox, loose manual box) are not interchangeable, and most papers state only "we use the provided annotations".

**Evaluation practice in defect detection.** mAP@0.5 and mAP@0.5:0.95 are the standard summaries, and the detection literature has long shown that scores are not directly comparable across protocols: error diagnoses separate localisation from ranking and duplication errors [4], and classic evaluation studies document how annotation style and matching rules shift reported numbers [10,11]. For classification metrics, prior work documents how pooling across classes and imbalanced base rates inflates aggregate numbers; for detection, similar pooling and protocol issues are known but the annotation convention itself has not, to our knowledge, been isolated as a controlled variable.

**The present question.** We do not propose a new detector. We ask how much of a reported mAP can be produced by the box convention alone when training and evaluation conventions agree or disagree, and what that implies for reading and reporting numbers.

---

## 3. Data and protocol

**Dataset.** KolektorSDD2 (all 3,337 images; 1,004 test images with 110 defective, 119 boxes). Boxes are the connected components of the GT masks (ignored if fewer than 4 px), either as-is (×1.00) or inflated about each centre by a factor f ∈ {1.10, 1.25, 1.50}, clipped to the image. GT sets at each f are built once from the same masks, so the images are identical across conventions and only the boxes change.

**Training.** YOLOv8n (`yolov8n.pt` initialisation), 640 px, batch 16, 100 epochs, deterministic, single A100 GPU per run. Twelve runs: tight ×1.00 with seeds 0–3, ×1.10 with seeds 0–1, ×1.25 with seeds 0–3, ×1.50 with seeds 0–1. Model selection uses validation on the tight GT for all runs, mirroring the usual practice of a single fixed validation set; evaluation uses the test split.

**Evaluation.** Each trained model is evaluated with its best validation checkpoint on the four test GT conventions (×1.00, ×1.10, ×1.25, ×1.50): 12 models × 4 GT = 48 evaluations. We report mAP@0.5 and mAP@0.5:0.95, seed mean ± s.d. Every number is recomputed from saved prediction and GT files; scripts and JSON outputs accompany the draft (`n8_cross_eval_all.py`, `analyze_n8_dose.py`).

---

## 4. Results

### 4.1 The cross-convention matrix

Table 1 gives mAP@0.5 / mAP@0.5:0.95 for every (training convention, evaluation GT) cell; Figure 1 shows the same two matrices as heat maps, with the matched diagonal outlined.

**Table 1. Cross-convention matrix on KolektorSDD2 (test split; seed mean ± s.d.; bold = training and evaluation conventions match).**

| Training convention (seeds) | GT ×1.00 | GT ×1.10 | GT ×1.25 | GT ×1.50 |
|---|---|---|---|---|
| tight ×1.00 (n=4) | **0.703 ± 0.058 / 0.354 ± 0.032** | 0.705 ± 0.061 / 0.309 ± 0.035 | 0.610 ± 0.074 / 0.182 ± 0.028 | 0.217 ± 0.023 / 0.036 ± 0.006 |
| ×1.10 (n=2) | 0.705 ± 0.006 / 0.311 ± 0.026 | **0.719 ± 0.016 / 0.349 ± 0.017** | 0.688 ± 0.033 / 0.276 ± 0.011 | 0.467 ± 0.033 / 0.104 ± 0.001 |
| ×1.25 (n=4) | 0.619 ± 0.012 / 0.211 ± 0.016 | 0.679 ± 0.014 / 0.294 ± 0.011 | **0.670 ± 0.021 / 0.324 ± 0.026** | 0.539 ± 0.050 / 0.183 ± 0.031 |
| ×1.50 (n=2) | 0.319 ± 0.031 / 0.080 ± 0.006 | 0.422 ± 0.078 / 0.128 ± 0.021 | 0.538 ± 0.190 / 0.204 ± 0.072 | **0.495 ± 0.199 / 0.223 ± 0.109** |

Three facts stand out. First, **the diagonal is optimal for mAP@0.5:0.95 in every row**, and for mAP@0.5 in three of four rows (the tight row is flat between ×1.00 and ×1.10, difference 0.0016, inside one s.d.). A model's predictions carry an explicit box scale learned from the training labels, and the metric rewards matching it.

Second, **mismatch penalties reach 90% and are asymmetric**. For the tight-trained model, moving the evaluation GT to ×1.25 lowers mAP@0.5 from 0.703 to 0.610 (−13%) and mAP@0.5:0.95 from 0.354 to 0.182 (−49%); at ×1.50 it collapses to 0.217 / 0.036 (−69% / −90%). In the opposite direction, the ×1.50-trained model scored on tight GT reaches only 0.319 / 0.080 (−36% / −64% against its own diagonal). These are not small perturbations; a single convention difference between two papers can produce differences of ten mAP@0.5 points and more than fifteen mAP@0.5:0.95 points.

Third, **the "loose vs tight" ranking reverses with the evaluation convention**. Scored on tight GT, the ×1.25 model (0.619 / 0.211) looks 12% worse than the tight model (0.703 / 0.354) on mAP@0.5 and 40% worse on mAP@0.5:0.95. Scored on ×1.25 GT, the same model (0.670 / 0.324) is 6.0 points (10% relative) better on mAP@0.5 and 78% better on mAP@0.5:0.95 than the tight model at the same GT (0.610 / 0.182). A comparison statement about "loose annotations hurt the detector" would therefore be an artefact of which GT was used.

### 4.2 The most robust training convention

The ×1.10 row is the most tolerant to mismatch. Its diagonal is 0.719 / 0.349 (the highest mean mAP@0.5 in the table, mAP@0.5:0.95 within 0.005 of the tight model, well inside one s.d.), while moving the GT two steps away to ×1.50 still leaves 0.467 / 0.104, against 0.217 / 0.036 for the tight model at the same GT. For the tight model, ×1.10 costs almost nothing and gains a factor of two in mAP@0.5:0.95 under mismatch.

At the other extreme, ×1.50 is unstable: the two seeds give 0.636 and 0.354 on their own diagonal, a spread of 0.282 mAP@0.5. Over-loose boxes let negative image content erode the positive box and make training depend on the seed; it is not a recommendation, but it does show that the convention acts like a regulariser whose strength can be too much.

### 4.3 Seeds and variance

Seed count changes the headline numbers of the tight convention. With two seeds (0, 1) it averages 0.737 ± 0.027 / 0.367 ± 0.031 on tight GT; adding seeds 2 and 3, one of which reaches only 0.621 / 0.315, lowers it to 0.703 ± 0.058 / 0.354 ± 0.032. The loose convention is far more stable across seeds (s.d. 0.012–0.021 in mAP@0.5). Any single-seed convention comparison at the 1–2-point level is inside this spread, and we use four seeds for the tight and ×1.25 conventions accordingly.

### 4.4 Second dataset: NEU-DET

NEU-DET supplies 1,800 images of 200 × 200 px in six surface-defect classes (crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches) with box labels rather than masks. We use the standard split (1,080 train / 360 val / 360 test; 836 test boxes) and apply the same three training conventions (tight ×1.00, ×1.10 and ×1.25; two seeds each, six runs, identical hyperparameters) with evaluation GT sets at the same three factors. Inputs are resized to 640 px and best checkpoints are selected on the tight validation set, as on KolektorSDD2.

**Table 2. Cross-convention matrix on NEU-DET (test split; seed mean ± s.d., n=2; bold = training and evaluation conventions match).**

| Training convention (seeds) | GT ×1.00 | GT ×1.10 | GT ×1.25 |
|---|---|---|---|
| tight ×1.00 (n=2) | **0.746 ± 0.003 / 0.429 ± 0.003** | 0.752 ± 0.0004 / 0.396 ± 0.005 | 0.716 ± 0.008 / 0.269 ± 0.005 |
| ×1.10 (n=2) | 0.732 ± 0.003 / 0.369 ± 0.001 | **0.752 ± 0.004 / 0.447 ± 0.003** | 0.757 ± 0.017 / 0.378 ± 0.009 |
| ×1.25 (n=2) | 0.669 ± 0.008 / 0.253 ± 0.008 | 0.729 ± 0.020 / 0.363 ± 0.003 | **0.755 ± 0.014 / 0.436 ± 0.029** |

The replication reproduces the four main findings. First, the matched diagonal is the best cell on mAP@0.5:0.95 in every row, and in all six individual runs: the tight model drops from 0.429 at ×1.00 GT to 0.396 at ×1.10 (−8%) and 0.269 at ×1.25 (−37%), and the ×1.25 model drops from 0.436 at ×1.25 GT to 0.363 at ×1.10 (−17%) and 0.253 at ×1.00 (−42%). Second, mAP@0.5 is flatter, as on KolektorSDD2: the tight row peaks at ×1.10 (0.752 versus 0.746, +0.8%) and the ×1.10 row at ×1.25 (0.757 versus 0.752, within one s.d.), so only the ×1.25 row is maximised on its diagonal for mAP@0.5. Third, the mismatch penalty is of the same order as on KolektorSDD2: 37–42% of mAP@0.5:0.95 for a one-step mismatch against 48% there, while mAP@0.5 drops by at most 11% (−11% for the ×1.25 model on ×1.00 GT). Fourth, the ranking between the ×1.25 and tight models reverses with the evaluation GT (Figure 2): on ×1.00 GT the ×1.25 model trails the tight model by 0.077 mAP@0.5 and 0.176 mAP@0.5:0.95 (−10% / −41%), whereas on ×1.25 GT it leads by 0.040 and 0.167 (+5% / +62%), in both seeds. The ×1.10 convention is again the most tolerant: its diagonal (0.752 / 0.447) carries the highest mAP@0.5:0.95 in the table, and under a ×1.25 GT it retains 0.757 / 0.378, above the tight model's 0.716 / 0.269 at the same GT.

---

## 5 Discussion

**What the numbers mean.** mAP is not observer-independent when the annotated objects are thin and elongated. A tight mask-derived box and a box inflated by 25% differ by roughly the IoU that separates a hit from a miss under a 0.5 threshold, and the matching rule converts that geometric difference directly into lost true positives. The cross-convention matrix shows the cost appears in every row and column: every training convention is best served by its own GT, and mis-paired conventions lose up to 90% of mAP@0.5:0.95.

**Why "loose hurts" conclusions need care.** Many defect papers compare a detector trained/served on one dataset split against numbers borrowed from another paper; the GT conventions then implicitly differ. Our reversal result (the loose-trained model is worse on tight GT and better on loose GT) suggests that any conclusion of the form "method A's boxes are better" should state the GT convention on which it was evaluated. It also means that a detector trained with loose boxes is not worse; it is differently calibrated.

**A practical convention.** If a benchmark must be scored on tight GT (the mask-derived default), training on slightly inflated boxes (+10%) is cheap: it matches the diagonal, tolerates mismatches and has low seed variance in our runs. Reporting both the training and evaluation conventions in the caption of every table would remove most ambiguity at no cost. Where two datasets must be compared, their GT tightness should be aligned first (as we did by re-deriving boxes from masks at a fixed inflation).

**Limitations.** One model family (YOLOv8n), one resolution (640), 100 epochs, and one main dataset with a small number of defect images (246 training, 110 test; 119 boxes). The ×1.10 and ×1.50 conventions have two seeds each, so their means carry wider uncertainty than the four-seed rows; the ×1.50 instability is the main manifestation. The NEU-DET replication (§4.4) confirms the direction of the effect on a different dataset, image size and label source, but it has only two seeds, a smaller test split (360 images, 836 boxes), 200 × 200 px inputs, box labels that already fix a convention (the three GT sets are rescaled copies of the released boxes, not an independent measure of tightness) and no ×1.50 level, so the extreme end of the mismatch axis is untested there. Inference settings follow Ultralytics defaults and the effect of other IoU conventions (e.g., rotated boxes, polygon masks) is not measured here.

---

## 6 Conclusion

Box tightness is a hidden variable in defect-detection benchmarks. In a 12-run, 48-evaluation controlled study on KolektorSDD2, the training–evaluation convention match is what maximises mAP for every convention, and mismatching them costs up to 90% of mAP@0.5:0.95. The same model pair reverses its ranking when the evaluation GT changes, so "loose annotation hurts" is not a detector property. A six-run replication on NEU-DET reproduces the diagonal optimum, the 37–42% mAP@0.5:0.95 mismatch penalty and the ranking reversal between tight- and loose-trained models. Align or report the convention, keep the diagonal matched, and if a single training convention must be chosen, a +10% inflation is the safest compromise.

---

## Figures

**Figure 1.** Cross-convention matrix on KolektorSDD2 (test split): (a) mAP@0.5, (b) mAP@0.5:0.95; rows are the training convention, columns the evaluation GT, each cell is the seed mean over 4, 2, 4 and 2 runs; the red outline marks the matched diagonal. Source: `figures/Fig1_matrix.pdf`.

**Figure 2.** Ranking reversal on NEU-DET (test split, n=2 seeds): the tight-trained (×1.00) and loose-trained (×1.25) models scored against tight GT and ×1.25 GT, for (a) mAP@0.5 and (b) mAP@0.5:0.95. Whichever model looks better depends on the evaluation GT. Source: `figures/Fig2_ranking.pdf`.

## Disclosures

The author declares that there are no financial interests, commercial affiliations, or other potential conflicts of interest that could have influenced the objectivity of this research or the writing of this paper. AI tools were used to assist with writing and debugging the analysis code, with checking statistics, and with language editing. The author designed the research, verified all data and results, and takes full responsibility for the content.

## Data and code availability

KolektorSDD2 and NEU-DET are public. The scripts that generate the derived label files, and the 48 + 18 evaluation JSONs, are in the project repository (https://github.com/rem540/box-convention-mismatch); the derived label files and the 18 trained checkpoints are available from the corresponding author.

## Funding

This research received no external funding.

## References

[1] G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLOv8," software (2023). https://github.com/ultralytics/ultralytics

[2] M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn, and A. Zisserman, "The PASCAL Visual Object Classes (VOC) challenge," *International Journal of Computer Vision* 88(2), 303–338 (2010).

[3] T.-Y. Lin et al., "Microsoft COCO: common objects in context," in *Proc. ECCV*, 740–755 (2014).

[4] D. Bolya, S. Foley, J. Hays, and J. Hoffman, "TIDE: a general toolbox for identifying object detection errors," in *Proc. ECCV*, 468–483 (2020).

[5] J. Božič, D. Tabernik, and D. Skočaj, "Mixed supervision for surface-defect detection: from weakly to fully supervised learning," *Computers in Industry* 129, 103459 (2021). https://doi.org/10.1016/j.compind.2021.103459

[6] P. Mishra, R. Verk, D. Fornasier, C. Piciarelli, and G. L. Foresti, "VT-ADL: a vision transformer network for image anomaly detection and localization," in *Proc. IEEE 30th Int. Symp. Industrial Electronics (ISIE)*, 01–06 (2021). https://doi.org/10.1109/ISIE45552.2021.9576231

[7] K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects," *Applied Surface Science* 285, 858–864 (2013). https://doi.org/10.1016/j.apsusc.2013.09.002

[8] L. Heckler-Kram, J.-H. Neudeck, U. Scheler, R. König, and C. Steger, "The MVTec AD 2 dataset: advanced scenarios for unsupervised anomaly detection," *International Journal of Computer Vision* 134(4) (2026). https://doi.org/10.1007/s11263-026-02743-0

[9] P. Bergmann, M. Fauser, D. Sattlegger, and C. Steger, "MVTec AD — a comprehensive real-world dataset for unsupervised anomaly detection," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 9584–9592 (2019). https://doi.org/10.1109/CVPR.2019.00982

[10] D. Hoiem, Y. Chodpathumwan, and Q. Dai, "Diagnosing error in object detectors," in *Proc. European Conf. Computer Vision (ECCV)*, LNCS 7574, 340–353 (2012).

[11] P. Dollár, C. Wojek, B. Schiele, and P. Perona, "Pedestrian detection: an evaluation of the state of the art," *IEEE Trans. Pattern Analysis and Machine Intelligence* 34(4), 743–761 (2012). https://doi.org/10.1109/TPAMI.2011.155
