# Classical kidney segmentation in abdominal CT (KiTS23)

Segments both kidneys in abdominal CT slices with classical image processing — contrast stretching,
a bilateral filter, Canny edge detection and morphology — then describes each slice with 30 shape,
texture and grey-level features and classifies it with k-NN. No deep learning, and no Hounsfield-unit
windows or thresholds: every step works from the image's own grey levels.
**Test Dice 0.732 (median 0.894)** on patients never used for any design decision.

![Best, median and worst test slices: red = predicted, green = ground truth](results/figures/final_test_results_panel.png)

Developed during my BSc in Computer Science as my component of a team medical-imaging project. This repository contains my kidney segmentation pipeline.

## The pipeline

![Pipeline from CT slice to output, shown on a real test slice](results/figures/final_pipeline_block_diagram.png)

1. **CT slice** — the raw values of one axial slice (or an already normalised PNG).
2. **Phase 1, enhancement:** contrast stretching from the slice's own lowest to highest value onto 0–255,
   then a bilateral filter — chosen from six algorithms by PSNR and CNR.
3. **Background removal:** one global threshold separates the body from air and the scanner table;
   the body's midline and back edge anchor the kidney search zones.
4. **Phase 2, segmentation:** Canny edges; each edge piece is closed with a disk and filled, then opened —
   compared against basic global thresholding.
5. **Selection:** a rule learned from training data keeps at most one region per side, inside the usual
   kidney position and size; closing and hole filling finish the mask.
6. **Phase 3, classification:** 30 features of the mask (a feature function shared with my team) →
   k-NN predictions for *has_kidney* and *has_tumor*.

## Results

8 training patients (48 slices) and 4 test patients (24 slices), split by patient. Every setting was
chosen on training patients only; the test set was scored once, after everything was fixed.

| Split | KiTS23 cases | Slices | Folder |
|---|---|---|---|
| Training | 12, 17, 18, 20, 21, 22, 36, 38 | 48 (6 per patient) | [`sample_training_images/`](sample_training_images) |
| Test | 16, 19, 23, 37 | 24 (6 per patient) | [`sample_test_images/`](sample_test_images) |

| | Training | Test |
|---|---|---|
| **Dice**, final method (Canny) | 0.803 (median 0.900) | **0.732 (median 0.894)** |
| **IoU**, final method | 0.709 (median 0.818) | **0.648 (median 0.808)** |
| Dice, comparison method (global thresholding) | 0.643 (median 0.807) | 0.482 (median 0.523) |
| **has_kidney k-NN** (k = 7) accuracy / sensitivity / specificity / precision / F1 | 0.905 / 1.00 / 0.600 / 0.889 / 0.941 ¹ | 0.931 / 0.958 / 0.800 / 0.958 / 0.958 ² (ROC AUC 0.846) |
| **has_tumor k-NN** (k = 7) accuracy / sensitivity / specificity / precision / F1 | 0.625 / 0.368 / 0.793 / 0.538 / 0.438 ¹ | 0.750 / 0.556 / 0.867 / 0.714 / 0.625 ³ (ROC AUC 0.733) |
| Runtime | | about 0.35 s per slice (Apple-silicon Mac) |

¹ 5-fold cross-validation grouped by patient. ² has_kidney's negatives are 20 real slices without a
kidney from the same patients (15 training, 5 test), taken 20–40 mm above or below the kidneys. On the 12
where the pipeline keeps nothing, k-NN is always right; on the 8 where it keeps a false kidney region, k-NN
calls 7 "kidney". The one missed kidney is a test slice whose segmentation came out empty. ³ has_tumor =
tumour or cyst on the slice, kidney slices only;
only 9 of the 24 test slices are positive, so the test scores are noisy (cross-validated F1 is 0.44).
One patient in each split has a very large kidney tumour (cases 12 and 37) and accounts for most of the
errors; without them the mean Dice is 0.843 (training) and 0.827 (test) — see
[Limitations](#limitations-and-failure-cases). All numbers: [`results/tables/final_results_summary.csv`](results/tables/final_results_summary.csv).

## Try it straight away

All 72 slices (48 training, 24 test) with their ground-truth masks, the trained models and all results
are in the repository, so nothing has to be downloaded.

```bash
python3.14 -m venv .venv                       # Python 3.12, 3.13 or 3.14
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python demo_app.py sample_test_images        # or sample_training_images
```
(Windows: `py -3.14 -m venv .venv`, then `.venv\Scripts\python ...`.)

![Demo app on a test slice](results/figures/demo_app_screenshot.png)

The demo app shows the normalised slice, the Phase 1 output, the predicted mask and a thin-outline overlay,
with Dice, IoU and the k-NN's has_kidney and has_tumor predictions next to the ground truth, and the k-NN's
test scores. **Open slice** / **Open folder** load `.npz`
slices or the normalised PNGs; **Previous** / **Next** step through a folder. It needs Tkinter, which comes
with the python.org installers; Homebrew Python needs `brew install python-tk@3.14`, Ubuntu `sudo apt install python3-tk`.

Re-run the final evaluation on all 72 slices (works without the full dataset):
```bash
.venv/bin/python scripts/step5_evaluate_test_set.py
```

### Use it from your own code

```python
import numpy as np
from src.pipeline import segment_kidney, segment_kidney_with_details

with np.load("sample_test_images/case_00019_slice_046.npz") as f:
    raw_slice = f["hu"].astype(np.float32)        # the slice's raw values

mask = segment_kidney(raw_slice)                  # 2D bool array, True = kidney
mask = segment_kidney("sample_test_images/case_00019_slice_046.png")   # same mask from the normalised PNG
details = segment_kidney_with_details(raw_slice)  # {"mask", "normalised", "enhanced", "features", "predictions"}
details["predictions"]                            # {"has_kidney": 0/1, "has_tumor": 0/1}
```
- Input: one axial slice in standard radiology orientation (patient's front at the top, patient's right on
  the image's left) — the raw values of an `.npz` slice, one of the normalised PNGs in
  `sample_training_images/` or `sample_test_images/`, or a path to either. Both give the same mask, because
  the PNGs were saved right after the pipeline's first step (contrast stretching). **PNGs from other
  sources may be scaled differently and give different results.** Run from the project folder, or add it
  to `sys.path`.
- `segment_kidney` needs `models/kidney_zones.json`; `segment_kidney_with_details` also uses
  `models/knn_has_kidney.joblib` and `models/knn_has_tumor.joblib` (all included). For a PNG, the 30
  features are measured on its 8-bit grey levels and can differ by a few percent from the `.npz`'s.
- `.npz` slice files hold `hu` (int16 raw CT values), `kidney_mask` (uint8, KiTS labels 1+2+3), `label_map`
  (KiTS labels 0–3), `pixel_spacing` (row_mm, col_mm), `case_id` and `slice_index`.

### In the mirrored orientation

For a program that shows several pipelines on the same slice in the mirrored orientation (patient's
right on the image's right: what nibabel's `as_closest_canonical`, then `transpose(1, 0, 2)` and
`flip(axis=0)`, give), two functions do the conversion. The pipeline in between is unchanged, and
the outputs are the ones above, mirrored (checked on all 72 slices).

```python
from src.pipeline import read_slice_in_shared_orientation, run_in_shared_orientation

s = read_slice_in_shared_orientation("sample_test_images/case_00019_slice_046.npz")  # already mirrored
out = run_in_shared_orientation(s["image"], s["ground_truth"])   # every image and mask mirrored too
out["mask"]                                       # final kidney mask
out["phase1"]["bilateral"], out["spectra"]        # the six Phase 1 outputs; DFT log-magnitude spectra
out["body_before_cleanup"], out["body"]           # background removal, before and after
out["segmentation"]["canny"]["steps"]             # every Phase 2 step by name (also "global_threshold")
out["scores"]["segmentation"]["canny"]["dice"]    # PSNR, CNR, Dice, IoU - only with a ground truth
```

## Reproduce everything from raw data

```bash
.venv/bin/python scripts/run_all.py
```
This downloads KiTS23 cases 12, 16–23 and 36–38 (about 0.7 GB: CT volumes from the
[KiTS23 Hugging Face mirror](https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging),
masks from the [official kits23 repository](https://github.com/neheller/kits23)) into `data/raw/`,
then runs all six steps in under 10 minutes on a 12-core Mac. Results were identical on Python 3.12 and 3.14
(the classifier comparison, added later, has been run on 3.14).

Run the scripts in this order (`run_all.py` does it for you):

| Step | Phase | Script | What it does |
|---|---|---|---|
| 1 | Data | `scripts/step1_prepare_data.py` | 6 axial slices per patient across each kidney (skipping the outer 10%), 8/4 split by patient; for Phase 3, 20 slices without a kidney from the same patients |
| 2 | Phase 1: enhancement | `scripts/step2_compare_enhancement.py` | normalisation check; tunes and compares six enhancement algorithms (PSNR, CNR) and applies the choice rule |
| 3 | Phase 2: segmentation | `scripts/step3_compare_segmentation.py` | background removal, kidney zones; tunes and compares global thresholding and Canny (Dice, IoU) |
| 4 | Phase 3: features | `scripts/phase3_make_rows.py` | the feature table: 30 shared features per image (72 kidney slices + 20 no-kidney slices) |
| 5 | Phase 3: classification | `scripts/phase3_train_classifier.py` | nine classifiers compared (grouped cross-validation, test), k-NN models for has_kidney and has_tumor, feature importance |
| 6 | All phases: final evaluation | `scripts/step5_evaluate_test_set.py` | final evaluation, failure analysis, export of the training and test slices |

Without the download, steps 2, 3, 5 and 6 still run: they read the slices from
`sample_training_images/` and `sample_test_images/`, which are the same files that step 1 writes to
`data/slices/`. Steps 1 and 4 need the downloaded volumes (step 4 also reads the no-kidney slices that
step 1 writes to `data/no_kidney_slices/`; Phases 1 and 2 never use them).

Python 3.12, 3.13 or 3.14 on macOS, Windows or Linux. `requirements.txt` pins exact library versions so
every computer gets the same numbers — numpy, SciPy, scikit-image, OpenCV, scikit-learn, nibabel,
matplotlib, pandas and seaborn (seaborn draws the classifier-comparison plots). Python 3.11 is not
supported: numpy 2.5 and scipy 1.18 need 3.12+.

## Project structure

```
config.py                  every setting, with what it does and why it was chosen
src/
  data_loading.py          download, orientation, slice selection, patient split
  phase1_enhancement.py    contrast stretching; HE, CLAHE, bilateral, median, Gaussian low-pass, homomorphic; DFT
  phase2_segmentation.py   background removal, structuring elements, morphology, global thresholding, Canny, rule filter
  phase3_classification.py the 30 features of one image (shared orientation), k-NN predictions, Cohen's d
  shared_features.py       the shared feature function (written by a teammate, used unchanged)
  metrics.py               PSNR, CNR, edge strength, Dice, IoU
  pipeline.py              segment_kidney(), segment_kidney_with_details(); run_in_shared_orientation()
scripts/                   steps 1-3, the two Phase 3 scripts, step 5 and run_all.py
demo_app.py                desktop demo (Tkinter)
models/                    learned kidney zones; the two trained k-NN models (with their preprocessing)
results/                   every figure and table, and failure_analysis.md
sample_training_images/    the 48 training slices (.npz + normalised PNG + mask PNG) - KiTS23 data, CC BY-NC-SA 4.0
sample_test_images/        the 24 test slices, in the same format - KiTS23 data, CC BY-NC-SA 4.0
```

## Methods

**Data.** KiTS23 cases 12, 16–23 and 36–38. Ground truth = whole kidney (kidney + tumour + cyst labels),
because tumours and cysts lie inside the kidney outline. Every volume is turned to the standard radiology view.

**Phase 1 — enhancement.** Each slice is normalised by contrast stretching from its own lowest to highest
value onto 0–255 (no Hounsfield-unit window). Six algorithms are then each applied to the normalised slice
— never one after another: global histogram equalisation, CLAHE (Zuiderveld, 1994), a bilateral filter
(Tomasi & Manduchi, 1998), a median filter, a Gaussian
low-pass filter and a homomorphic filter (Oppenheim et al., 1968), the last two in the frequency domain
via the 2D DFT. Each is tuned on the training slices; smoothing filters must keep ≥ 90% of the kidney's
edge strength. The output passed on is the one with the highest contrast-to-noise ratio (CNR, kidney vs a
ring of surrounding tissue; Bushberg et al., 2012) among those with PSNR ≥ 30 dB (Huynh-Thu & Ghanbari, 2008):
the bilateral filter (range sigma 8 grey levels, spatial sigma 3 pixels; training CNR 4.08 vs 3.41 for the
normalised slice, PSNR 43.5 dB).

**Phase 2 — segmentation.** Background removal: one global threshold, found by the iterative method,
separates the body from air; the largest blob is kept and its holes filled. The kidney zones are anchored
on the body's own geometry (left–right midline, back edge, width) and learned from training masks only.
Two algorithms from two categories are compared on the Phase 1 output:
- **A: basic global thresholding** — one threshold for the whole image, iterative method — then an opening
  with a disk of radius 9 to cut the kidney away from touching organs.
- **B: Canny edge detection** (Canny, 1986; sigma 2, hysteresis thresholds 6/18). Each connected edge piece
  is closed with a disk of radius 28 (bridging the gap at the kidney's hilum) and filled, then opened with a
  disk of radius 11. The closing radius is the smallest on the plateau of training Dice.

Both are cleaned with hand-built disk structuring elements; a rule learned from training data then keeps at
most one region per side, inside the usual kidney position and size, and closing + hole filling finish the
mask. Canny won (training Dice 0.803 vs 0.643). Scored with Dice (Dice, 1945) and IoU (Jaccard, 1912).

**Phase 3 — classification.** Each slice is described by 30 features of its final mask, measured by a
feature function shared with my team: it was written by a teammate, Suhail
([github.com/suhaill7](https://github.com/suhaill7)), and is used unchanged (`src/shared_features.py`) so
that every feature column means the same thing in every team member's table. The features are 6 shape
descriptors in pixels (area, perimeter-to-area ratio, compactness, circularity, eccentricity, solidity),
20 GLCM texture values — energy, contrast, homogeneity, correlation and entropy at 0°, 45°, 90° and 135°,
32 grey levels, distance 1, counting only pixel pairs with both pixels inside the mask (Haralick et al.,
1973) — and 4 grey-level statistics (mean, variance, skewness, kurtosis). They are measured on the whole
slice stretched to 0–255 between its own 0.5th and 99.5th percentiles (no Hounsfield-unit window), with
the slice and mask mirrored left–right into the team's shared orientation; two kidneys are measured
separately and averaged, and an empty mask gives all zeros. The feature table has one row per image: the
72 kidney slices and 20 slices without a kidney (15 training, 5 test). The no-kidney slices come from the
same patients, 20 mm (or 40 mm) above or below the kidneys, so they show the liver, spleen, stomach or bowel
next to them; they go through exactly the same pipeline, so their features describe whatever the
segmentation wrongly keeps there, or are all zero when it keeps nothing.

The classification follows an example classification notebook step by step, adapted to this table:
median imputation and standardisation fitted on the training rows only, then nine classifiers with the
notebook's settings — a majority-class baseline, logistic regression, k-NN, an SVM, a decision tree, a
random forest, extra trees, Gaussian naive Bayes and histogram gradient boosting — each scored with 5-fold
cross-validation grouped by patient (Kohavi, 1995) and once on the test set. Train and test come from the
patient split, not a random split. **My classifier is k-NN with k = 7** (Cover & Hart, 1967), fixed in
advance; the other eight are a comparison, and no model is picked by its test score. Two labels:
*has_kidney* (the main target, all rows) and *has_tumor* (tumour or cyst on the slice, kidney slices only).
Features are ranked by Random Forest importance (Breiman, 2001) on has_tumor, with |Cohen's d| (Cohen,
1988) alongside.

## Key findings

- **No Hounsfield units needed for normalisation.** Stretching each slice from its own minimum to maximum
  keeps the kidney in a median of 37.5 grey levels and changes CNR by −0.1%; stretch limits from the slice's
  percentiles add grey levels but clip up to 68% of a kidney to white.
- **Enhancement that "looks better" can separate the kidney worse.** Histogram equalisation, CLAHE and the
  homomorphic filter all lowered CNR; the homomorphic filter's illumination model does not fit CT.
- **Canny needs per-piece closing.** The kidney outline is open at the hilum. Closing each edge piece on its
  own bridges that gap; closing the whole edge map at once joins every organ and fills the abdomen.
- **One global threshold does not generalise.** It works only where fat separates the kidney from the
  back muscles. In a test patient with little such fat (case 16), kidneys, muscles and spine form one blob
  and nothing is kept (test Dice 0.482 overall vs 0.732 for Canny).
- **Large tumours are the main failure.** Slices with tumour or cyst score 0.72 (training) and 0.55 (test)
  against 0.86 and 0.84 without; a kidney with a tumour of 8–9 cm has neither a kidney-sized nor a closed outline.
- **has_kidney fails where segmentation fails.** On a no-kidney slice where the pipeline keeps nothing,
  every feature is 0 and k-NN is always right. On the 8 of 20 where it keeps a false kidney region, that
  region has a kidney-like size, shape and texture, and k-NN calls 7 of them "kidney": specificity 0.60 in
  cross-validation and 0.80 on test, with sensitivity 0.96–1.00. No classifier fully fixes this (best
  cross-validated specificity 0.87, histogram gradient boosting), because the error is made in Phase 2.
- **has_tumor is hard.** On has_tumor, k-NN's cross-validated sensitivity is 0.37
  (F1 0.44); the tree-based classifiers do a little better in cross-validation (decision tree F1 0.59) but
  none is reliable. GLCM correlation is the strongest single feature (|Cohen's d| 0.73 at 135°, also the
  Random Forest's top feature); GLCM energy and entropy carry almost nothing. Full comparison:
  [`results/tables/phase3_classifier_comparison.csv`](results/tables/phase3_classifier_comparison.csv).

## Limitations and failure cases

11 of the 24 test slices score below Dice 0.85 (12 score 0.90 or more). Each failure is assigned a cause
by fixed rules and shown in [`results/failure_analysis.md`](results/failure_analysis.md), with a realistic fix:

| Cause | Test slices | What goes wrong |
|---|---|---|
| outline not closed | 6 | Canny finds only parts of the outline (large tumours, faint borders); the kidney is never filled in |
| outside the kidney zone | 3 | the kidney's region is found but rejected: joined to a neighbour, or pushed off the usual position by a tumour |
| nothing kept | 1 | an edge running round the whole abdomen is closed and filled, swallowing both kidneys |
| false kidney | 1 | a region is kept on a side with no kidney on that slice |

Wider limitations:
- **Small sample:** 12 patients and 6 slices each; 4 test patients cannot give tight error bars, and one
  patient (case 37) moves the test mean by 0.10.
- **2D only:** each slice is processed alone; neighbouring slices would help with kidney tips and large tumours.
- **Contrast-enhanced CT only,** in standard orientation. Other phases, scanners or orientations are untested.
- **PNG input** works only for PNGs scaled like the ones in `sample_training_images/` and `sample_test_images/`.
- A research and learning project — **not for clinical use.**

## Dataset

Data from the **2023 Kidney and Kidney Tumor Segmentation Challenge (KiTS23)**,
https://kits-challenge.org/kits23/:

> Heller, N., Isensee, F., Trofimova, D., et al. (2023). The KiTS21 challenge: Automatic segmentation of
> kidneys, renal tumors, and renal cysts in corticomedullary-phase CT. arXiv:2307.01984.

The KiTS23 data is licensed under
[**CC BY-NC-SA 4.0**](https://creativecommons.org/licenses/by-nc-sa/4.0/) (attribution, non-commercial,
share-alike). The `.npz` slices in `sample_training_images/` and `sample_test_images/` are extracted from
it unchanged, the PNGs are derived from them, and all stay under that licence.

## References

- Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32.
- Bushberg, J. T., Seibert, J. A., Leidholdt, E. M., & Boone, J. M. (2012). *The essential physics of medical imaging* (3rd ed.). Lippincott Williams & Wilkins.
- Canny, J. (1986). A computational approach to edge detection. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 8*(6), 679–698.
- Cohen, J. (1988). *Statistical power analysis for the behavioral sciences* (2nd ed.). Lawrence Erlbaum.
- Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory, 13*(1), 21–27.
- Dice, L. R. (1945). Measures of the amount of ecologic association between species. *Ecology, 26*(3), 297–302.
- Gonzalez, R. C., & Woods, R. E. (2018). *Digital image processing* (4th ed., US edition). Pearson.
- Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). Textural features for image classification. *IEEE Transactions on Systems, Man, and Cybernetics, SMC-3*(6), 610–621.
- Huynh-Thu, Q., & Ghanbari, M. (2008). Scope of validity of PSNR in image/video quality assessment. *Electronics Letters, 44*(13), 800–801.
- Jaccard, P. (1912). The distribution of the flora in the alpine zone. *New Phytologist, 11*(2), 37–50.
- Kohavi, R. (1995). A study of cross-validation and bootstrap for accuracy estimation and model selection. *Proceedings of IJCAI*, 1137–1145.
- Oppenheim, A. V., Schafer, R. W., & Stockham, T. G. (1968). Nonlinear filtering of multiplied and convolved signals. *Proceedings of the IEEE, 56*(8), 1264–1291.
- Tomasi, C., & Manduchi, R. (1998). Bilateral filtering for gray and color images. *Proceedings of the Sixth International Conference on Computer Vision (ICCV)*, 839–846.
- Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. In P. S. Heckbert (Ed.), *Graphics gems IV* (pp. 474–485). Academic Press.

## Licence

The code is released under the [MIT License](LICENSE). The KiTS23 data in `sample_training_images/` and
`sample_test_images/` is **not** covered by the MIT License; it remains under CC BY-NC-SA 4.0 (see [Dataset](#dataset)).
