# Classical kidney segmentation in abdominal CT (KiTS23)

Segments both kidneys in abdominal CT slices with classical image processing — contrast stretching,
a bilateral filter, Canny edge detection and morphology — then describes each slice with 19 shape,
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
6. **Phase 3, classification:** 19 features of the mask → k-NN predictions for *Kidney* and *Tumor*.

## Results

8 training patients (48 slices) and 4 test patients (24 slices), split by patient. Every setting was
chosen on training patients only; the test set was scored once, after everything was fixed.

| | Training | Test |
|---|---|---|
| **Dice**, final method (Canny) | 0.803 (median 0.900) | **0.732 (median 0.894)** |
| **IoU**, final method | 0.709 (median 0.818) | **0.648 (median 0.808)** |
| Dice, comparison method (global thresholding) | 0.643 (median 0.807) | 0.482 (median 0.523) |
| **Kidney k-NN** accuracy / sensitivity / specificity / F1 | 1.00 / 1.00 / 1.00 / 1.00 ¹ | 0.966 / 0.958 / 1.00 / 0.979 ² |
| **Tumor k-NN** accuracy / sensitivity / specificity / F1 | 0.604 / 0.167 / 0.867 / 0.240 ¹ | 0.583 / 0.375 / 0.688 / 0.375 |
| Runtime | | about 0.35 s per slice (Apple-silicon Mac) |

¹ 5-fold cross-validation grouped by patient. ² The Kidney label is trivially separated: its negatives are
all-zero feature rows standing for images without a kidney (15 in training, 5 in test); the one miss is a
test slice whose segmentation came out empty.
One patient in each split has a very large kidney tumour (cases 12 and 37) and accounts for most of the
errors; without them the mean Dice is 0.843 (training) and 0.827 (test) — see
[Limitations](#limitations-and-failure-cases). All numbers: [`results/tables/final_results_summary.csv`](results/tables/final_results_summary.csv).

## Try it straight away

The 24 test slices, the trained models and all results are in the repository, so nothing has to be downloaded.

```bash
python3.14 -m venv .venv                       # Python 3.12, 3.13 or 3.14
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python demo_app.py sample_test_images
```
(Windows: `py -3.14 -m venv .venv`, then `.venv\Scripts\python ...`.)

![Demo app on a test slice](results/figures/demo_app_screenshot.png)

The demo app shows the normalised slice, the Phase 1 output, the predicted mask and a thin-outline overlay,
with Dice, IoU and the k-NN's Kidney and Tumor predictions. **Open slice** / **Open folder** load `.npz`
slices or the normalised PNGs; **Previous** / **Next** step through a folder. It needs Tkinter, which comes
with the python.org installers; Homebrew Python needs `brew install python-tk@3.14`, Ubuntu `sudo apt install python3-tk`.

Re-run the final test evaluation (works without the full dataset, in test-only mode):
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
```
- Input: one axial slice in standard radiology orientation (patient's front at the top, patient's right on
  the image's left) — the raw values of an `.npz` slice, one of the normalised PNGs in `sample_test_images/`,
  or a path to either. Both give the same mask, because the PNGs were saved right after the pipeline's
  first step (contrast stretching). **PNGs from other sources may be scaled differently and give different
  results.** Run from the project folder, or add it to `sys.path`.
- Needs `models/kidney_zones.json`, `models/knn_kidney.joblib` and `models/knn_tumor.joblib` (included).
- `.npz` slice files hold `hu` (int16 raw CT values), `kidney_mask` (uint8, KiTS labels 1+2+3), `label_map`
  (KiTS labels 0–3), `pixel_spacing` (row_mm, col_mm), `case_id` and `slice_index`.

## Reproduce everything from raw data

```bash
.venv/bin/python scripts/run_all.py
```
This downloads KiTS23 cases 12, 16–23 and 36–38 (about 0.7 GB: CT volumes from the
[KiTS23 Hugging Face mirror](https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging),
masks from the [official kits23 repository](https://github.com/neheller/kits23)) into `data/raw/`,
then runs all five steps in under 10 minutes on a 12-core Mac. Results are identical on Python 3.12 and 3.14.

| Step | Script | What it does |
|---|---|---|
| 1 | `scripts/step1_prepare_data.py` | 6 axial slices per patient across each kidney (skipping the outer 10%), 8/4 split by patient |
| 2 | `scripts/step2_compare_enhancement.py` | normalisation check; tunes and compares six enhancement algorithms (PSNR, CNR) and applies the choice rule |
| 3 | `scripts/step3_compare_segmentation.py` | background removal, kidney zones; tunes and compares global thresholding and Canny (Dice, IoU) |
| 4 | `scripts/step4_train_classifier.py` | 19 features per image, feature table, feature ranking, two k-NN models (grouped cross-validation, test) |
| 5 | `scripts/step5_evaluate_test_set.py` | final evaluation, failure analysis, test-image export |

Python 3.12, 3.13 or 3.14 on macOS, Windows or Linux. `requirements.txt` pins exact library versions so
every computer gets the same numbers (Python 3.11 is not supported: numpy 2.5 and scipy 1.18 need 3.12+).

## Project structure

```
config.py                  every setting, with what it does and why it was chosen
src/
  data_loading.py          download, orientation, slice selection, patient split
  phase1_enhancement.py    contrast stretching; HE, CLAHE, bilateral, median, Gaussian low-pass, homomorphic; DFT
  phase2_segmentation.py   background removal, structuring elements, morphology, global thresholding, Canny, rule filter
  phase3_classification.py 19 features (shape, GLCM, grey-level moments), feature table, ranking, k-NN
  metrics.py               PSNR, CNR, edge strength, Dice, IoU, confusion matrix, accuracy/sensitivity/specificity/F1
  pipeline.py              segment_kidney() and segment_kidney_with_details()
scripts/                   steps 1-5 and run_all.py
demo_app.py                desktop demo (Tkinter)
models/                    learned kidney zones; the two trained k-NN models (with their standardisers)
results/                   every figure and table, and failure_analysis.md
sample_test_images/        the 24 test slices (.npz + normalised PNG + mask PNG) - KiTS23 data, CC BY-NC-SA 4.0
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

**Phase 3 — classification.** Each slice is described by 19 features of its final mask: 10 shape
descriptors (area, perimeter, compactness, perimeter-to-area ratio, major and minor axis, diameter,
solidity, extent of the basic rectangle, number of connected components), 5 GLCM texture descriptors at
0°/45°/90°/135° counted only inside the mask (contrast, correlation, energy, homogeneity, entropy;
Haralick et al., 1973) and 4 grey-level moments (mean, variance, skewness, kurtosis). Texture and grey
levels come from the normalised slice, because the Phase 1 smoothing flattens texture. The feature table has one row
per image plus 20 all-zero rows for images without a kidney. Features are standardised and classified with
k-NN (Cover & Hart, 1967); k is tuned by 5-fold cross-validation grouped by patient (Kohavi, 1995), for two
labels: *Kidney* and *Tumor*. Features are ranked on the Tumor label by |Cohen's d| (Cohen, 1988).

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
- **The Kidney label is easy; the Tumor label is not.** No single feature separates tumour slices well
  (largest |Cohen's d| about 0.6: higher kurtosis, lower solidity and extent), and the Tumor k-NN has
  cross-validated sensitivity 0.17.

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
- **PNG input** works only for PNGs scaled like the ones in `sample_test_images/`.
- A research and learning project — **not for clinical use.**

## Dataset

Data from the **2023 Kidney and Kidney Tumor Segmentation Challenge (KiTS23)**,
https://kits-challenge.org/kits23/:

> Heller, N., Isensee, F., Trofimova, D., et al. (2023). The KiTS21 challenge: Automatic segmentation of
> kidneys, renal tumors, and renal cysts in corticomedullary-phase CT. arXiv:2307.01984.

The KiTS23 data is licensed under
[**CC BY-NC-SA 4.0**](https://creativecommons.org/licenses/by-nc-sa/4.0/) (attribution, non-commercial,
share-alike). The `.npz` slices in `sample_test_images/` are extracted from it unchanged, the PNGs are
derived from them, and all stay under that licence.

## References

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

The code is released under the [MIT License](LICENSE). The KiTS23 data in `sample_test_images/` is
**not** covered by the MIT License; it remains under CC BY-NC-SA 4.0 (see [Dataset](#dataset)).
