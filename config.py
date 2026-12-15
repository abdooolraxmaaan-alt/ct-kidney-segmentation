"""
config.py - every tunable setting for the kidney pipeline, in one place.

WHY one file: anyone reading the code can see every number the pipeline uses
without hunting through the code. No other file should contain a "magic number";
it should import it from here instead.

RULE: every setting is tuned on the 8 TRAINING patients only. The 4 test
patients are touched once, at the very end (scripts/step5_evaluate_test_set.py).

Each setting has a comment saying what it controls and what happens if you
raise or lower it.
"""

from pathlib import Path

# =============================================================================
# 1. PATHS  (relative to this file, so the project runs on any computer)
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"                # symlink -> data.nosync (kept out of iCloud)
RAW_DIR = DATA_DIR / "raw"                      # KiTS23 volumes: raw/case_000XX/imaging.nii.gz + segmentation.nii.gz
SLICES_DIR = DATA_DIR / "slices"                # the 72 extracted 2D slices (.npz, format in README.md)
SLICE_FILE_NAME = "case_{case:05d}_slice_{slice:03d}.npz"  # e.g. case_00012_slice_045.npz
SPLIT_FILE = DATA_DIR / "split.json"            # which patients are train / test

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"           # every figure (PNG)
TABLES_DIR = RESULTS_DIR / "tables"             # every CSV of numbers (PSNR, Dice, CV scores...)
MODELS_DIR = PROJECT_ROOT / "models"            # the trained scaler + k-NN, and learned seed offsets
DATASET_SUMMARY_CSV = TABLES_DIR / "step1_dataset_summary.csv"  # one row per slice (written by step1)

# Where KiTS23 is downloaded from (same sources the official kits23 repo uses).
KITS23_IMAGE_URL = "https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging/resolve/main/images/case_{case:05d}.nii.gz"
KITS23_MASK_URL = "https://github.com/neheller/kits23/raw/main/dataset/case_{case:05d}/segmentation.nii.gz"

# =============================================================================
# 2. DATA CONVENTIONS
# =============================================================================
# The 12 KiTS23 patients used: 12, 16-23, 36, 37 and 38 (an earlier version used
# 12-23; 13, 14 and 15 were replaced by 36, 37 and 38).
CASE_IDS = [12, 16, 17, 18, 19, 20, 21, 22, 23, 36, 37, 38]

# Slices per patient, spread evenly from the top to the bottom of the kidney.
# 12 patients x 6 = 72 slices. Raising it gives more data but neighbouring
# slices become near-duplicates (less independent evidence).
SLICES_PER_PATIENT = 6

# Fraction of the kidney's top-to-bottom extent to skip at EACH end before
# spreading the slices. 0.1 = skip the outer 10% at the top and the bottom, where
# only a thin sliver of kidney shows. 0.0 would include those tips (very hard,
# unrepresentative cases); raising it concentrates the slices in the kidney's middle.
SLICE_EDGE_MARGIN_FRACTION = 0.1

# KiTS23 labels: 0 background, 1 kidney, 2 tumour, 3 cyst.
# Ground truth "whole kidney" = labels 1 + 2 + 3 (tumour and cyst sit inside the kidney).
KIDNEY_LABELS = (1, 2, 3)
TUMOUR_LABEL = 2
CYST_LABEL = 3

# Orientation every volume is turned into before slicing, as nibabel axis codes:
#   axis 0 runs towards I(nferior)  -> slice 0 is the top of the scan
#   axis 1 runs towards P(osterior) -> row 0 is the patient's front (front at the top)
#   axis 2 runs towards L(eft)      -> column 0 is the patient's right (standard radiology view)
# KiTS23 files are already stored this way (checked on case 12), so slice numbers
# match the original files.
DISPLAY_ORIENTATION = ("I", "P", "L")

# Train/test split BY PATIENT (never by slice - slices of one patient are too
# similar, mixing them would leak information and inflate results).
N_TRAIN_PATIENTS = 8                            # 8 train / 4 test = 67/33, closest to 70/30 with 12 patients
RANDOM_SEED = 42                                # fixed so the split, CV folds and figures are reproducible

# =============================================================================
# 3. PHASE 1 - ENHANCEMENT
# =============================================================================
# The slice is first normalised to 0-255 by contrast stretching. Then SIX algorithms
# are each applied SEPARATELY to that normalised slice (never one after another), and
# each is judged by PSNR and CNR. Only one of the six outputs is passed to Phase 2.
# Every "CHOSEN" value below was picked by scripts/step2_compare_enhancement.py on
# the 8 TRAINING patients (48 slices). The *_CANDIDATES lists are what it tries.

# --- Normalisation: contrast stretching to 0..255 ---
# Each slice is stretched linearly from its OWN lowest value (-> 0) to its OWN highest
# value (-> 255). No fixed numbers: the limits come from the slice itself, so the same
# step works on a raw CT slice and on a greyscale PNG.
# The step 2 check also tries limits taken from the slice's own histogram (these
# percentile pairs, in percent) to see whether the full range squeezes the kidney into
# too few grey levels:
NORMALISATION_PERCENTILE_CANDIDATES = [(0.5, 99.5), (1, 99), (2, 98)]
# CHECKED on training: the full range keeps the kidney in a median of 37.5 grey levels
# (at least 26) and rounding to 8 bits changes CNR by -0.1% (median; worst -0.9%).
# Percentile limits give the kidney more grey levels but the same CNR (a linear stretch
# cannot change CNR), and 1-99 / 2-98 clip up to 22% / 68% of a kidney to white.
# -> The full range is used.

# --- Algorithm 1: global histogram equalisation --- (no settings)

# --- Algorithm 2: CLAHE ---
# Clip limit: how much each tile's histogram may peak before clipping.
# Higher = stronger local contrast but more noise amplification; 1.0 = gentlest.
CLAHE_CLIP_LIMIT = 1.0
# Number of tiles (rows, cols). More tiles = more local adaptation but a patchier look.
# CHOSEN: clip 1.0, 8x8 tiles - highest median CNR (3.04; normalised input 2.97).
# Every stronger clip limit lowers both CNR and PSNR.
CLAHE_TILE_GRID = (8, 8)
CLAHE_CLIP_CANDIDATES = [1.0, 2.0, 3.0, 4.0]
CLAHE_TILE_CANDIDATES = [(4, 4), (8, 8), (16, 16)]

# --- Algorithm 3: bilateral filter (edge-preserving smoothing) ---
# Each pixel becomes a weighted average of its neighbours; the weight falls with distance
# (spatial sigma) AND with grey-level difference (range sigma), so edges are not blurred.
# Range sigma in grey levels: neighbours that differ by much more than this barely count.
# Raise it = more smoothing, weak edges blurred; lower it = less smoothing, noise kept.
# After a full-range stretch one grey level is about 9 raw units, so useful values are small.
BILATERAL_SIGMA_COLOUR = 8
# Spatial sigma in pixels: how far the averaging reaches (the window spans +/- 2 sigma).
# Raise it = smoother over a wider area; lower it = only immediate neighbours.
# CHOSEN: range sigma 8, spatial sigma 3 - highest median CNR (3.18) that keeps >= 90% of
# the kidney edge strength (0.953). Range sigma 12+ raises CNR slightly (up to 3.24) but
# blurs the kidney edge below 0.9; range sigma 1-3 barely smooths.
BILATERAL_SIGMA_SPACE = 3
BILATERAL_SIGMA_COLOUR_CANDIDATES = [1, 2, 3, 5, 8, 12, 20]
BILATERAL_SIGMA_SPACE_CANDIDATES = [1, 2, 3, 5]

# --- Algorithm 4: median filter ---
# Odd kernel side length. Bigger = removes more noise but rounds off corners / thin structures.
# CHOSEN: 3x3 - the only kernel that keeps >= 90% edge strength (0.944; 5x5 0.876,
# 7x7 0.828). Median CNR 3.09.
MEDIAN_KERNEL_SIZE = 3
MEDIAN_KERNEL_CANDIDATES = [3, 5, 7]

# --- Algorithm 5: Gaussian low-pass filter (frequency domain) ---
# H(u,v) = exp(-D^2 / (2 * D0^2)); D = distance from the centre of the spectrum.
# D0 = cut-off (in frequency pixels): frequencies well below D0 pass, those well above
# are removed. Smaller D0 = stronger blur (more noise AND more edge detail removed);
# bigger D0 = gentler. On a 512 x 512 slice, D0 = 50 is about the same blur as a
# spatial Gaussian of sigma 512 / (2 * pi * 50) = 1.6 pixels.
# CHOSEN: D0 160 - the strongest smoothing that keeps >= 90% edge strength (0.923;
# D0 120 gives 0.875). Median CNR 3.05. Being linear, it softens the kidney border
# more than the median filter for a similar CNR gain.
GAUSSIAN_LOWPASS_CUTOFF_D0 = 160
GAUSSIAN_LOWPASS_CUTOFF_CANDIDATES = [20, 40, 60, 80, 120, 160, 200, 250]

# --- Algorithm 6: homomorphic filter (frequency domain, high-frequency emphasis) ---
# H(u,v) = (gH - gL) * (1 - exp(-c * D^2 / D0^2)) + gL
# Gain for low frequencies (slow brightness changes). < 1 flattens gradients; 1 = untouched.
HOMOMORPHIC_GAMMA_LOW = 1.0
# Gain for high frequencies (detail/edges). > 1 sharpens; too high amplifies noise.
HOMOMORPHIC_GAMMA_HIGH = 1.25
# Cut-off radius D0 (in frequency pixels) between "low" and "high".
# Bigger D0 = more frequencies treated as illumination (stronger flattening).
HOMOMORPHIC_CUTOFF_D0 = 10
# Sharpness c of the transition. Note c and D0 do the same job: c * D^2 / D0^2 equals
# D^2 / (D0 / sqrt(c))^2, so c only rescales D0. We keep c = 1 and tune D0.
HOMOMORPHIC_SHARPNESS_C = 1.0
# CHOSEN: gL 1.0, gH 1.25, D0 10 - the highest median CNR (2.93), and the mildest
# setting tried. EVERY homomorphic setting lowered CNR below the normalised input (2.97):
# CT has no uneven illumination to remove, and boosting high frequencies boosts the
# noise as much as the edges. Stronger settings (gL 0.5 or gH 2) cut CNR by up to 86%.
HOMOMORPHIC_GAMMA_LOW_CANDIDATES = [0.5, 0.75, 0.9, 1.0]
HOMOMORPHIC_GAMMA_HIGH_CANDIDATES = [1.25, 1.5, 2.0]
HOMOMORPHIC_CUTOFF_D0_CANDIDATES = [10, 30, 80]

# --- How each algorithm's settings are chosen (training only) ---
# Smoothing filters (bilateral, median, Gaussian low-pass): the highest
# CNR among settings that keep at least this fraction of the kidney's edge strength
# (metrics.edge_strength_on_boundary). Without it, CNR alone would always pick the
# blurriest setting. Raise it = only very gentle smoothing allowed; lower it = more blur.
# Contrast and sharpening (CLAHE, homomorphic): the highest CNR.
MIN_EDGE_STRENGTH_RATIO = 0.9

# Which statistic over the 48 training slices decides every setting: "median" or "mean".
# Median, so that a few slices with an unusually quiet background ring (and so a very
# high CNR) cannot decide the winner on their own.
SELECTION_STATISTIC = "median"

# --- CNR measurement ---
# Background for CNR = a ring of this many pixels just outside the ground-truth
# kidney (about 6-9 mm at these scans' pixel sizes). Wider ring = more background
# pixels (stabler std) but reaches into more unrelated organs.
CNR_BACKGROUND_RING_PX = 10

# --- The six algorithms, and the one whose output goes to Phase 2 ---
PHASE1_ALGORITHMS = ["histogram_equalisation", "clahe", "bilateral",
                     "median", "gaussian_lowpass", "homomorphic"]
# Chosen by PSNR + CNR on the training slices (step 2). RULE: among the six, keep those
# whose training PSNR is at least PHASE1_MIN_PSNR_DB (the output stays close to the
# input: an average change below about 8 grey levels, so grey levels were not remapped
# across the whole image), then take the highest training CNR (the kidney stands out most
# from the tissue around it, which is what thresholding and edge detection need).
# Step 2 applies the rule with the mean and with the median over the training slices.
PHASE1_MIN_PSNR_DB = 30
# CHOSEN: the bilateral filter - highest training CNR by mean (4.08) and by median (3.18)
# among the algorithms with PSNR >= 30 dB (its PSNR 43.5 dB); the normalised input has
# 3.41 / 2.97. Runner-up: median 3x3 (3.77 / 3.09, PSNR 44.4 dB). HE, CLAHE and
# homomorphic fall below 30 dB and lower CNR.
PHASE1_ALGORITHM_FOR_SEGMENTATION = "bilateral"

# =============================================================================
# 4. PHASE 2 - SEGMENTATION
# =============================================================================
# Two algorithms from two categories, each followed by my morphology and the
# one-kidney-per-side rule filter:
#   A "global_threshold": basic global thresholding (thresholding) - ONE threshold for the image
#   B "canny":            Canny edge detection (edge-based)
# Every "CHOSEN" value below was picked by scripts/step3_compare_segmentation.py on
# the 8 TRAINING patients (48 slices); the *_CANDIDATES lists are what it tries.

# Mean Dice (not median) picks Phase 2 winners: a setting that fails completely on
# some slices (Dice 0) must be penalised, and the mean does that.
SEGMENTATION_SELECTION_STATISTIC = "mean"

# --- Basic global thresholding: the iterative method ---
# Start at the mean grey level, split the pixels into brighter / darker, move the
# threshold to halfway between the two group means, repeat until it moves by less
# than this many grey levels. Smaller = more iterations for the same answer.
GLOBAL_THRESHOLD_TOLERANCE = 0.5

# --- Background removal (preprocessing) and the zone anchor ---
# The body = the bright side of one global threshold of the NORMALISED slice, largest
# blob, holes filled. The kidney zones are anchored on the body's own geometry
# (left-right midline, back edge, width) - no bone detection.
# Before edge detection the body is eroded by this many pixels so the skin/air
# border (the strongest edge in the slice) is not reported as an organ outline.
BODY_EDGE_MARGIN_PX = 3

# --- Algorithm A: global thresholding of the Phase 1 output inside the body ---
# Radius (pixels) of the disk used for OPENING the bright side: cuts the bridges that
# join the kidney to liver, spleen, muscle or bowel. Bigger = cuts thicker bridges
# but erodes thin kidney parts and loses small kidneys. 0 = no opening.
# CHOSEN (bilateral input): 9 - training mean Dice 0.643 with the "largest" pick (13: 0.642,
# 17: 0.554, 5: 0.531, none: 0.475).
# It must be this big because one threshold leaves the kidney joined to muscle and
# liver through thick bridges; the cost is that small kidney tips disappear.
GLOBAL_OPENING_RADIUS = 9
GLOBAL_OPENING_RADIUS_CANDIDATES = [0, 5, 9, 13, 17]

# --- Algorithm B: Canny edge detection on the Phase 1 output inside the body ---
# Sigma of Canny's own Gaussian smoothing (pixels). Bigger = only broader, stronger
# edges (fewer broken outlines from noise, but small structures are lost).
# CHOSEN at closing radius 28 (bilateral input): 2 (best training mean Dice per sigma:
# 2: 0.803, 2.5: 0.800, 3: 0.792, 3.5: 0.781). Edge of the grid; not widened (plateau).
CANNY_SIGMA = 2
# Hysteresis thresholds on the gradient magnitude (grey levels per pixel). An edge
# starts where the gradient exceeds HIGH and is followed while it stays above LOW.
# Higher = fewer, stronger edges (outlines may break); lower = more edges (more clutter).
# CHOSEN at closing radius 28 (bilateral input): 6 / 18 (best per pair: 3/9 0.767,
# 4/12 0.781, 5/15 0.792, 6/18 0.803). Edge of the grid; not widened (plateau).
CANNY_LOW_THRESHOLD = 6
CANNY_HIGH_THRESHOLD = 18
CANNY_SIGMA_CANDIDATES = [2, 2.5, 3, 3.5]
CANNY_THRESHOLD_CANDIDATES = [(3, 9), (4, 12), (5, 15), (6, 18)]   # (low, high)
# Each edge piece is closed with a disk of this radius, then filled. Must bridge the
# gap in the kidney outline at the hilum (where the vessels enter). Bigger = bridges
# wider gaps, but a long curved edge then fills a larger area that is not an organ.
# RULE: the SMALLEST radius on the plateau, i.e. whose best training mean Dice is within
# CANNY_CLOSING_PLATEAU_TOLERANCE of the best radius. Best per radius: 12: 0.725,
# 20: 0.777, 28: 0.803, 36: 0.804, 44: 0.802 (bilateral input; diffusion input: 0.808 /
# 0.812 / 0.818 for 28 / 36 / 44). Larger radii gained about 0.01 Dice or less, well
# within the spread between slices (std 0.22), while a bigger disk fills more of
# whatever an edge piece curves around.
# CHOSEN: 28. The other Canny settings are then tuned at this radius.
CANNY_PIECE_CLOSING_RADIUS = 28
CANNY_PIECE_CLOSING_RADIUS_CANDIDATES = [12, 20, 28, 36, 44]
# A radius counts as "on the plateau" if its best training mean Dice is within this of
# the best radius. Bigger = prefers smaller disks more strongly.
CANNY_CLOSING_PLATEAU_TOLERANCE = 0.01
# Opening of the filled regions (disk radius): cuts thin bridges between a kidney
# region and a neighbour that was filled with it. 0 = no opening.
# CHOSEN at closing radius 28 (bilateral input): 11 (best per radius: none 0.778,
# 5: 0.786, 7: 0.787, 9: 0.796, 11: 0.803, 13: 0.801, 17: 0.790).
CANNY_OPENING_RADIUS = 11
CANNY_OPENING_RADIUS_CANDIDATES = [0, 3, 5, 7, 9, 11, 13, 15, 17]

# --- Both algorithms ---
# Closing radius applied to the kept kidney blobs before hole filling (smooths small notches).
FINAL_CLOSING_RADIUS = 3
# Objects smaller than this (pixels) are removed as noise. The smallest training
# kidney piece counted as ground truth is also this size.
# Bigger = cleaner masks but very small kidney tips (top/bottom slices) are lost.
MIN_OBJECT_AREA_PX = 100

# --- Rule filter (one kidney blob per side) ---
# Learned position/size zones are widened by this fraction of their range on each end.
# Bigger = accepts more unusual kidneys, but also more look-alike blobs.
ZONE_MARGIN_FRACTION = 0.10
# Which allowed blob is kept on each side: "largest" (biggest blob in the zone) or
# "closest" (closest to the usual kidney position and size, in training standard deviations).
# CHOSEN at closing radius 28 (bilateral input): "largest" (Canny best: largest 0.803,
# closest 0.801 - a tie).
RULE_FILTER_PICK = "largest"
RULE_FILTER_PICK_CANDIDATES = ["largest", "closest"]
SEGMENTATION_ZONES_FILE = MODELS_DIR / "kidney_zones.json"   # zones learned from training ground truth

# Which algorithm the final pipeline uses: the one with the higher training mean Dice.
# CHOSEN: Canny - training mean Dice 0.803 (median 0.900) vs global thresholding 0.643 (0.807).
FINAL_SEGMENTATION_ALGORITHM = "canny"
# Training mean Dice the final algorithm must reach (the project's quality gate).
MIN_TRAINING_MEAN_DICE = 0.75

# =============================================================================
# 5. PHASE 3 - FEATURES AND k-NN CLASSIFIER
# =============================================================================
# One row per image. The features describe the FINAL Phase 2 kidney mask:
#   10 shape + 5 GLCM texture + 4 grey-level statistics = 19 features.
# GLCM and grey-level statistics are computed on the NORMALISED image (contrast
# stretching), not on the Phase 1 output: Phase 1 smooths away the kidney's fine inner
# texture, which is exactly what these features measure. No HU anywhere.

# GLCM: number of grey levels. The normalised image already has 256 levels and the kidney
# occupies only about 20-40 of them, so it is NOT quantised further. Fewer levels = more
# pairs per matrix cell (stabler on small kidneys) but finer texture is merged away.
GLCM_LEVELS = 256
# Pixel distance between the two pixels of each pair. 1 = immediate neighbours (fine texture).
GLCM_DISTANCES = [1]
# The four standard directions; each feature is averaged over them (orientation-independent).
GLCM_ANGLES_DEGREES = [0, 45, 90, 135]

# All-zero rows: images without a kidney, represented by all-zero features with both
# labels 0 (the feature table's layout). Some go to the test set so that it contains
# negatives and specificity can be calculated for the Kidney label.
N_ALL_ZERO_ROWS_TRAIN = 15
N_ALL_ZERO_ROWS_TEST = 5

# The two yes/no labels a k-NN is trained for. "Kidney" is the main target;
# "Tumor" = 1 if the slice contains tumour (KiTS23 label 2).
LABELS = ["Kidney", "Tumor"]
# Whether the Tumor model also learns from the all-zero rows. False: those rows have no
# kidney at all, so "no tumour" is trivially true for them and would only inflate the
# Tumor model's specificity. The Tumor model uses the 48 / 24 real images.
TUMOR_MODEL_USES_ALL_ZERO_ROWS = False

# k-NN. Number of neighbours that vote: small k follows the training data closely (can
# memorise noise); large k gives a smoother decision but small groups get outvoted.
# Odd numbers avoid ties in a 2-class vote. Chosen per label by grouped CV (below).
KNN_K_CANDIDATES = list(range(1, 22, 2))        # 1, 3, 5, ..., 21
# "uniform" = each neighbour has one vote. Kept fixed; only k is tuned.
KNN_WEIGHTS = "uniform"
# Distance used to find neighbours. Euclidean is the natural choice after standardising.
KNN_METRIC = "euclidean"
# Cross-validation folds. Folds hold out whole patients (GroupKFold); each all-zero row
# is its own group, so it can sit in any fold.
CV_FOLDS = 5
# Which cross-validated score picks k (ties -> the smallest k). F1 balances
# sensitivity and precision; accuracy would reward always answering the majority class.
CV_SCORING = "f1"
# CHOSEN k per label (scripts/step4_train_classifier.py, training only; bilateral input):
#   Kidney: 1 - CV F1 1.000 for k = 1..17 (ties -> smallest). Every training mask is
#           non-empty, so the all-zero rows are separated perfectly.
#   Tumor:  5 - CV F1 0.240 (sensitivity 0.17, specificity 0.87); k = 1: 0.133, 3: 0.222,
#           7: 0.174; larger k: 0-0.10, as the majority "no tumour" class wins the vote.
KNN_K_FOR_LABEL = {"Kidney": 1, "Tumor": 5}

# Saved models (scaler + k-NN together) and the feature table.
KNN_MODEL_FILES = {"Kidney": MODELS_DIR / "knn_kidney.joblib", "Tumor": MODELS_DIR / "knn_tumor.joblib"}
FEATURE_TABLE_CSV = TABLES_DIR / "step4_features.csv"
# The same images in the shared 38-column feature format (src/shared_features.py), written by
# scripts/phase3_make_rows.py: one row per image + the all-zero rows above (15 train / 5 test).
SHARED_FEATURE_TABLE_CSV = TABLES_DIR / "phase3_shared_features.csv"

# Classifiers on the shared rows (scripts/phase3_train_classifier.py), following the example
# notebook Credit_Risk_Multiclass_Classification_Level3.ipynb. Its 9 classifiers, their
# settings and SEED = 73 are kept unchanged inside that script on purpose (k-NN: 7 neighbours,
# not tuned); only CV_FOLDS (5) above is shared. My classifier is k-NN.
#   has_kidney - my organ's label, the main target: all my rows, including the all-zero rows
#   has_tumor  - my real rows only (kidney-mask features vs tumour)
#   own_organ  - only when the input table also holds other members' rows: trained on every
#                training row (target = has_kidney on kidney rows, has_tumor on tumour rows),
#                tested on my test rows
SHARED_KNN_MODEL_FILES = {"has_kidney": MODELS_DIR / "knn_has_kidney.joblib",
                          "has_tumor": MODELS_DIR / "knn_has_tumor.joblib",
                          "own_organ": MODELS_DIR / "knn_own_organ.joblib"}
SHARED_CLASSIFIER_COMPARISON_CSV = TABLES_DIR / "phase3_classifier_comparison.csv"
SHARED_CLASSIFICATION_RESULTS_CSV = TABLES_DIR / "phase3_classification_results.csv"
SHARED_FEATURE_RANKING_CSV = TABLES_DIR / "phase3_feature_ranking.csv"
SHARED_CLASSIFIER_COMPARISON_FIGURE = FIGURES_DIR / "phase3_classifier_comparison.png"
SHARED_CONFUSION_MATRICES_FIGURE = FIGURES_DIR / "phase3_confusion_matrices.png"
SHARED_ROC_FIGURE = FIGURES_DIR / "phase3_roc_curves.png"
SHARED_CLASS_DISTRIBUTION_FIGURE = FIGURES_DIR / "phase3_class_distribution.png"
SHARED_FEATURE_IMPORTANCE_FIGURE = FIGURES_DIR / "phase3_feature_importance.png"

# Pixel spacing (row_mm, col_mm) assumed when the input carries none (a PNG): the median
# of the training slices (0.81 mm; range 0.66-0.86). Only the size features (mm, mm^2)
# depend on it; the segmentation itself works in pixels and does not.
DEFAULT_PIXEL_SPACING_MM = (0.81, 0.81)

# =============================================================================
# 6. FIGURES
# =============================================================================
FIGURE_DPI = 150                                # resolution of saved PNGs
PREDICTED_CONTOUR_COLOUR = "red"                # detected mask = red contour
GROUND_TRUTH_CONTOUR_COLOUR = "lime"            # ground truth = green contour
N_BEST_EXAMPLES = 3                             # how many best-Dice slices to save as figures
N_WORST_EXAMPLES = 6                            # how many worst-Dice TEST slices (failure cases) to save per strategy
EXAMPLE_TRAIN_SLICE = (20, 31)                  # (case, slice) for training example figures: mid-kidney, both kidneys, no tumour
EXAMPLE_HARD_TEST_SLICE = (37, 44)              # (case, slice) for the hard test example: 5 mm scan, large dark lesion in the left kidney

# =============================================================================
# 7. FINAL EVALUATION (scripts/step5_evaluate_test_set.py) - analysis only, no tuning
# =============================================================================
# Test slices below this Dice are analysed as failures in results/failure_analysis.md.
FAILURE_DICE_THRESHOLD = 0.85
# A ground-truth kidney piece smaller than this (pixels) counts as a "sliver" (top or
# bottom tip of the kidney). 1000 px is below the 7th percentile of single-kidney areas.
FAILURE_SLIVER_AREA_PX = 1000
# Where the 24 test slices are exported, so results can be checked without the full dataset.
SAMPLE_TEST_IMAGES_DIR = PROJECT_ROOT / "sample_test_images"
FAILURE_ANALYSIS_FILE = RESULTS_DIR / "failure_analysis.md"
