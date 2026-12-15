"""
phase3_classification.py - Phase 3: one feature row per image, and k-NN classification.

Phase 3 covers:
    1. features of one image, measured on the FINAL Phase 2 kidney mask:
         10 shape descriptors (regional / boundary)          -> shape_features
         5 GLCM texture descriptors (0, 45, 90, 135 degrees) -> glcm_features_inside_mask
         4 grey-level statistical moments                    -> grey_level_statistics
       texture and grey levels come from the NORMALISED image, not the Phase 1 output
       (the Phase 1 smoothing removes the kidney's fine texture)     -> image_features
    2. the feature table (CSV): one row per image, Kidney and Tumor labels, plus all-zero rows
       (images without a kidney)                                    -> image_row, all_zero_rows
    3. feature ranking on the Tumor label, |Cohen's d|              -> rank_features_by_cohens_d
    4. k-NN per label: standardise -> k tuned by 5-fold CV grouped by patient
                                                                    -> make_knn_pipeline, tune_k_by_grouped_cv,
                                                                       cross_validated_predictions
       confusion matrix, accuracy, sensitivity, specificity, F1     -> metrics.py

The two labels:
    Kidney - the main yes/no target: 1 for every real image (each slice was chosen
             to contain kidney), 0 for the all-zero rows. It is TRIVIALLY separated: an
             all-zero row has every feature 0, so after standardising it sits far from
             every real image, and a k-NN separates them perfectly. The only real images
             that can be misclassified are those where segmentation found nothing (their
             features are all 0 too). So the Kidney scores mostly check the pipeline end
             to end; they say little about how hard the task is.
    Tumor  - 1 if the slice contains tumour. This is the informative label: it is not
             separable by the zero rows, and the features must carry real information.

Textbook references ("Textbook: Ch. N") are to Gonzalez, R. C., & Woods, R. E. (2018).
Digital image processing (4th ed., US edition). Pearson.
"""

import joblib
import numpy as np
import pandas as pd
from scipy import ndimage, stats
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import regionprops
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from src import metrics

SHAPE_FEATURES = ["area_mm2", "perimeter_mm", "compactness", "perimeter_to_area", "major_axis_mm",
                  "minor_axis_mm", "diameter_mm", "solidity", "extent", "n_components"]
GLCM_FEATURES = ["glcm_contrast", "glcm_correlation", "glcm_energy", "glcm_homogeneity", "glcm_entropy"]
GREY_LEVEL_FEATURES = ["grey_mean", "grey_variance", "grey_skewness", "grey_kurtosis"]
FEATURE_COLUMNS = SHAPE_FEATURES + GLCM_FEATURES + GREY_LEVEL_FEATURES

# The standard descriptor name of each feature (Gonzalez & Woods, Ch. 12), for tables and the report.
DESCRIPTOR_NAMES = {
    "area_mm2": "Area",
    "perimeter_mm": "Perimeter (length of boundary)",
    "compactness": "Compactness (perimeter^2 / area)",
    "perimeter_to_area": "Perimeter-to-area ratio",
    "major_axis_mm": "Major axis",
    "minor_axis_mm": "Minor axis",
    "diameter_mm": "Diameter",
    "solidity": "Solidity (area / convex hull area)",
    "extent": "Basic rectangle (area / basic rectangle area)",
    "n_components": "Number of connected components (= Euler number, holes filled)",
    "glcm_contrast": "Co-occurrence matrix: contrast",
    "glcm_correlation": "Co-occurrence matrix: correlation",
    "glcm_energy": "Co-occurrence matrix: uniformity (energy)",
    "glcm_homogeneity": "Co-occurrence matrix: homogeneity",
    "glcm_entropy": "Co-occurrence matrix: entropy",
    "grey_mean": "Statistical moments: mean",
    "grey_variance": "Statistical moments: variance (2nd moment)",
    "grey_skewness": "Statistical moments: skewness (3rd moment)",
    "grey_kurtosis": "Statistical moments: kurtosis (4th moment)",
}

EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


# =============================================================================
# 1. Features of one image
# =============================================================================
def basic_rectangle_extent(piece_mask: np.ndarray) -> float:
    """Area / area of the basic rectangle (the rectangle aligned with the major axis that encloses the region).

    The major axis is the direction in which the pixel coordinates spread most (the
    first eigenvector of their covariance), the minor axis is perpendicular to it.
    Each pixel's coordinates are projected onto the two axes; the extent of the
    projections gives the rectangle's length and width.

    1.0 = the region fills its rectangle; lower = rounder or more irregular.

    Inputs:
        piece_mask: 2D boolean mask of ONE connected region.
    Outputs:
        Extent in (0, 1].
    Textbook: Ch. 12 (Feature Extraction) - basic rectangle, major and minor axes.
    """
    rows, cols = np.nonzero(piece_mask)
    coordinates = np.column_stack([rows, cols]).astype(np.float64)
    coordinates -= coordinates.mean(axis=0)
    if len(coordinates) < 2:
        return 1.0
    _, axes = np.linalg.eigh(np.cov(coordinates, rowvar=False))
    projected = coordinates @ axes  # coordinates along the minor and major axes
    length = projected[:, 1].max() - projected[:, 1].min() + 1
    width = projected[:, 0].max() - projected[:, 0].min() + 1
    return float(min(rows.size / (length * width), 1.0))


def shape_features(mask: np.ndarray, pixel_spacing: tuple[float, float]) -> dict:
    """Ten shape descriptors of the kidney mask (standard region and boundary descriptors).

    A slice usually shows two kidneys. Sizes are added up (area, perimeter); shape
    descriptors are computed for each kidney and averaged, weighted by area, so a tiny
    sliver does not count as much as a whole kidney.

        area_mm2          number of pixels x pixel area                        (Area)
        perimeter_mm      length of the boundary                               (Perimeter)
        compactness       perimeter^2 / area (unitless; 4*pi for a circle)     (Compactness)
        perimeter_to_area perimeter / area, in 1/mm (larger for small or thin shapes)  (Perimeter-to-area ratio)
        major_axis_mm     length of the ellipse with the same second moments   (Major axis)
        minor_axis_mm     its width, perpendicular to the major axis           (Minor axis)
        diameter_mm       largest distance between two boundary points         (Diameter)
        solidity          area / convex hull area (1 = convex)                 (Solidity, via the convex hull)
        extent            area / basic rectangle area                          (Basic rectangle)
        n_components      number of separate regions; holes are filled, so this
                          also equals the Euler number E = C - H               (Euler number)

    Lengths use millimetres (pixel spacing differs between scans, 0.65-0.94 mm), so a
    kidney has the same size whatever the scanner's resolution.
    An empty mask (segmentation found nothing) gives all zeros - the same as an all-zero row.

    Inputs:
        mask: 2D boolean final kidney mask.
        pixel_spacing: (row_mm, col_mm) of the slice.
    Outputs:
        dict with the 10 names in SHAPE_FEATURES.
    Textbook: Ch. 12 (Feature Extraction) - boundary and region descriptors, topological descriptors.
    """
    features = dict.fromkeys(SHAPE_FEATURES, 0.0)
    labelled, n_pieces = ndimage.label(mask, structure=EIGHT_CONNECTED)
    if n_pieces == 0:
        return features

    row_mm, col_mm = pixel_spacing
    pixel_area_mm2 = row_mm * col_mm
    pixel_length_mm = np.sqrt(row_mm * col_mm)  # the pixels are (almost) square

    pieces = regionprops(labelled)
    areas_px = np.array([piece.area for piece in pieces], dtype=np.float64)
    weights = areas_px / areas_px.sum()
    perimeters_px = np.array([piece.perimeter for piece in pieces])

    per_piece = {
        "compactness": perimeters_px ** 2 / areas_px,
        "perimeter_to_area": (perimeters_px * pixel_length_mm) / (areas_px * pixel_area_mm2),
        "major_axis_mm": np.array([piece.axis_major_length for piece in pieces]) * pixel_length_mm,
        "minor_axis_mm": np.array([piece.axis_minor_length for piece in pieces]) * pixel_length_mm,
        "diameter_mm": np.array([piece.feret_diameter_max for piece in pieces]) * pixel_length_mm,
        "solidity": np.array([piece.solidity for piece in pieces]),
        "extent": np.array([basic_rectangle_extent(labelled == piece.label) for piece in pieces]),
    }
    features["area_mm2"] = float(areas_px.sum() * pixel_area_mm2)
    features["perimeter_mm"] = float(perimeters_px.sum() * pixel_length_mm)
    for name, values in per_piece.items():
        features[name] = float(np.sum(weights * values))
    features["n_components"] = float(n_pieces)
    return features


def glcm_features_inside_mask(normalised_image: np.ndarray, mask: np.ndarray,
                              levels: int = config.GLCM_LEVELS,
                              distances: list[int] = config.GLCM_DISTANCES,
                              angles_degrees: list[int] = config.GLCM_ANGLES_DEGREES) -> dict:
    """Five GLCM texture descriptors, counting ONLY pixel pairs where both pixels are inside the mask.

    The grey-level co-occurrence matrix counts how often a pixel of grey level i has a
    neighbour of grey level j at a given distance and angle (0, 45, 90, 135 degrees).
    Normalised to probabilities p(i, j):

        contrast    = sum p * (i - j)^2             (high = big jumps between neighbours)
        correlation = how linearly a pixel's grey level predicts its neighbour's
        energy      = sum p^2  (uniformity)         (high = few, repeated grey-level pairs)
        homogeneity = sum p / (1 + (i - j)^2)       (high = neighbours similar)
        entropy     = -sum p * log2(p)              (high = disordered texture)

    Each is averaged over the four angles, so it does not depend on the kidney's
    orientation. Computed on the NORMALISED image: the Phase 1 smoothing would flatten
    the texture being measured.

    How "inside the mask only" works: mask pixels get grey levels 1..levels, every
    outside pixel gets 0; the matrix is built with levels + 1 grey levels and then row 0
    and column 0 are deleted, so no pair involving an outside pixel is counted.
    (scikit-image's own "energy" is the square root of this sum; the textbook's
    uniformity = sum p^2 is its "ASM".)

    Inputs:
        normalised_image: 2D uint8 normalised slice.  mask: 2D boolean kidney mask.
        levels, distances, angles_degrees: see config (GLCM_*).
    Outputs:
        dict with the 5 names in GLCM_FEATURES (all 0 for an empty mask).
    Textbook: Ch. 12 (Feature Extraction) - texture: co-occurrence matrix descriptors.
    Reference:
        Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). Textural features for
        image classification. IEEE Transactions on Systems, Man, and Cybernetics,
        SMC-3(6), 610-621.
    """
    if not mask.any():
        return dict.fromkeys(GLCM_FEATURES, 0.0)

    # Crop to the mask's bounding box (plus 1 pixel) so the matrix is quick to build.
    rows, cols = np.nonzero(mask)
    row0, row1 = max(rows.min() - 1, 0), rows.max() + 2
    col0, col1 = max(cols.min() - 1, 0), cols.max() + 2
    image_crop = normalised_image[row0:row1, col0:col1].astype(np.int32)
    mask_crop = mask[row0:row1, col0:col1]

    # Grey levels 0..255 -> 1..levels inside the mask; 0 marks "outside".
    quantised = (image_crop * levels // 256 + 1) * mask_crop
    co_occurrence = graycomatrix(quantised.astype(np.uint16), distances=distances,
                                 angles=np.deg2rad(angles_degrees), levels=levels + 1, symmetric=True)
    co_occurrence = co_occurrence[1:, 1:, :, :].astype(np.float64)  # drop pairs touching "outside"

    # Normalise each (distance, angle) matrix so it sums to 1 (skip empty ones: tiny regions).
    totals = co_occurrence.sum(axis=(0, 1), keepdims=True)
    probabilities = np.divide(co_occurrence, totals, out=np.zeros_like(co_occurrence), where=totals > 0)

    features = {}
    for column, property_name in [("glcm_contrast", "contrast"), ("glcm_correlation", "correlation"),
                                  ("glcm_energy", "ASM"), ("glcm_homogeneity", "homogeneity")]:
        # A perfectly flat region has zero variance, so correlation is undefined (NaN): use 0.
        features[column] = float(np.nan_to_num(graycoprops(probabilities, property_name)).mean())

    # Entropy by hand, per angle, then averaged. 0 * log(0) is treated as 0.
    nonzero = probabilities > 0
    entropy_terms = np.zeros_like(probabilities)
    entropy_terms[nonzero] = probabilities[nonzero] * np.log2(probabilities[nonzero])
    features["glcm_entropy"] = float(-entropy_terms.sum(axis=(0, 1)).mean())
    return features


def grey_level_statistics(normalised_image: np.ndarray, mask: np.ndarray) -> dict:
    """Four statistical moments of the grey levels inside the mask (first-order, histogram-based).

        grey_mean      average grey level                   (1st moment: how bright)
        grey_variance  spread around the mean               (2nd central moment)
        grey_skewness  asymmetry of the histogram           (3rd moment; > 0 = tail of bright pixels)
        grey_kurtosis  peakedness / heavy tails             (4th moment; excess kurtosis, 0 = normal)

    Grey levels of the NORMALISED image (0-255) - no HU.

    Inputs:
        normalised_image: 2D uint8 normalised slice.  mask: 2D boolean kidney mask.
    Outputs:
        dict with the 4 names in GREY_LEVEL_FEATURES (all 0 for an empty mask).
    Textbook: Ch. 12 (Feature Extraction) - texture: statistical moments of the histogram.
    """
    if not mask.any():
        return dict.fromkeys(GREY_LEVEL_FEATURES, 0.0)
    values = normalised_image[mask].astype(np.float64)
    return {
        "grey_mean": float(values.mean()),
        "grey_variance": float(values.var()),
        # A flat region has no skewness or kurtosis (division by zero -> NaN): use 0.
        "grey_skewness": float(np.nan_to_num(stats.skew(values))),
        "grey_kurtosis": float(np.nan_to_num(stats.kurtosis(values))),
    }


def image_features(normalised_image: np.ndarray, mask: np.ndarray, pixel_spacing: tuple[float, float]) -> dict:
    """All 19 features of one image: 10 shape + 5 GLCM + 4 grey-level statistics.

    Inputs:
        normalised_image: 2D uint8 normalised slice (Phase 1 contrast stretching).
        mask: 2D boolean final Phase 2 kidney mask.
        pixel_spacing: (row_mm, col_mm).
    Outputs:
        dict with the 19 names in FEATURE_COLUMNS, in that order.
    """
    return {**shape_features(mask, pixel_spacing),
            **glcm_features_inside_mask(normalised_image, mask),
            **grey_level_statistics(normalised_image, mask)}


# =============================================================================
# 2. Rows of the feature table
# =============================================================================
def image_row(slice_data: dict, features: dict, split: str) -> dict:
    """One CSV row for a real image: identity, cross-validation group, 19 features, labels.

    Kidney = 1 (every slice was chosen to contain kidney); Tumor = 1 if the ground
    truth has any tumour pixel. Labels come from the ground truth - they are the
    answers the classifier is trained on and scored against, never an input.
    """
    case_id, slice_index = slice_data["case_id"], slice_data["slice_index"]
    return {"image": config.SLICE_FILE_NAME.format(case=case_id, slice=slice_index), "case_id": case_id,
            "slice_index": slice_index, "split": split, "cv_group": f"case_{case_id}",
            **features, "Kidney": 1,
            "Tumor": int((slice_data["label_map"] == config.TUMOUR_LABEL).any())}


def all_zero_rows(n_rows: int, split: str, first_number: int = 1) -> list[dict]:
    """All-zero rows: images without a kidney, every feature 0, Kidney = 0 and Tumor = 0.

    Each row gets its own cross-validation group, so grouped folds can place it anywhere.
    """
    rows = []
    for number in range(first_number, first_number + n_rows):
        rows.append({"image": f"all_zero_{number:02d}", "case_id": np.nan, "slice_index": np.nan, "split": split,
                     "cv_group": f"all_zero_{number:02d}", **dict.fromkeys(FEATURE_COLUMNS, 0.0),
                     "Kidney": 0, "Tumor": 0})
    return rows


def rows_for_label(table: pd.DataFrame, label: str) -> pd.DataFrame:
    """The rows a label's model uses: all rows for Kidney; for Tumor, the real images only
    unless config.TUMOR_MODEL_USES_ALL_ZERO_ROWS (an all-zero row has no kidney, so "no
    tumour" is trivially true and would only inflate specificity)."""
    if label == "Tumor" and not config.TUMOR_MODEL_USES_ALL_ZERO_ROWS:
        return table[table["Kidney"] == 1]
    return table


# =============================================================================
# 3. Feature ranking
# =============================================================================
def cohens_d(values_class_1: pd.Series, values_class_0: pd.Series) -> float:
    """How far apart one feature's two classes are, in units of their pooled standard deviation.

        d = (mean of class 1 - mean of class 0) / pooled standard deviation
        pooled variance = ((n1 - 1) * variance1 + (n0 - 1) * variance0) / (n1 + n0 - 2)

    |d| = 0.2 small, 0.5 medium, 0.8 large separation (Cohen's rule of thumb); the sign
    says which class has the larger values. 0 if both classes are constant.

    Inputs:
        values_class_1, values_class_0: one feature's values for the two classes.
    Outputs:
        Cohen's d (float).
    Reference:
        Cohen, J. (1988). Statistical power analysis for the behavioral sciences
        (2nd ed.). Lawrence Erlbaum.
    """
    n1, n0 = len(values_class_1), len(values_class_0)
    variance1, variance0 = values_class_1.var(ddof=1), values_class_0.var(ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * variance1 + (n0 - 1) * variance0) / (n1 + n0 - 2))
    return (values_class_1.mean() - values_class_0.mean()) / pooled_std if pooled_std > 0 else 0.0


def rank_features_by_cohens_d(table: pd.DataFrame, label: str) -> pd.DataFrame:
    """Rank the features by how well each one alone separates the two classes of a label.

        Cohen's d = (mean of class 1 - mean of class 0) / pooled standard deviation

    |d| = 0.2 small, 0.5 medium, 0.8 large separation (Cohen's rule of thumb). The sign
    says which class has the larger values. One feature at a time - it says nothing
    about combinations, but it is simple and easy to explain.

    Inputs:
        table: TRAINING rows (with FEATURE_COLUMNS and the label column).
        label: "Kidney" or "Tumor".
    Outputs:
        DataFrame sorted by |d|: feature, descriptor name, mean per class, d, |d|.
    Reference:
        Cohen, J. (1988). Statistical power analysis for the behavioral sciences
        (2nd ed.). Lawrence Erlbaum.
    """
    positives, negatives = table[table[label] == 1], table[table[label] == 0]
    rows = []
    for feature in FEATURE_COLUMNS:
        d = cohens_d(positives[feature], negatives[feature])
        rows.append({"feature": feature, "descriptor_name": DESCRIPTOR_NAMES[feature],
                     f"mean_{label}_1": positives[feature].mean(), f"mean_{label}_0": negatives[feature].mean(),
                     "cohens_d": d, "abs_cohens_d": abs(d)})
    ranking = pd.DataFrame(rows).sort_values("abs_cohens_d", ascending=False).reset_index(drop=True)
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    return ranking


# =============================================================================
# 4. k-NN classifier
# =============================================================================
def make_knn_pipeline(k: int) -> Pipeline:
    """Standardise every feature, then k-nearest-neighbour vote.

    Standardising (z = (x - mean) / std, learned on the training rows only) matters
    for k-NN: distances would otherwise be dominated by the features with the largest
    numbers (area in mm^2 is in the thousands, solidity below 1).

    Inputs:
        k: number of neighbours that vote.
    Outputs:
        sklearn Pipeline (StandardScaler -> KNeighborsClassifier).
    Textbook: Ch. 13 (Image Pattern Classification) - minimum-distance / nearest-neighbour classifiers.
    Reference:
        Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. IEEE
        Transactions on Information Theory, 13(1), 21-27.
    """
    return Pipeline([("standardise", StandardScaler()),
                     ("knn", KNeighborsClassifier(n_neighbors=k, weights=config.KNN_WEIGHTS, metric=config.KNN_METRIC))])


def cross_validated_predictions(features: np.ndarray, labels: np.ndarray, groups: np.ndarray, k: int) -> np.ndarray:
    """Out-of-fold predictions: every row is predicted by a model that never saw its patient.

    GroupKFold keeps all rows of one patient (or one all-zero row) in the same fold.
    """
    return cross_val_predict(make_knn_pipeline(k), features, labels, groups=groups,
                             cv=GroupKFold(n_splits=config.CV_FOLDS))


def tune_k_by_grouped_cv(features: np.ndarray, labels: np.ndarray, groups: np.ndarray,
                         k_candidates: list[int] = config.KNN_K_CANDIDATES) -> tuple[int, pd.DataFrame]:
    """Choose k by 5-fold cross-validation grouped by patient (training rows only).

    For each k, all training rows are predicted out-of-fold, and the scores are
    computed on those predictions. The k with the best config.CV_SCORING (F1) wins;
    ties go to the smallest k (the simplest model).

    Inputs:
        features, labels, groups: training rows only.
        k_candidates: see config.KNN_K_CANDIDATES.
    Outputs:
        (chosen k, table of k vs accuracy, sensitivity, specificity, precision, F1).
    Reference:
        Kohavi, R. (1995). A study of cross-validation and bootstrap for accuracy
        estimation and model selection. Proceedings of IJCAI, 1137-1145.
    """
    rows = []
    for k in k_candidates:
        predicted = cross_validated_predictions(features, labels, groups, k)
        scores = metrics.binary_classification_scores(labels, predicted)
        rows.append({"k": k, **scores})
    table = pd.DataFrame(rows)
    best_k = int(table.loc[table[config.CV_SCORING].idxmax(), "k"])  # idxmax returns the first = smallest k
    return best_k, table


def train_final_model(features: np.ndarray, labels: np.ndarray, k: int) -> Pipeline:
    """Fit the standardiser and the k-NN on ALL training rows with the chosen k."""
    return make_knn_pipeline(k).fit(features, labels)


def save_model(model: Pipeline, label: str) -> None:
    """Write one label's model (standardiser + k-NN) to config.KNN_MODEL_FILES[label]."""
    path = config.KNN_MODEL_FILES[label]
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(label: str) -> Pipeline:
    """Read one label's model written by scripts/step4_train_classifier.py."""
    return joblib.load(config.KNN_MODEL_FILES[label])
