"""
phase3_classification.py - Phase 3: the shared features of one image, and the k-NN predictions.

Phase 3 covers:
    1. the shared grey image and mask of one slice: the whole slice stretched to 0-255 by the
       shared function (shared_features.to_grey) and the final Phase 2 mask, both mirrored
       left-right into the shared orientation           -> to_shared_orientation, shared_grey_and_mask
    2. the 30 shared features of one image (6 shape, 20 GLCM, 4 grey-level statistics),
       measured by the shared feature function            -> image_feature_values
    3. the trained k-NN models (preprocessing + k-NN, written by
       scripts/phase3_train_classifier.py) and their yes/no predictions
                                                          -> load_classifiers, predict_labels
    4. Cohen's d, used next to the Random Forest importance in the feature ranking -> cohens_d
The feature table (scripts/phase3_make_rows.py), the classifier comparison
(scripts/phase3_train_classifier.py) and the pipeline (src/pipeline.py) all use these
functions, so a row in the table and a prediction in the pipeline are measured the same way.

Shared orientation. The shared feature table is built from volumes loaded with nibabel's
as_closest_canonical, then transpose(1, 0, 2) and flip(axis=0). That gives the same
front-at-the-top view as my slices but mirrored left-right (patient's right on the image's
RIGHT). Mirroring the grey image and the mask before measuring makes every column mean the
same thing in every row; without it the GLCM 45 and 135 degree columns would be swapped.
Phases 1-2 still run in my orientation, so the mask itself is unchanged.

Textbook references ("Textbook: Ch. N") are to Gonzalez, R. C., & Woods, R. E. (2018).
Digital image processing (4th ed., US edition). Pearson.
"""

import joblib
import numpy as np
import pandas as pd

import config
from src import shared_features as shared

# The yes/no labels predicted for one image (the shared label columns).
PREDICTED_LABELS = shared.LABEL_COLUMNS          # ["has_kidney", "has_tumor"]


# =============================================================================
# 1. The shared grey image and mask of one slice
# =============================================================================
def to_shared_orientation(image: np.ndarray) -> np.ndarray:
    """Mirror an image left-right: from my radiology view into the shared orientation.

    Mine: patient's right on the image's left. Shared: patient's right on the image's right.
    Front at the top in both, so only the columns are reversed.

    Inputs:
        image: 2D array in my orientation (grey image or mask).
    Outputs:
        The same image mirrored left-right (same shape and type).
    """
    return np.fliplr(image)


def shared_grey_and_mask(raw_values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The grey image and the mask that the shared features are measured on.

    Inputs:
        raw_values: the slice's own values (the .npz "hu" array, or a 0-255 PNG).
        mask: the final Phase 2 kidney mask, in my orientation.
    Outputs:
        (grey, mask): grey = the whole slice stretched to 0-255 between its own 0.5th and
        99.5th percentiles (shared_features.to_grey; no HU window, no extra stretching inside
        the mask); both mirrored into the shared orientation.
    """
    grey = shared.to_grey(raw_values)
    return to_shared_orientation(grey), to_shared_orientation(mask)


# =============================================================================
# 2. The 30 shared features of one image
# =============================================================================
def image_feature_values(raw_values: np.ndarray, mask: np.ndarray) -> dict:
    """The 30 shared features of one image (shared_features.FEATURES).

    Each kidney (connected blob) is measured on its own and the blobs are averaged; an empty
    mask gives 0 for every feature (shared_features.feature_values).

    Inputs:
        raw_values: the slice's own values.  mask: the final Phase 2 mask (my orientation).
    Outputs:
        dict {feature name: value} for the 30 names in shared_features.FEATURES.
    Textbook: Ch. 12 (Feature Extraction) - shape descriptors, co-occurrence matrix, statistical moments.
    Reference:
        Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). Textural features for image
        classification. IEEE Transactions on Systems, Man, and Cybernetics, SMC-3(6), 610-621.
    """
    return shared.feature_values(*shared_grey_and_mask(raw_values, mask))


# =============================================================================
# 3. The trained k-NN models
# =============================================================================
def load_classifiers() -> dict:
    """Read the trained k-NN models (preprocessing + k-NN) for has_kidney and has_tumor.

    Outputs:
        {label: model} for every model file that exists (empty if
        scripts/phase3_train_classifier.py has not been run).
    """
    return {label: joblib.load(config.SHARED_KNN_MODEL_FILES[label])
            for label in PREDICTED_LABELS if config.SHARED_KNN_MODEL_FILES[label].exists()}


def predict_labels(classifiers: dict, features: dict) -> dict:
    """Yes/no predictions for one image.

    The features are passed as a one-row table with the 30 column names: each model selects
    its inputs by name, so a missing or misnamed feature is an error, never a silent mix-up.

    Inputs:
        classifiers: from load_classifiers.  features: from image_feature_values.
    Outputs:
        {label: 0 or 1} for each loaded model.
    Textbook: Ch. 13 (Image Pattern Classification) - nearest-neighbour classifiers.
    Reference:
        Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. IEEE
        Transactions on Information Theory, 13(1), 21-27.
    """
    row = pd.DataFrame([features], columns=shared.FEATURES)
    return {label: int(model.predict(row)[0]) for label, model in classifiers.items()}


# =============================================================================
# 4. Cohen's d (feature ranking)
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
