"""
pipeline.py - the entry point for other programs (and the demo app).

    from src.pipeline import segment_kidney
    mask = segment_kidney(image)

`image` can be any of:
    - the raw values of an .npz slice (its "hu" array), or
    - one of the normalised PNGs in sample_test_images/ (a 0-255 greyscale array), or
    - a path to either kind of file.

Both give the same mask: the first step stretches the slice from its own lowest to
its own highest value onto 0-255, and the PNGs in sample_test_images/ were saved after
exactly that step, so stretching them again changes nothing.
PNGs from other sources may be scaled differently (a different window, a different
grey-level range, other software) and can give different results.

segment_kidney's name and signature are the public interface; everything inside can
change as the methods improve. Needs models/kidney_zones.json (step 3) and, for the
Kidney / Tumor predictions, models/knn_kidney.joblib and models/knn_tumor.joblib (step 4).
"""

from pathlib import Path

import cv2
import numpy as np

import config
from src import phase1_enhancement, phase2_segmentation, phase3_classification

_models_cache = {}


def _load_models_once() -> dict:
    """Read the kidney zones and the two k-NN models from disk the first time, then reuse them."""
    if not _models_cache:
        _models_cache["zones"] = phase2_segmentation.load_zones()
        for label in config.LABELS:
            if config.KNN_MODEL_FILES[label].exists():
                _models_cache[label] = phase3_classification.load_model(label)
    return _models_cache


def read_image(path: str | Path) -> np.ndarray:
    """Read one slice from an .npz file (its raw "hu" values) or a greyscale PNG.

    Inputs:
        path: an .npz slice (format in README.md) or a .png image.
    Outputs:
        2D float32 array of the image's own grey values.
    """
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path) as data:
            return data["hu"].astype(np.float32)
    # np.fromfile + imdecode instead of imread: works with any characters in the path, on every OS.
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"could not read {path} as an image")
    return image.astype(np.float32)


def segment_kidney_with_details(image: np.ndarray | str | Path,
                                pixel_spacing: tuple[float, float] | None = None) -> dict:
    """Run the whole pipeline on one slice and return every result the demo app shows.

    Steps:
        1. Phase 1: contrast stretching to 0-255 (normalised), then anisotropic diffusion
        2. Phase 2: background removal -> Canny edges -> each edge piece closed and
           filled -> opening -> one kidney per side (zones learned from training)
           -> closing + hole filling = the kidney mask
        3. Phase 3: 19 features of the mask -> k-NN predictions for Kidney and Tumor

    Inputs:
        image: raw values of an .npz slice, a normalised PNG array, or a path to either.
        pixel_spacing: (row_mm, col_mm) for the size features. PNGs carry no spacing,
            so config.DEFAULT_PIXEL_SPACING_MM (the training median) is used when None.
    Outputs:
        {"mask": 2D boolean kidney mask, "normalised": 2D uint8, "enhanced": 2D uint8,
         "features": dict of the 19 features,
         "predictions": {"Kidney": 0/1, "Tumor": 0/1} (empty if the models are missing)}
    """
    if isinstance(image, (str, Path)):
        image = read_image(image)
    if pixel_spacing is None:
        pixel_spacing = config.DEFAULT_PIXEL_SPACING_MM
    models = _load_models_once()

    normalised = phase1_enhancement.normalise_by_contrast_stretching(image)
    enhanced = phase1_enhancement.apply_phase1_algorithm(normalised, config.PHASE1_ALGORITHM_FOR_SEGMENTATION)
    body = phase2_segmentation.remove_background(normalised)
    result = phase2_segmentation.segment_slice(enhanced, body, phase2_segmentation.body_geometry(body),
                                               models["zones"], config.FINAL_SEGMENTATION_ALGORITHM)
    features = phase3_classification.image_features(normalised, result["final"], pixel_spacing)

    predictions = {}
    feature_row = np.array([[features[name] for name in phase3_classification.FEATURE_COLUMNS]])
    for label in config.LABELS:
        if label in models:
            predictions[label] = int(models[label].predict(feature_row)[0])
    return {"mask": result["final"], "normalised": normalised, "enhanced": enhanced,
            "features": features, "predictions": predictions}


def segment_kidney(image: np.ndarray | str | Path) -> np.ndarray:
    """Full pipeline for one CT slice: image in, kidney mask out.

    Inputs:
        image: 2D array - the raw values of an .npz slice ("hu") or one of the normalised
               PNGs in sample_test_images/ - or a path to either file. Standard radiology
               orientation (patient's front at the top, patient's right on the image left).
               PNGs from other sources may be scaled differently and give different results.
    Outputs:
        2D boolean mask, same shape as the image, True = kidney (both kidneys).
    """
    return segment_kidney_with_details(image)["mask"]


def plot_contour_overlay(ax, display_image: np.ndarray, predicted_mask: np.ndarray,
                         ground_truth_mask: np.ndarray | None = None, title: str = "") -> None:
    """Draw the slice with the predicted outline in red and the ground truth in green (thin lines).

    Shared by the scripts (example and failure-case figures) and the demo app.

    Inputs:
        ax: a matplotlib Axes to draw on.
        display_image: 2D uint8 normalised slice (0-255).
        predicted_mask: 2D boolean mask (red contour).
        ground_truth_mask: optional 2D boolean mask (green contour).
        title: text above the image (e.g. case, slice and Dice).
    Outputs:
        None (draws on ax).
    """
    ax.imshow(display_image, cmap="gray", vmin=0, vmax=255)
    if ground_truth_mask is not None and ground_truth_mask.any():
        ax.contour(ground_truth_mask, levels=[0.5], colors=config.GROUND_TRUTH_CONTOUR_COLOUR, linewidths=0.9)
    if predicted_mask.any():
        ax.contour(predicted_mask, levels=[0.5], colors=config.PREDICTED_CONTOUR_COLOUR, linewidths=0.9)
    ax.set_title(title, fontsize=8)
    ax.axis("off")
