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

For a program that works in the mirrored orientation (patient's right on the image's
right), run_in_shared_orientation(image) takes a slice in that orientation and returns
every image, mask and score of the pipeline in it, and read_slice_in_shared_orientation(path)
reads one of my slices already mirrored (see the end of this file).

segment_kidney's name and signature are the public interface; everything inside can
change as the methods improve. segment_kidney needs models/kidney_zones.json (step 3);
segment_kidney_with_details also uses models/knn_has_kidney.joblib and
models/knn_has_tumor.joblib (scripts/phase3_train_classifier.py) for its predictions.
"""

import re
from pathlib import Path

import cv2
import numpy as np

import config
from src import metrics, phase1_enhancement, phase2_segmentation, phase3_classification

_cache = {}


def _zones() -> dict:
    """The kidney zones (step 3), read from disk the first time, then reused."""
    if "zones" not in _cache:
        _cache["zones"] = phase2_segmentation.load_zones()
    return _cache["zones"]


def _classifiers() -> dict:
    """The trained k-NN models, read from disk the first time, then reused (empty if missing)."""
    if "classifiers" not in _cache:
        _cache["classifiers"] = phase3_classification.load_classifiers()
    return _cache["classifiers"]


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


def run_phases_1_and_2(image: np.ndarray) -> dict:
    """Phase 1 and Phase 2 on one slice: the kidney mask and the images on the way.

    Steps:
        1. Phase 1: contrast stretching to 0-255 (normalised), then the bilateral filter
        2. Phase 2: background removal -> Canny edges -> each edge piece closed and
           filled -> opening -> one kidney per side (zones learned from training)
           -> closing + hole filling = the kidney mask

    Inputs:
        image: 2D array - raw values of an .npz slice or a normalised PNG.
    Outputs:
        {"mask": 2D boolean kidney mask, "normalised": 2D uint8, "enhanced": 2D uint8}
    """
    normalised = phase1_enhancement.normalise_by_contrast_stretching(image)
    enhanced = phase1_enhancement.apply_phase1_algorithm(normalised, config.PHASE1_ALGORITHM_FOR_SEGMENTATION)
    body = phase2_segmentation.remove_background(normalised)
    result = phase2_segmentation.segment_slice(enhanced, body, phase2_segmentation.body_geometry(body),
                                               _zones(), config.FINAL_SEGMENTATION_ALGORITHM)
    return {"mask": result["final"], "normalised": normalised, "enhanced": enhanced}


def segment_kidney_with_details(image: np.ndarray | str | Path) -> dict:
    """Run the whole pipeline on one slice and return every result the demo app shows.

    Steps:
        1-2. Phases 1 and 2 (run_phases_1_and_2) -> the kidney mask
        3.   Phase 3: the 30 shared features (shape, GLCM, grey-level statistics) of the mask,
             measured on the whole slice stretched to 0-255 (shared_features.to_grey), with
             the image and mask mirrored into the shared orientation -> k-NN predictions
             for has_kidney and has_tumor (models selected the features by name)

    Inputs:
        image: raw values of an .npz slice, a normalised PNG array, or a path to either.
               For a PNG the features are measured on the PNG's 8-bit grey levels, which
               to_grey stretches again, so they can differ by a few percent from the .npz's
               (the mask is identical; on the 24 sample test PNGs the predictions were too).
    Outputs:
        {"mask": 2D boolean kidney mask, "normalised": 2D uint8, "enhanced": 2D uint8,
         "features": dict of the 30 shared features,
         "predictions": {"has_kidney": 0/1, "has_tumor": 0/1} (empty if the models are missing)}
    """
    if isinstance(image, (str, Path)):
        image = read_image(image)
    result = run_phases_1_and_2(image)
    features = phase3_classification.image_feature_values(image, result["mask"])
    predictions = phase3_classification.predict_labels(_classifiers(), features)
    return {**result, "features": features, "predictions": predictions}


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
    if isinstance(image, (str, Path)):
        image = read_image(image)
    return run_phases_1_and_2(image)["mask"]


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


# =============================================================================
# Shared orientation: for a program that shows several pipelines on the same slice
# =============================================================================
# My slices use the standard radiology view: patient's front at the top, patient's RIGHT
# on the image's LEFT. The shared orientation is the same view mirrored left-right
# (patient's right on the image's RIGHT): what nibabel's as_closest_canonical, then
# transpose(1, 0, 2) and flip(axis=0), gives. The two functions below let another program
# work entirely in the shared orientation: images go in and come out mirrored, and the
# pipeline in between is the unchanged one above.

# The two Phase 2 algorithms, in the order they are reported (A, then B = final).
PHASE2_ALGORITHMS = ["global_threshold", "canny"]


def mirror_left_right(image: np.ndarray) -> np.ndarray:
    """Mirror an image left-right: converts between my orientation and the shared one.

    Mirroring twice gives the original back, so the same function converts both ways.

    Inputs:
        image: 2D array (slice, mask or label map).
    Outputs:
        The same array mirrored left-right (same shape and type).
    """
    return np.fliplr(image)


def read_slice_in_shared_orientation(path: str | Path) -> dict:
    """Read one of my slices (.npz, or a normalised PNG with its _mask.png) in the shared orientation.

    Inputs:
        path: an .npz slice (format in README.md) or a normalised PNG from
              sample_training_images/ or sample_test_images/.
    Outputs:
        {"image": 2D raw values (.npz) or 0-255 grey values (PNG),
         "ground_truth": 2D bool whole-kidney mask (labels 1+2+3), or None if there is none,
         "label_map": 2D KiTS labels 0-3 (.npz only, else None),
         "case_id", "slice_index": my own numbers (from the file, or the file name)}
        Every 2D array is mirrored into the shared orientation.
    """
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path) as data:
            return {
                "image": mirror_left_right(data["hu"].astype(np.float32)),
                "ground_truth": mirror_left_right(data["kidney_mask"].astype(bool)),
                "label_map": mirror_left_right(data["label_map"]),
                "case_id": int(data["case_id"]),
                "slice_index": int(data["slice_index"]),
            }
    # A PNG: the ground truth, if any, is the matching *_mask.png next to it.
    mask_path = path.with_name(path.stem + "_mask.png")
    numbers = re.match(r"case_(\d+)_slice_(\d+)", path.stem)
    return {
        "image": mirror_left_right(read_image(path)),
        "ground_truth": mirror_left_right(read_image(mask_path) > 127) if mask_path.exists() else None,
        "label_map": None,
        "case_id": int(numbers.group(1)) if numbers else None,
        "slice_index": int(numbers.group(2)) if numbers else None,
    }


def run_in_shared_orientation(image: np.ndarray | str | Path,
                              ground_truth: np.ndarray | None = None) -> dict:
    """Every picture and number of the pipeline for one slice given in the SHARED orientation.

    Steps:
        1. mirror the slice into my orientation
        2. Phase 1: contrast stretching (normalised), then each of the six algorithms on the
           normalised slice (never chained); the chosen one (bilateral) goes on to Phase 2
        3. background removal: one global threshold of the normalised slice -> largest
           region with its holes filled = the body
        4. Phase 2: both algorithms, every step kept, with and without the morphology
        5. Phase 3: the 30 shared features of the final mask and the k-NN predictions
           (image_feature_values measures them in the shared orientation itself)
        6. with a ground truth: PSNR and CNR of every Phase 1 output, Dice and IoU of both
           algorithms, measured with the same functions as the results tables
        7. mirror every image and mask back into the shared orientation
    The final mask is the same as segment_kidney's (mirrored), and the features and
    predictions are the same as segment_kidney_with_details'.

    Inputs:
        image: 2D array in the SHARED orientation - the raw values of an .npz slice or a
               normalised PNG - or a path to a file stored in the shared orientation.
        ground_truth: optional 2D boolean whole-kidney mask (labels 1+2+3), in the shared
               orientation. Without it, "scores" is None.
    Outputs (every 2D array in the shared orientation):
        "normalised": uint8, the Phase 1 input
        "normalisation_limits": (lowest, highest) value of the slice, mapped to 0 and 255
        "phase1": {algorithm: uint8 output} for the six algorithms (config.PHASE1_ALGORITHMS)
        "phase1_choice": the algorithm whose output goes to Phase 2 ("bilateral")
        "spectra": {"normalised", "gaussian_lowpass", "homomorphic": log-magnitude DFT spectrum}
        "body_before_cleanup": the global threshold of the normalised slice (bool)
        "body": the body mask after keeping the largest region and filling its holes (bool)
        "segmentation": {"global_threshold" / "canny": {
                            "steps": {step name: bool mask, in order},
                            "final": bool mask,
                            "final_without_morphology": bool mask (no structuring-element step),
                            "threshold": the global threshold value (global_threshold only)}}
        "final_algorithm": "canny"
        "mask": the final kidney mask (bool)
        "features": the 30 shared features; "predictions": {"has_kidney": 0/1, "has_tumor": 0/1}
        "scores": None, or {"phase1": {"normalised_input" or algorithm: {"psnr", "cnr"}},
                            "segmentation": {algorithm: {"dice", "iou", "dice_without_morphology",
                                                         "iou_without_morphology"}}}
                  PSNR compares each output with the normalised slice (None for the input itself);
                  CNR is kidney vs a ring around it (config.CNR_BACKGROUND_RING_PX).
    """
    if isinstance(image, (str, Path)):
        image = read_image(image)
    raw = mirror_left_right(np.asarray(image, dtype=np.float32))            # 1. into my orientation
    truth = None if ground_truth is None else mirror_left_right(np.asarray(ground_truth, dtype=bool))

    # 2. Phase 1: the six algorithms, each on the normalised slice.
    normalised = phase1_enhancement.normalise_by_contrast_stretching(raw)
    phase1 = {name: phase1_enhancement.apply_phase1_algorithm(normalised, name) for name in config.PHASE1_ALGORITHMS}
    enhanced = phase1[config.PHASE1_ALGORITHM_FOR_SEGMENTATION]

    # 3. Background removal (the same steps as phase2_segmentation.remove_background).
    body_threshold = phase2_segmentation.iterative_global_threshold(normalised.ravel())
    body = phase2_segmentation.remove_background(normalised)
    geometry = phase2_segmentation.body_geometry(body)

    # 4. Phase 2: both algorithms, with every step, and without the morphology for comparison.
    segmentation = {}
    for algorithm in PHASE2_ALGORITHMS:
        result = phase2_segmentation.segment_slice(enhanced, body, geometry, _zones(), algorithm)
        without = phase2_segmentation.segment_slice(enhanced, body, geometry, _zones(), algorithm,
                                                    use_morphology=False)
        segmentation[algorithm] = {"steps": result["steps"], "final": result["final"],
                                   "final_without_morphology": without["final"],
                                   "threshold": result.get("threshold")}
    final_mask = segmentation[config.FINAL_SEGMENTATION_ALGORITHM]["final"]

    # 5. Phase 3: the raw slice and mask are in my orientation here, as image_feature_values expects.
    features = phase3_classification.image_feature_values(raw, final_mask)
    predictions = phase3_classification.predict_labels(_classifiers(), features)

    # 6. Scores, with the same functions as the results tables.
    scores = None
    if truth is not None and truth.any():
        ring = metrics.make_background_ring(truth, config.CNR_BACKGROUND_RING_PX)
        scores = {"phase1": {"normalised_input": {"psnr": None, "cnr": metrics.cnr(normalised, truth, ring)}},
                  "segmentation": {}}
        for name, output in phase1.items():
            scores["phase1"][name] = {"psnr": metrics.psnr(normalised, output), "cnr": metrics.cnr(output, truth, ring)}
        for algorithm, masks in segmentation.items():
            scores["segmentation"][algorithm] = {
                "dice": metrics.dice_coefficient(masks["final"], truth),
                "iou": metrics.iou_score(masks["final"], truth),
                "dice_without_morphology": metrics.dice_coefficient(masks["final_without_morphology"], truth),
                "iou_without_morphology": metrics.iou_score(masks["final_without_morphology"], truth),
            }

    # 7. Everything back into the shared orientation (spectra are computed on the mirrored images).
    shared_normalised = mirror_left_right(normalised)
    shared_phase1 = {name: mirror_left_right(output) for name, output in phase1.items()}
    shared_segmentation = {
        algorithm: {"steps": {step: mirror_left_right(mask) for step, mask in masks["steps"].items()},
                    "final": mirror_left_right(masks["final"]),
                    "final_without_morphology": mirror_left_right(masks["final_without_morphology"]),
                    "threshold": masks["threshold"]}
        for algorithm, masks in segmentation.items()}
    return {
        "normalised": shared_normalised,
        "normalisation_limits": (float(raw.min()), float(raw.max())),
        "phase1": shared_phase1,
        "phase1_choice": config.PHASE1_ALGORITHM_FOR_SEGMENTATION,
        "spectra": {"normalised": phase1_enhancement.dft_log_magnitude_spectrum(shared_normalised),
                    "gaussian_lowpass": phase1_enhancement.dft_log_magnitude_spectrum(shared_phase1["gaussian_lowpass"]),
                    "homomorphic": phase1_enhancement.dft_log_magnitude_spectrum(shared_phase1["homomorphic"])},
        "body_before_cleanup": mirror_left_right(normalised > body_threshold),
        "body": mirror_left_right(body),
        "segmentation": shared_segmentation,
        "final_algorithm": config.FINAL_SEGMENTATION_ALGORITHM,
        "mask": shared_segmentation[config.FINAL_SEGMENTATION_ALGORITHM]["final"],
        "features": features,
        "predictions": predictions,
        "scores": scores,
    }
