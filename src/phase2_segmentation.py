"""
phase2_segmentation.py - Phase 2: kidney segmentation with two classical algorithms.

Phase 2 covers:
    0. background removal (preprocessing): separate the patient from the air and
       the scanner table                                  -> remove_background
       zone anchor from the body's own geometry           -> body_geometry
    1. my own structuring element; erosion, dilation, opening, closing, hole
       filling, small-object removal                       -> make_disk_structuring_element,
                                                              erode_mask, dilate_mask, open_mask, close_mask,
                                                              fill_holes, remove_small_objects
    2. two segmentation algorithms from two categories:
         A: basic global thresholding (thresholding category): ONE threshold for
            the whole image, found by the iterative method -> iterative_global_threshold,
                                                              segment_by_global_threshold
         B: Canny edge detection (edge-based category)     -> detect_edges_canny, fill_closed_edge_pieces
    3. one-kidney-per-side rule filter, with position and size zones learned from
       TRAINING ground truth only                          -> learn_kidney_zones, select_kidney_blobs_by_rules
    4. Dice and IoU                                        -> metrics.py
    5. why a slice failed (evaluation only, uses the ground truth) -> explain_segmentation_failure

One slice end to end (segment_slice):
    normalised slice   -> remove_background -> body mask -> body_geometry (anchor for the zones)
    Phase 1 output     -> algorithm A or B -> candidate blobs (after my morphology)
    candidate blobs    -> select_kidney_blobs_by_rules -> closing + hole filling = final mask

Sides: "patient_right" is on the IMAGE LEFT (standard radiology view), and
"patient_left" on the image right.

Textbook references ("Textbook: Ch. N") are to Gonzalez, R. C., & Woods, R. E. (2018).
Digital image processing (4th ed., US edition). Pearson.
"""

import json

import cv2
import numpy as np
from scipy import ndimage
from skimage.feature import canny

import config

SIDES = ("patient_right", "patient_left")
EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)  # a pixel touches all 8 neighbours


# =============================================================================
# 1. My structuring element and the morphology operations
# =============================================================================
def make_disk_structuring_element(radius: int) -> np.ndarray:
    """Build a round (disk) structuring element from the circle equation x^2 + y^2 <= r^2.

    Example, radius 2:
        0 0 1 0 0
        0 1 1 1 0
        1 1 1 1 1
        0 1 1 1 0
        0 0 1 0 0

    A disk treats every direction equally, so it does not bias the kidney outline in
    any direction.

    Inputs:
        radius: disk radius in pixels.
    Outputs:
        (2r+1) x (2r+1) uint8 array of 0/1.
    Textbook: Ch. 9 (Morphological Image Processing) - structuring elements.
    """
    offsets = np.arange(-radius, radius + 1)
    row_offsets, col_offsets = np.meshgrid(offsets, offsets, indexing="ij")
    return (row_offsets ** 2 + col_offsets ** 2 <= radius ** 2).astype(np.uint8)


def erode_mask(mask: np.ndarray, structuring_element: np.ndarray) -> np.ndarray:
    """Erosion: keep a pixel only if the whole SE, centred there, fits inside the mask (shrinks objects).

    OpenCV does the sliding-window work (it is much faster for large SEs); the SE is
    my own array from make_disk_structuring_element. Outside the image counts as background.

    Inputs:  2D boolean mask, SE (0/1 array).
    Outputs: 2D boolean eroded mask.
    Textbook: Ch. 9 - erosion.
    """
    eroded = cv2.erode(mask.astype(np.uint8), structuring_element,
                       borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return eroded.astype(bool)


def dilate_mask(mask: np.ndarray, structuring_element: np.ndarray) -> np.ndarray:
    """Dilation: add a pixel if the SE, centred there, touches the mask (grows objects).

    Inputs:  2D boolean mask, SE (0/1 array).
    Outputs: 2D boolean dilated mask.
    Textbook: Ch. 9 - dilation.
    """
    dilated = cv2.dilate(mask.astype(np.uint8), structuring_element,
                         borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return dilated.astype(bool)


def open_mask(mask: np.ndarray, structuring_element: np.ndarray) -> np.ndarray:
    """Opening = erosion then dilation. Removes parts thinner than the SE and cuts thin bridges.

    Used to disconnect the kidney from organs it touches through a narrow strip
    (liver, spleen, muscle, bowel).

    Inputs:  2D boolean mask, SE.
    Outputs: 2D boolean opened mask.
    Textbook: Ch. 9 - opening.
    """
    return dilate_mask(erode_mask(mask, structuring_element), structuring_element)


def close_mask(mask: np.ndarray, structuring_element: np.ndarray) -> np.ndarray:
    """Closing = dilation then erosion. Fills gaps and notches narrower than the SE.

    The mask is padded with background by the SE's size first, so objects near the
    image border are closed the same way as objects in the middle.

    Inputs:  2D boolean mask, SE.
    Outputs: 2D boolean closed mask.
    Textbook: Ch. 9 - closing.
    """
    pad = structuring_element.shape[0]
    padded = np.pad(mask, pad)
    closed = erode_mask(dilate_mask(padded, structuring_element), structuring_element)
    return closed[pad:-pad, pad:-pad]


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Region filling: fill every hole fully enclosed by the mask (e.g. the darker renal sinus).

    Inputs:  2D boolean mask.
    Outputs: 2D boolean mask with interior holes filled.
    Textbook: Ch. 9 - hole filling.
    """
    return ndimage.binary_fill_holes(mask)


def remove_small_objects(mask: np.ndarray, min_area_px: int = config.MIN_OBJECT_AREA_PX) -> np.ndarray:
    """Delete connected blobs smaller than min_area_px (noise specks, small vessels).

    Inputs:  2D boolean mask, minimum area in pixels (see config).
    Outputs: 2D boolean mask.
    Textbook: Ch. 9 - connected components.
    """
    labelled, _ = ndimage.label(mask, structure=EIGHT_CONNECTED)
    sizes = np.bincount(labelled.ravel())
    big_enough = sizes >= min_area_px
    big_enough[0] = False  # label 0 is the background
    return big_enough[labelled]


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """Return only the biggest connected blob of a mask (an empty mask stays empty).

    Textbook: Ch. 9 - connected components.
    """
    labelled, n_blobs = ndimage.label(mask, structure=EIGHT_CONNECTED)
    if n_blobs == 0:
        return mask.copy()
    sizes = np.bincount(labelled.ravel())
    sizes[0] = 0
    return labelled == sizes.argmax()


# =============================================================================
# 2. Basic global thresholding (one threshold, iterative method)
# =============================================================================
def iterative_global_threshold(values: np.ndarray,
                               tolerance: float = config.GLOBAL_THRESHOLD_TOLERANCE) -> float:
    """Find ONE global threshold T with the basic iterative method.

        1. start with T = the mean grey level
        2. split the pixels into G1 (> T) and G2 (<= T)
        3. new T = (mean of G1 + mean of G2) / 2
        4. repeat 2-3 until T changes by less than `tolerance`

    T settles halfway between the means of the darker and the brighter group.
    It is a single threshold for the whole image (not several thresholds, and not
    a different threshold for each part of the image).

    Inputs:
        values: 1D array of the grey levels to split (e.g. the pixels inside the body).
        tolerance: stop when T moves by less than this (grey levels).
    Outputs:
        The threshold T (float).
    Textbook: Ch. 10 (Image Segmentation) - basic global thresholding.
    """
    values = values.astype(np.float64)
    threshold = values.mean()
    while True:
        brighter, darker = values[values > threshold], values[values <= threshold]
        if brighter.size == 0 or darker.size == 0:
            return float(threshold)  # flat image: nothing to split
        new_threshold = (brighter.mean() + darker.mean()) / 2
        if abs(new_threshold - threshold) < tolerance:
            return float(new_threshold)
        threshold = new_threshold


def remove_background(normalised_image: np.ndarray) -> np.ndarray:
    """Background removal (preprocessing): find the patient's body, so air and the table are ignored.

    The air around the patient is far darker than any tissue, so one global
    threshold of the normalised slice separates them. The scanner table is a separate,
    smaller blob, so only the largest blob is kept. Holes inside it (gas in the bowel)
    are filled, so the body is one solid region.

    This is a preprocessing step that limits where segmentation looks; the kidney
    segmentation itself is done afterwards by algorithm A or B.

    Inputs:
        normalised_image: 2D uint8 normalised slice (Phase 1 contrast stretching).
    Outputs:
        2D boolean body mask.
    Textbook: Ch. 10 - basic global thresholding; Ch. 9 - connected components, hole filling.
    """
    threshold = iterative_global_threshold(normalised_image.ravel())
    return fill_holes(keep_largest_component(normalised_image > threshold))


def body_geometry(body_mask: np.ndarray) -> dict:
    """The anchor for the kidney zones, from the body's own shape (no bone detection).

        midline_col = halfway between the body's left and right edges (where the spine is)
        back_row    = the body's lowest row (its back, since the front is at the top)
        width       = body width in pixels (used to scale positions, so patient size cancels out)
        area        = body area in pixels (used to scale sizes)

    Inputs:
        body_mask: from remove_background.
    Outputs:
        dict with "midline_col", "back_row", "width", "area".
    """
    rows, cols = np.nonzero(body_mask)
    return {
        "midline_col": float(cols.min() + cols.max()) / 2,
        "back_row": float(rows.max()),
        "width": float(cols.max() - cols.min() + 1),
        "area": float(rows.size),
    }


def segment_by_global_threshold(enhanced_image: np.ndarray, body_mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Algorithm A (thresholding): ONE global threshold of the Phase 1 output, inside the body.

    The threshold comes from the iterative method on the grey levels inside the body.
    Contrast-enhanced kidney is on the bright side of it - but so are the liver,
    spleen, muscle and bowel wall. My morphology then cuts the kidney away from the
    organs it touches, and the rule filter keeps one blob per side.

    Inputs:
        enhanced_image: 2D uint8 Phase 1 output.
        body_mask: from remove_background.
    Outputs:
        (raw mask = bright side inside the body, threshold T).
    Textbook: Ch. 10 (Image Segmentation) - basic global thresholding.
    """
    threshold = iterative_global_threshold(enhanced_image[body_mask])
    return (enhanced_image > threshold) & body_mask, threshold


# =============================================================================
# 3. Canny edge detection
# =============================================================================
def detect_edges_canny(enhanced_image: np.ndarray, body_mask: np.ndarray,
                       sigma: float = config.CANNY_SIGMA,
                       low_threshold: float = config.CANNY_LOW_THRESHOLD,
                       high_threshold: float = config.CANNY_HIGH_THRESHOLD) -> np.ndarray:
    """Algorithm B (edge-based): Canny edge map inside the body.

    Canny's four steps:
        1. Gaussian smoothing with `sigma` (part of the detector: it sets the scale of
           the edges found - bigger sigma = only broader, stronger edges)
        2. gradient magnitude and direction (Sobel)
        3. non-maximum suppression: keep only the ridge of each edge, 1 pixel wide
        4. hysteresis: pixels above `high_threshold` start an edge; it is followed
           through pixels above `low_threshold`, so weak parts of a strong outline are kept

    The body is eroded by a few pixels first so the skin/air border (the strongest
    edge in the slice) is not reported.

    Inputs:
        enhanced_image: 2D uint8 Phase 1 output.
        body_mask: from remove_background.
        sigma, low_threshold, high_threshold: see config (CANNY_*); thresholds are
            gradient magnitudes in grey levels per pixel.
    Outputs:
        2D boolean edge map (1-pixel-wide lines).
    Textbook: Ch. 10 (Image Segmentation) - the Canny edge detector.
    Reference:
        Canny, J. (1986). A computational approach to edge detection. IEEE Transactions
        on Pattern Analysis and Machine Intelligence, 8(6), 679-698.
    """
    inside_body = erode_mask(body_mask, make_disk_structuring_element(config.BODY_EDGE_MARGIN_PX))
    return canny(enhanced_image.astype(np.float64), sigma=sigma, low_threshold=low_threshold,
                 high_threshold=high_threshold, mask=inside_body)


def fill_closed_edge_pieces(edges: np.ndarray,
                            closing_radius: int = config.CANNY_PIECE_CLOSING_RADIUS) -> np.ndarray:
    """Turn edge lines into regions: close each edge piece with my disk, then fill its inside.

    An organ outline from Canny is rarely a perfectly closed curve. The kidney's is
    open on purpose: where the vessels and ureter enter (the hilum) there is a gap.
    Closing each connected edge piece with a disk bridges gaps narrower than about
    twice the radius; hole filling then turns the closed outline into a solid region.

    Each piece is closed ON ITS OWN. Closing the whole edge map at once would join
    neighbouring organs' outlines into one network and fill the entire abdomen.

    closing_radius = 0 means no closing: only outlines that are already closed get filled.

    Inputs:
        edges: 2D boolean edge map from detect_edges_canny.
        closing_radius: disk radius in pixels (config.CANNY_PIECE_CLOSING_RADIUS).
    Outputs:
        2D boolean mask: the union of all filled edge pieces (the candidate regions).
    Textbook: Ch. 9 (Morphological Image Processing) - closing, hole filling, connected components.
    """
    labelled, _ = ndimage.label(edges, structure=EIGHT_CONNECTED)
    structuring_element = make_disk_structuring_element(closing_radius) if closing_radius > 0 else None
    margin = closing_radius + 2  # room around each piece for the disk
    filled = np.zeros(edges.shape, dtype=bool)

    for piece_label, box in enumerate(ndimage.find_objects(labelled), start=1):
        # Work in a small box around the piece (much faster than the whole slice).
        row0, row1 = max(box[0].start - margin, 0), min(box[0].stop + margin, edges.shape[0])
        col0, col1 = max(box[1].start - margin, 0), min(box[1].stop + margin, edges.shape[1])
        piece = labelled[row0:row1, col0:col1] == piece_label
        if structuring_element is not None:
            piece = close_mask(piece, structuring_element)
        filled[row0:row1, col0:col1] |= fill_holes(piece)
    return filled


# =============================================================================
# 4. Kidney zones learned from TRAINING ground truth
# =============================================================================
def kidney_position(blob_mask: np.ndarray, geometry: dict) -> dict:
    """Where a blob sits in the body, scaled by body width (so patient size cancels out).

        dx   = (blob column - body midline) / body width   (negative = image left = patient's right)
        dy   = (blob row    - body back edge) / body width (negative = in front of the back)
        area = blob pixels / body pixels
    """
    rows, cols = np.nonzero(blob_mask)
    dx = (cols.mean() - geometry["midline_col"]) / geometry["width"]
    return {
        "dx": dx,
        "dy": (rows.mean() - geometry["back_row"]) / geometry["width"],
        "area": rows.size / geometry["area"],
        "side": SIDES[0] if dx < 0 else SIDES[1],
    }


def ground_truth_kidney_per_side(ground_truth: np.ndarray, geometry: dict) -> dict:
    """The largest ground-truth kidney piece on each side of the body midline (None if that side has none)."""
    column_index = np.indices(ground_truth.shape)[1]
    on_patient_right = column_index < geometry["midline_col"]
    result = {}
    for side, side_zone in zip(SIDES, [on_patient_right, ~on_patient_right]):
        piece = keep_largest_component(ground_truth & side_zone)
        result[side] = piece if piece.sum() >= config.MIN_OBJECT_AREA_PX else None
    return result


def learn_kidney_zones(training_slices: list[dict]) -> dict:
    """Learn, from TRAINING ground truth only, where and how big a kidney usually is on each side.

    For each side: the kidney positions (dx, dy) and sizes (area) over all training
    slices; the zone is their min..max, widened by config.ZONE_MARGIN_FRACTION of the
    range at each end. Also the median position and its spread, used to rank blobs.

    Ground truth is used only here, to learn the zones - never when segmenting a slice.

    Inputs:
        training_slices: dicts with "ground_truth" and "geometry" (from body_geometry).
    Outputs:
        {"sides": {side: {"n_training_kidneys", "dx_min", "dx_max", "dy_min", "dy_max",
                          "area_min", "area_max", "dx_median", "dy_median", "dx_std", "dy_std",
                          "log_area_median", "log_area_std"}}}
    """
    positions = {side: [] for side in SIDES}
    for slice_data in training_slices:
        for side, piece in ground_truth_kidney_per_side(slice_data["ground_truth"], slice_data["geometry"]).items():
            if piece is not None:
                positions[side].append(kidney_position(piece, slice_data["geometry"]))

    zones = {"sides": {}}
    for side in SIDES:
        values = {key: np.array([p[key] for p in positions[side]]) for key in ("dx", "dy", "area")}
        zone = {"n_training_kidneys": len(positions[side])}
        for key in ("dx", "dy", "area"):
            low, high = values[key].min(), values[key].max()
            margin = config.ZONE_MARGIN_FRACTION * (high - low)
            zone[f"{key}_min"] = float(max(low - margin, 0) if key == "area" else low - margin)
            zone[f"{key}_max"] = float(high + margin)
        zone.update({"dx_median": float(np.median(values["dx"])), "dy_median": float(np.median(values["dy"])),
                     "dx_std": float(values["dx"].std()), "dy_std": float(values["dy"].std()),
                     "log_area_median": float(np.median(np.log(values["area"]))),
                     "log_area_std": float(np.log(values["area"]).std())})
        zones["sides"][side] = zone
    return zones


def save_zones(zones: dict) -> None:
    """Write the learned zones to config.SEGMENTATION_ZONES_FILE (models/kidney_zones.json)."""
    config.SEGMENTATION_ZONES_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.SEGMENTATION_ZONES_FILE.write_text(json.dumps(zones, indent=2), encoding="utf-8")


def load_zones() -> dict:
    """Read the zones written by scripts/step3_compare_segmentation.py."""
    return json.loads(config.SEGMENTATION_ZONES_FILE.read_text(encoding="utf-8"))


# =============================================================================
# 5. Rule filter: one kidney blob per side
# =============================================================================
def distance_from_usual_kidney(position: dict, zone: dict) -> float:
    """How unusual a blob's position and size are, in training standard deviations (0 = typical)."""
    return float(np.sqrt(((position["dx"] - zone["dx_median"]) / zone["dx_std"]) ** 2
                         + ((position["dy"] - zone["dy_median"]) / zone["dy_std"]) ** 2
                         + ((np.log(position["area"]) - zone["log_area_median"]) / zone["log_area_std"]) ** 2))


def select_kidney_blobs_by_rules(candidate_mask: np.ndarray, geometry: dict, zones: dict,
                                 pick: str = config.RULE_FILTER_PICK) -> np.ndarray:
    """Keep at most one blob per side of the body: the most kidney-like one.

    A blob is allowed on a side only if its position (dx, dy) and its area lie inside
    that side's zone learned from training. Among the allowed blobs, keep:
        pick = "largest": the largest one (the kidney is the biggest structure in its
                          zone; bowel loops, vessels and fat pockets there are smaller)
        pick = "closest": the one closest to the usual kidney position and size

    Inputs:
        candidate_mask: 2D boolean mask (may hold many blobs).
        geometry: from body_geometry.  zones: from learn_kidney_zones.
        pick: "largest" or "closest" (config.RULE_FILTER_PICK, chosen on training).
    Outputs:
        2D boolean mask with at most two blobs.
    """
    labelled, n_blobs = ndimage.label(candidate_mask, structure=EIGHT_CONNECTED)
    best_per_side = {side: (np.inf, None) for side in SIDES}
    if n_blobs == 0:
        return np.zeros(candidate_mask.shape, dtype=bool)

    # Centroid and size of every blob in one pass (same numbers as kidney_position, blob by blob).
    blob_labels = np.arange(1, n_blobs + 1)
    centroids = ndimage.center_of_mass(candidate_mask, labelled, blob_labels)
    areas = np.bincount(labelled.ravel())[1:]

    for blob_label, (centre_row, centre_col), area in zip(blob_labels, centroids, areas):
        dx = (centre_col - geometry["midline_col"]) / geometry["width"]
        position = {"dx": dx, "dy": (centre_row - geometry["back_row"]) / geometry["width"],
                    "area": area / geometry["area"], "side": SIDES[0] if dx < 0 else SIDES[1]}
        zone = zones["sides"][position["side"]]
        inside_zone = (zone["dx_min"] <= position["dx"] <= zone["dx_max"]
                       and zone["dy_min"] <= position["dy"] <= zone["dy_max"]
                       and zone["area_min"] <= position["area"] <= zone["area_max"])
        if not inside_zone:
            continue
        # Lower score = better: minus the area for "largest", the distance for "closest".
        score = -position["area"] if pick == "largest" else distance_from_usual_kidney(position, zone)
        if score < best_per_side[position["side"]][0]:
            best_per_side[position["side"]] = (score, blob_label)

    keep_labels = [label for _, label in best_per_side.values() if label is not None]
    return np.isin(labelled, keep_labels)


# =============================================================================
# 6. One slice end to end
# =============================================================================
def finish_kidney_blobs(kept: np.ndarray, closing_radius: int = config.FINAL_CLOSING_RADIUS) -> np.ndarray:
    """Last morphology step on the kept kidney blobs: closing (smooth small notches) then hole filling."""
    return fill_holes(close_mask(kept, make_disk_structuring_element(closing_radius)))


def segment_slice(enhanced_image: np.ndarray, body_mask: np.ndarray, geometry: dict, zones: dict,
                  algorithm: str, use_morphology: bool = True, **settings) -> dict:
    """Run algorithm A ("global_threshold") or B ("canny") on one slice, keeping every stage.

    With morphology (the real pipeline):
        A: threshold -> opening (disk) -> small objects removed -> rule filter -> closing + hole filling
        B: Canny edges -> each edge piece closed (disk) and filled -> opening (disk)
           -> small objects removed -> rule filter -> closing + hole filling
    Without morphology (to measure what the morphology adds): no structuring-element
    step at all - A's threshold mask, or B's edge pieces filled without closing (hole
    filling only, since edges are lines, not regions), go straight to the rule filter.

    Inputs:
        enhanced_image: 2D uint8 Phase 1 output.
        body_mask, geometry: from remove_background and body_geometry.
        zones: from learn_kidney_zones.
        algorithm: "global_threshold" or "canny".
        use_morphology: False to skip every structuring-element step.
        settings: optional overrides of the config values - opening_radius, sigma,
            low_threshold, high_threshold, closing_radius, pick.
    Outputs:
        dict with "steps" (named intermediate masks, in order), "candidates" (what the
        rule filter chooses from), "final" (the kidney mask), and "threshold" (A) or
        "edges" (B).
    """
    pick = settings.get("pick", config.RULE_FILTER_PICK)
    result = {"steps": {}}

    if algorithm == "global_threshold":
        raw, threshold = segment_by_global_threshold(enhanced_image, body_mask)
        result["threshold"] = threshold
        result["steps"]["1 global threshold (bright side)"] = raw
        if use_morphology:
            radius = settings.get("opening_radius", config.GLOBAL_OPENING_RADIUS)
            opened = open_mask(raw, make_disk_structuring_element(radius)) if radius > 0 else raw
            result["steps"][f"2 opening (disk r = {radius})"] = opened
            candidates = remove_small_objects(opened)
            result["steps"]["3 small objects removed"] = candidates
        else:
            candidates = raw
    elif algorithm == "canny":
        edges = detect_edges_canny(enhanced_image, body_mask,
                                   settings.get("sigma", config.CANNY_SIGMA),
                                   settings.get("low_threshold", config.CANNY_LOW_THRESHOLD),
                                   settings.get("high_threshold", config.CANNY_HIGH_THRESHOLD))
        result["edges"] = edges
        result["steps"]["1 Canny edges"] = edges
        if use_morphology:
            closing_radius = settings.get("closing_radius", config.CANNY_PIECE_CLOSING_RADIUS)
            regions = fill_closed_edge_pieces(edges, closing_radius)
            result["steps"][f"2 each edge piece closed (disk r = {closing_radius}) + filled"] = regions
            radius = settings.get("opening_radius", config.CANNY_OPENING_RADIUS)
            opened = open_mask(regions, make_disk_structuring_element(radius)) if radius > 0 else regions
            result["steps"][f"3 opening (disk r = {radius})"] = opened
            candidates = remove_small_objects(opened)
            result["steps"]["4 small objects removed"] = candidates
        else:
            candidates = fill_closed_edge_pieces(edges, closing_radius=0)
            result["steps"]["2 closed outlines filled (no closing)"] = candidates
    else:
        raise ValueError('algorithm must be "global_threshold" or "canny"')

    kept = select_kidney_blobs_by_rules(candidates, geometry, zones, pick)
    step_number = len(result["steps"]) + 1
    result["steps"][f"{step_number} one kidney per side (rule filter)"] = kept
    if use_morphology:
        kept = finish_kidney_blobs(kept)
        result["steps"][f"{step_number + 1} closing + holes filled (final)"] = kept
    result["candidates"] = candidates
    result["final"] = kept
    return result


# =============================================================================
# 7. Explaining failures (evaluation only - uses the ground truth)
# =============================================================================
def explain_segmentation_failure(result: dict, ground_truth: np.ndarray, label_map: np.ndarray,
                                 geometry: dict, algorithm: str) -> list[tuple[str, str]]:
    """Rule-based reasons why a predicted mask disagrees with the ground truth.

    For EVALUATION only: it compares the result with the ground truth after the
    segmentation is finished, and is never used to segment.

    Checks, in order: nothing kept; for each side, a kidney missed (and at which
    stage it was lost) or a blob kept where there is no kidney; then, if both sides are
    right, leakage (precision < 75%), under-segmentation (recall < 75%; flagged as
    tumour/cyst when most missed pixels are lesion), otherwise boundary disagreement.

    Inputs:
        result: from segment_slice (with "final", "candidates", "steps").
        ground_truth: 2D boolean kidney mask.  label_map: KiTS labels 0-3.
        geometry: from body_geometry.  algorithm: "global_threshold" or "canny".
    Outputs:
        List of (category, explanation) pairs; the first is the primary reason.
        Categories: "nothing kept", "below the threshold", "removed by the opening",
        "outline not closed", "wrong blob picked", "merged with a neighbour",
        "false kidney", "leak", "lesion not captured", "under-segmented",
        "boundary disagreement".
    """
    predicted = result["final"]
    truth_by_side = ground_truth_kidney_per_side(ground_truth, geometry)
    on_patient_right = np.indices(ground_truth.shape)[1] < geometry["midline_col"]
    side_names = {"patient_right": "right", "patient_left": "left"}

    if not predicted.any():
        return [("nothing kept", "nothing kept: no candidate inside the learned position/size zone")]

    reasons = []
    for side, side_zone in zip(SIDES, [on_patient_right, ~on_patient_right]):
        name = side_names[side]
        predicted_side, truth_side = predicted & side_zone, truth_by_side[side]
        if truth_side is None:
            if predicted_side.sum() >= config.MIN_OBJECT_AREA_PX:
                reasons.append(("false kidney", f"false {name} kidney (no kidney on this side)"))
            continue
        if (predicted_side & truth_side).sum() / truth_side.sum() >= 0.1:
            continue  # this side's kidney was found
        in_candidates = (result["candidates"] & truth_side).sum() / truth_side.sum()
        if algorithm == "global_threshold" and \
                (result["steps"]["1 global threshold (bright side)"] & truth_side).sum() / truth_side.sum() < 0.5:
            reasons.append(("below the threshold", f"missed {name} kidney: mostly below the threshold"))
        elif in_candidates < 0.5:
            if algorithm == "canny":
                reasons.append(("outline not closed", f"missed {name} kidney: outline not closed / filled"))
            else:
                reasons.append(("removed by the opening", f"missed {name} kidney: removed by the opening"))
        elif predicted_side.any():
            reasons.append(("wrong blob picked", f"missed {name} kidney: another blob in the zone was picked"))
        else:
            reasons.append(("merged with a neighbour",
                            f"missed {name} kidney: merged with a neighbour, outside the size/position zone"))
    if reasons:
        return reasons

    overlap = (predicted & ground_truth).sum()
    precision, recall = overlap / predicted.sum(), overlap / ground_truth.sum()
    if precision < 0.75:
        return [("leak", f"leaked into neighbouring tissue (precision {precision:.0%})")]
    if recall < 0.75:
        missed_labels = label_map[ground_truth & ~predicted]
        if np.isin(missed_labels, (config.TUMOUR_LABEL, config.CYST_LABEL)).mean() > 0.5:
            return [("lesion not captured", f"tumour/cyst not captured, different intensity (recall {recall:.0%})")]
        return [("under-segmented", f"under-segmented (recall {recall:.0%})")]
    return [("boundary disagreement", f"boundary disagreement (precision {precision:.0%}, recall {recall:.0%})")]
