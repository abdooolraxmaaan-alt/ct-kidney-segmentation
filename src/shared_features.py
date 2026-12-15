"""
shared_features.py - the shared Phase 3 feature function: one row of 38 columns per image.

Shared Phase 3 feature function, written by a teammate, Suhail (github.com/suhaill7), and used
unchanged by every group member so each feature column means the same thing. Copied from his
repository at commit ae323f9.

Sources (github.com/suhaill7/kidney-segmentation, commit ae323f9):
    phase3_classify.py - the column lists, the GLCM settings and the six feature functions
                         (shape_features ... make_row)
    get_my_images.py   - to_grey (the whole-slice 0.5-99.5 percentile stretch to 0-255)
Every line below the imports is copied character for character, except MEMBER: it is
make_row's default member name, so it holds my name instead of his. His classifier,
extract() and zero_rows() are not copied.

One row (COLUMNS, in this order):
    ID       member, organ, case, slice
    LABELS   has_kidney, has_tumor                          (1 = yes, 0 = no)
    SHAPE    area, perimeter_area_ratio, compactness, circularity, eccentricity, solidity (pixels)
    GLCM     energy / contrast / homogeneity / correlation / entropy x 0, 45, 90, 135 degrees
             (32 grey levels, distance 1, only pixel pairs with BOTH pixels inside the mask)
    STATS    mean, variance, skewness, kurtosis of the grey levels inside the mask (no HU)
    EXTRA    split, image_id
Features are measured on the predicted mask, on the grey image from to_grey (no extra
stretching inside the mask). Two kidneys on a slice -> each is measured on its own and the
two are averaged. Empty mask -> every feature is 0.

References: GLCM - Haralick, Shanmugam & Dinstein (1973), IEEE SMC 3(6), 610-621;
shape descriptors and statistical moments - Gonzalez & Woods (2018), Ch. 12.
"""
import numpy as np
from scipy.stats import kurtosis, skew
from skimage.feature import graycoprops
from skimage.measure import label, regionprops

# make_row's default member and organ. His file has his own name here - the one line that differs.
MEMBER, ORGAN = "Abdul", "kidney"
LEVELS = 32                                   # GLCM grey levels (shared rule)
DISTANCE = 1                                  # GLCM pixel distance (shared rule)
# offsets (row step, column step) for each GLCM angle, same convention as scikit-image
ANGLES = {0: (0, 1), 45: (-1, 1), 90: (-1, 0), 135: (-1, -1)}
GLCM_PROPS = ["energy", "contrast", "homogeneity", "correlation", "entropy"]

ID_COLUMNS = ["member", "organ", "case", "slice"]
LABEL_COLUMNS = ["has_kidney", "has_tumor"]
SHAPE_COLUMNS = ["area", "perimeter_area_ratio", "compactness", "circularity", "eccentricity", "solidity"]
GLCM_COLUMNS = [f"{p}_{a}" for p in GLCM_PROPS for a in ANGLES]
STAT_COLUMNS = ["mean", "variance", "skewness", "kurtosis"]
FEATURES = SHAPE_COLUMNS + GLCM_COLUMNS + STAT_COLUMNS          # 30 numbers, used by the classifier
EXTRA_COLUMNS = ["split", "image_id"]                            # added by us, at the end only
COLUMNS = ID_COLUMNS + LABEL_COLUMNS + FEATURES + EXTRA_COLUMNS


# ---------------------------------------------------------------- one object (one kidney)
def shape_features(region):
    """Shape of one blob, in pixels."""
    area, perimeter = float(region.area), float(region.perimeter) + 1e-8
    return {"area": area,
            "perimeter_area_ratio": perimeter / area,
            "compactness": perimeter ** 2 / (4 * np.pi * area),     # 1 for a circle, larger = less compact
            "circularity": 4 * np.pi * area / perimeter ** 2,       # 1 for a circle, smaller = less round
            "eccentricity": float(region.eccentricity),
            "solidity": float(region.solidity)}


def glcm_one_angle(levels, mask, dy, dx):
    """Symmetric, normalised 32 x 32 GLCM for one direction, counting only pixel pairs where BOTH
    pixels are inside the mask (so the tissue around the kidney does not leak into its texture)."""
    h, w = levels.shape
    y0, y1 = max(0, -dy), h - max(0, dy)
    x0, x1 = max(0, -dx), w - max(0, dx)
    a, b = levels[y0:y1, x0:x1], levels[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    both = mask[y0:y1, x0:x1] & mask[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    m = np.zeros((LEVELS, LEVELS), np.float64)
    np.add.at(m, (a[both], b[both]), 1)
    m = m + m.T                                            # symmetric: (i, j) and (j, i) counted alike
    return m / m.sum() if m.sum() > 0 else m


def glcm_features(grey, mask):
    """5 GLCM properties at 4 angles (distance 1, 32 levels) for one blob."""
    levels = (grey.astype(np.int32) * LEVELS // 256).astype(np.int64)   # shared grey conversion: 0-255 -> 0-31
    out = {}
    for angle, (dy, dx) in ANGLES.items():
        m = glcm_one_angle(levels, mask, dy * DISTANCE, dx * DISTANCE)
        if m.sum() == 0:                                   # blob too thin for this direction
            out.update({f"{p}_{angle}": 0.0 for p in GLCM_PROPS})
            continue
        p4 = m[:, :, None, None]
        out[f"energy_{angle}"] = float(graycoprops(p4, "energy")[0, 0])
        out[f"contrast_{angle}"] = float(graycoprops(p4, "contrast")[0, 0])
        out[f"homogeneity_{angle}"] = float(graycoprops(p4, "homogeneity")[0, 0])
        out[f"correlation_{angle}"] = float(np.nan_to_num(graycoprops(p4, "correlation")[0, 0]))  # flat blob -> 0
        out[f"entropy_{angle}"] = float(-np.sum(m[m > 0] * np.log2(m[m > 0])))
    return out


def stat_features(grey, mask):
    """First-order grey-level statistics inside the blob (no HU)."""
    v = grey[mask].astype(np.float64)
    return {"mean": float(v.mean()), "variance": float(v.var()),
            "skewness": float(np.nan_to_num(skew(v))), "kurtosis": float(np.nan_to_num(kurtosis(v)))}


# ---------------------------------------------------------------- the shared row function
def feature_values(grey, predicted_mask):
    """The 30 feature values of one image. Each kidney (connected blob) is measured on its own and
    the blobs are averaged (two kidneys -> average of the two). Empty mask -> all zeros."""
    parts = label(predicted_mask)
    blobs = [r for r in regionprops(parts) if r.area >= 2]
    if not blobs:
        return {c: 0.0 for c in FEATURES}
    per_blob = []
    for r in blobs:
        blob = parts == r.label
        per_blob.append({**shape_features(r), **glcm_features(grey, blob), **stat_features(grey, blob)})
    return {c: float(np.mean([f[c] for f in per_blob])) for c in FEATURES}


def make_row(case, slice_z, grey, predicted_mask, has_kidney, has_tumor,
             member=MEMBER, organ=ORGAN, split="", image_id=""):
    """ONE shared function that makes every row (same for every member)."""
    return {"member": member, "organ": organ, "case": int(case), "slice": int(slice_z),
            "has_kidney": int(has_kidney), "has_tumor": int(has_tumor),
            **feature_values(grey, predicted_mask),
            "split": split, "image_id": image_id}


# ---------------------------------------------------------------- grey conversion (from get_my_images.py)
def to_grey(slice_values):
    """Scale one slice to 0-255 using its own grey values (no HU window)."""
    lo, hi = np.percentile(slice_values, [0.5, 99.5])
    return (np.clip((slice_values - lo) / (hi - lo + 1e-8), 0, 1) * 255).astype(np.uint8)
