"""
Step 3 - Phase 2: compare the two segmentation algorithms and choose their settings.

Run from the project folder:  .venv/bin/python scripts/step3_compare_segmentation.py

Everything here uses the 8 TRAINING patients (48 slices) only; the test patients are
evaluated once, at the very end (scripts/step5_evaluate_test_set.py).

    0. background removal (one global threshold of the normalised slice) and the zone
       anchor from the body's own geometry; kidney zones learned from training ground
       truth -> models/kidney_zones.json
    1. sweep, by mean Dice (Canny: the smallest edge-piece closing radius whose best Dice is
       within config.CANNY_CLOSING_PLATEAU_TOLERANCE of the best radius, then the rest at that radius):
         A global thresholding: opening radius x rule-filter pick
         B Canny: sigma x (low, high) thresholds x edge-piece closing radius
                  x opening radius x rule-filter pick
       The winners must be copied into config.py (the script flags any difference).
    2. both algorithms with the config.py settings, with and without morphology:
       Dice, IoU, precision, recall per slice, a rule-based reason for every poor
       slice, and the summary (mean / median / std)
    3. the final algorithm = the higher training mean Dice; checked against the 0.75 gate

Outputs:
    models/kidney_zones.json
    results/tables/step3_zone_anchor.csv          how tightly the anchor predicts kidney position
    results/tables/step3_sweep.csv                every setting tried, training summary
    results/tables/step3_training_per_slice.csv   both algorithms, with / without morphology
    results/tables/step3_training_summary.csv
    results/figures/step3_background_removal_and_zones.png
    results/figures/step3_structuring_elements.png
    results/figures/step3_global_threshold.png      (threshold marked on the histogram)
    results/figures/step3_canny_edges.png
    results/figures/step3_morphology_steps_global_threshold.png
    results/figures/step3_morphology_steps_canny.png
    results/figures/step3_canny_sweep.png
    results/figures/step3_dice_boxplot_training.png
    results/figures/step3_best_worst_training_global_threshold.png
    results/figures/step3_best_worst_training_canny.png
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # save figures to file without opening windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import config  # noqa: E402
from src import data_loading, metrics  # noqa: E402
from src import phase1_enhancement as enh  # noqa: E402
from src import phase2_segmentation as seg  # noqa: E402
from src.pipeline import plot_contour_overlay  # noqa: E402

ALGORITHMS = ["global_threshold", "canny"]
ALGORITHM_NAMES = {"global_threshold": "A: global thresholding", "canny": "B: Canny edges"}
SIDE_NAMES = {"patient_right": "right", "patient_left": "left"}  # patient's sides


# =============================================================================
# Helpers
# =============================================================================
def prepare_training_slices() -> list[dict]:
    """Load the training slices and add the normalised image, the Phase 1 output, the body and its geometry."""
    slices = data_loading.load_split("train")
    for slice_data in slices:
        slice_data["normalised"] = enh.normalise_by_contrast_stretching(slice_data["hu"])
        slice_data["enhanced"] = enh.enhance_slice(slice_data["hu"])
        slice_data["body"] = seg.remove_background(slice_data["normalised"])
        slice_data["geometry"] = seg.body_geometry(slice_data["body"])
    return slices


def summarise(rows: pd.DataFrame, group_columns: list[str], metric_columns: list[str]) -> pd.DataFrame:
    """Mean, median and standard deviation of each metric over slices, one row per group."""
    grouped = rows.groupby(group_columns, sort=False, dropna=False)
    summary = grouped[metric_columns].agg(["mean", "median", "std"])
    summary.columns = [f"{metric}_{statistic}" for metric, statistic in summary.columns]
    summary.insert(0, "n_slices", grouped.size())
    return summary.reset_index()


def best_row(table: pd.DataFrame) -> pd.Series:
    """Row with the highest training Dice by config.SEGMENTATION_SELECTION_STATISTIC (mean)."""
    return table.loc[table[f"dice_{config.SEGMENTATION_SELECTION_STATISTIC}"].idxmax()]


def save_table(table: pd.DataFrame, name: str) -> None:
    """Write a CSV to results/tables/ with numbers rounded for readability."""
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(config.TABLES_DIR / name, index=False)
    print(f"    saved results/tables/{name}")


def save_figure(figure, name: str) -> None:
    """Write a PNG to results/figures/ and close it."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(config.FIGURES_DIR / name, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(figure)
    print(f"    saved results/figures/{name}")


def score_masks(predicted: np.ndarray, truth: np.ndarray) -> dict:
    """Dice, IoU, precision and recall of one predicted mask."""
    overlap = (predicted & truth).sum()
    return {"dice": metrics.dice_coefficient(predicted, truth), "iou": metrics.iou_score(predicted, truth),
            "precision": overlap / predicted.sum() if predicted.any() else 0.0,
            "recall": overlap / truth.sum() if truth.any() else 1.0}


# =============================================================================
# 0. Zone anchor check
# =============================================================================
def describe_zone_anchor(slices: list[dict], zones: dict) -> pd.DataFrame:
    """How tightly the body-geometry anchor predicts where the kidneys are (training ground truth).

    For each side: the median position, the spread (standard deviation) in body widths
    and in pixels, the zone limits, and how many training kidneys there are.
    """
    rows = []
    median_width = np.median([s["geometry"]["width"] for s in slices])
    for side in seg.SIDES:
        zone = zones["sides"][side]
        rows.append({
            "side": SIDE_NAMES[side], "n_training_kidneys": zone["n_training_kidneys"],
            "dx_median": zone["dx_median"], "dx_std": zone["dx_std"], "dx_std_px": zone["dx_std"] * median_width,
            "dy_median": zone["dy_median"], "dy_std": zone["dy_std"], "dy_std_px": zone["dy_std"] * median_width,
            "dx_zone": f"{zone['dx_min']:.3f} .. {zone['dx_max']:.3f}",
            "dy_zone": f"{zone['dy_min']:.3f} .. {zone['dy_max']:.3f}",
            "area_zone": f"{zone['area_min']:.4f} .. {zone['area_max']:.4f}",
        })
    return pd.DataFrame(rows)


# =============================================================================
# 1. Sweeps (training)
# =============================================================================
def open_and_pick(regions: np.ndarray, opening_radius: int, slice_data: dict, zones: dict) -> dict:
    """The common ending of both algorithms for every rule-filter pick: opening, small-object
    removal, rule filter, closing + hole filling (the same steps as seg.segment_slice)."""
    opened = seg.open_mask(regions, seg.make_disk_structuring_element(opening_radius)) if opening_radius > 0 else regions
    candidates = seg.remove_small_objects(opened)
    return {pick: seg.finish_kidney_blobs(seg.select_kidney_blobs_by_rules(candidates, slice_data["geometry"], zones, pick))
            for pick in config.RULE_FILTER_PICK_CANDIDATES}


def sweep_one_slice(job: tuple[dict, dict]) -> list[dict]:
    """Score every sweep setting on one training slice (one worker's job).

    Repeats seg.segment_slice's steps, but runs each expensive stage (Canny, filling
    the edge pieces) once and reuses it for every later setting. main() checks that the
    config.py settings give exactly the same Dice here as through seg.segment_slice.
    """
    slice_data, zones = job
    truth = slice_data["ground_truth"]
    identity = {"case_id": slice_data["case_id"], "slice_index": slice_data["slice_index"]}
    rows = []

    raw, _ = seg.segment_by_global_threshold(slice_data["enhanced"], slice_data["body"])
    for radius in config.GLOBAL_OPENING_RADIUS_CANDIDATES:
        for pick, final in open_and_pick(raw, radius, slice_data, zones).items():
            rows.append({"algorithm": "global_threshold", "opening_radius": radius, "pick": pick, **identity,
                         **score_masks(final, truth)})

    for sigma, (low, high) in product(config.CANNY_SIGMA_CANDIDATES, config.CANNY_THRESHOLD_CANDIDATES):
        edges = seg.detect_edges_canny(slice_data["enhanced"], slice_data["body"], sigma, low, high)
        for closing in config.CANNY_PIECE_CLOSING_RADIUS_CANDIDATES:
            regions = seg.fill_closed_edge_pieces(edges, closing)
            for opening in config.CANNY_OPENING_RADIUS_CANDIDATES:
                for pick, final in open_and_pick(regions, opening, slice_data, zones).items():
                    rows.append({"algorithm": "canny", "sigma": sigma, "low_threshold": low, "high_threshold": high,
                                 "closing_radius": closing, "opening_radius": opening, "pick": pick, **identity,
                                 **score_masks(final, truth)})
    return rows


def run_sweep(slices: list[dict], zones: dict) -> pd.DataFrame:
    """All sweep settings on all training slices (slices in parallel, one per CPU core)."""
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        rows_per_slice = list(pool.map(sweep_one_slice, [(s, zones) for s in slices]))
    per_slice = pd.DataFrame([row for rows in rows_per_slice for row in rows])
    setting_columns = ["algorithm", "pick", "opening_radius", "sigma", "low_threshold", "high_threshold", "closing_radius"]
    return summarise(per_slice, setting_columns, ["dice", "iou"])


def report_choice(name: str, chosen_on_training, value_in_config) -> None:
    """Print the training winner next to what config.py holds, flagging any mismatch."""
    status = "OK" if str(chosen_on_training) == str(value_in_config) else "<-- UPDATE config.py"
    print(f"    {name:36s} training winner: {str(chosen_on_training):22s} config.py: {str(value_in_config):22s} {status}")


def number(value):
    """10.0 -> 10, 2.5 -> 2.5 (so printed settings match the way config.py writes them)."""
    return int(value) if float(value).is_integer() else float(value)


# =============================================================================
# 2. Evaluation with config.py (training)
# =============================================================================
def explain_failure(slice_data: dict, result: dict, algorithm: str) -> str:
    """One-line, rule-based reason why a prediction disagrees with the ground truth.

    Checks, in order: nothing kept; each side's kidney missed (and why); a blob kept
    on a side with no kidney; leakage (low precision); under-segmentation (low recall,
    flagging tumour or cyst when most missed pixels are lesion); otherwise boundary error.
    """
    predicted, truth = result["final"], slice_data["ground_truth"]
    geometry = slice_data["geometry"]
    truth_by_side = seg.ground_truth_kidney_per_side(truth, geometry)
    on_patient_right = np.indices(truth.shape)[1] < geometry["midline_col"]

    if not predicted.any():
        return "nothing kept: no candidate inside the learned position/size zone"

    reasons = []
    for side, side_zone in zip(seg.SIDES, [on_patient_right, ~on_patient_right]):
        name = SIDE_NAMES[side]
        predicted_side, truth_side = predicted & side_zone, truth_by_side[side]
        if truth_side is None:
            if predicted_side.sum() >= config.MIN_OBJECT_AREA_PX:
                reasons.append(f"false {name} kidney (no kidney on this side)")
            continue
        if (predicted_side & truth_side).sum() / truth_side.sum() >= 0.1:
            continue
        in_candidates = (result["candidates"] & truth_side).sum() / truth_side.sum()
        if algorithm == "global_threshold" and (result["steps"]["1 global threshold (bright side)"] & truth_side).sum() \
                / truth_side.sum() < 0.5:
            reasons.append(f"missed {name} kidney: mostly below the threshold")
        elif in_candidates < 0.5:
            reasons.append(f"missed {name} kidney: " + ("outline not closed / filled" if algorithm == "canny"
                                                        else "removed by the opening"))
        elif predicted_side.any():
            reasons.append(f"missed {name} kidney: another blob in the zone was picked")
        else:
            reasons.append(f"missed {name} kidney: merged with a neighbour, outside the size/position zone")
    if reasons:
        return "; ".join(reasons)

    scores = score_masks(predicted, truth)
    if scores["precision"] < 0.75:
        return f"leaked into neighbouring tissue (precision {scores['precision']:.0%})"
    if scores["recall"] < 0.75:
        missed_labels = slice_data["label_map"][truth & ~predicted]
        if np.isin(missed_labels, (config.TUMOUR_LABEL, config.CYST_LABEL)).mean() > 0.5:
            return f"tumour/cyst not captured, different intensity (recall {scores['recall']:.0%})"
        return f"under-segmented (recall {scores['recall']:.0%})"
    return f"boundary disagreement (precision {scores['precision']:.0%}, recall {scores['recall']:.0%})"


def evaluate_with_config(slices: list[dict], zones: dict) -> tuple[pd.DataFrame, dict]:
    """Both algorithms with the config.py settings, with and without morphology, on every training slice."""
    rows, results = [], {}
    for algorithm, use_morphology in product(ALGORITHMS, [True, False]):
        for slice_data in slices:
            result = seg.segment_slice(slice_data["enhanced"], slice_data["body"], slice_data["geometry"], zones,
                                       algorithm, use_morphology)
            key = (slice_data["case_id"], slice_data["slice_index"])
            if use_morphology:
                results[(algorithm, *key)] = result
            rows.append({
                "case_id": key[0], "slice_index": key[1], "algorithm": algorithm,
                "morphology": "with" if use_morphology else "without",
                **score_masks(result["final"], slice_data["ground_truth"]),
                "kidney_px": int(slice_data["ground_truth"].sum()),
                "tumour_in_slice": bool((slice_data["label_map"] == config.TUMOUR_LABEL).any()),
                "reason": explain_failure(slice_data, result, algorithm) if use_morphology else "",
            })
    return pd.DataFrame(rows), results


# =============================================================================
# Figures
# =============================================================================
def show(axis, image, title, **imshow_options) -> None:
    """Display an image without axes."""
    imshow_options.setdefault("cmap", "gray")
    axis.imshow(image, **imshow_options)
    axis.set_title(title, fontsize=9)
    axis.axis("off")


def outline(axis, mask, colour, width=0.8) -> None:
    """Thin contour of a mask, so the image underneath stays visible."""
    if mask.any():
        axis.contour(mask, levels=[0.5], colors=colour, linewidths=width)


def draw_zones(axis, geometry: dict, zones: dict) -> None:
    """The learned position zones (where a kidney centroid may lie) as yellow rectangles on the slice."""
    width = geometry["width"]
    for side in seg.SIDES:
        zone = zones["sides"][side]
        left = geometry["midline_col"] + zone["dx_min"] * width
        top = geometry["back_row"] + zone["dy_min"] * width
        axis.add_patch(Rectangle((left, top), (zone["dx_max"] - zone["dx_min"]) * width,
                                 (zone["dy_max"] - zone["dy_min"]) * width,
                                 fill=False, edgecolor="yellow", linewidth=1, linestyle="--"))


def figure_background_and_zones(slices: list[dict], example: dict, zones: dict) -> None:
    """Background removal, the body-geometry anchor, and every training kidney position against the zones."""
    geometry = example["geometry"]
    figure, axes = plt.subplots(1, 3, figsize=(18, 6.2))
    show(axes[0], example["normalised"], "normalised slice", vmin=0, vmax=255)
    show(axes[1], example["normalised"], "background removed: body (cyan), midline and back edge (orange),\n"
                                         "kidney centroid zones (yellow), ground truth (green)", vmin=0, vmax=255)
    outline(axes[1], example["body"], "cyan", 1.0)
    axes[1].axvline(geometry["midline_col"], color="orange", linewidth=1)
    axes[1].axhline(geometry["back_row"], color="orange", linewidth=1)
    draw_zones(axes[1], geometry, zones)
    outline(axes[1], example["ground_truth"], config.GROUND_TRUTH_CONTOUR_COLOUR)

    for side, colour in zip(seg.SIDES, ["tab:blue", "tab:orange"]):
        positions = [seg.kidney_position(piece, s["geometry"]) for s in slices
                     for piece in [seg.ground_truth_kidney_per_side(s["ground_truth"], s["geometry"])[side]]
                     if piece is not None]
        axes[2].scatter([p["dx"] for p in positions], [p["dy"] for p in positions], s=18, color=colour,
                        label=f"patient's {SIDE_NAMES[side]} kidney ({len(positions)})")
        zone = zones["sides"][side]
        axes[2].add_patch(Rectangle((zone["dx_min"], zone["dy_min"]), zone["dx_max"] - zone["dx_min"],
                                    zone["dy_max"] - zone["dy_min"], fill=False, edgecolor=colour, linestyle="--"))
    axes[2].set_xlabel("dx = (centroid column - body midline) / body width")
    axes[2].set_ylabel("dy = (centroid row - back edge) / body width")
    axes[2].invert_yaxis()  # front of the body at the top, like the image
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8, frameon=False)
    axes[2].set_title("training kidney centroids and their zones (dashed)", fontsize=9)
    figure.suptitle(f"Background removal (preprocessing) and zone anchor - case {example['case_id']} "
                    f"slice {example['slice_index']} (training)")
    figure.tight_layout()
    save_figure(figure, "step3_background_removal_and_zones.png")


def figure_structuring_elements() -> None:
    """The disks used, drawn from my own arrays (values written out for the small ones)."""
    elements = {
        f"final closing (r = {config.FINAL_CLOSING_RADIUS})": config.FINAL_CLOSING_RADIUS,
        f"Canny opening (r = {config.CANNY_OPENING_RADIUS})": config.CANNY_OPENING_RADIUS,
        f"global-threshold opening (r = {config.GLOBAL_OPENING_RADIUS})": config.GLOBAL_OPENING_RADIUS,
        f"Canny edge-piece closing (r = {config.CANNY_PIECE_CLOSING_RADIUS})": config.CANNY_PIECE_CLOSING_RADIUS,
    }
    figure, axes = plt.subplots(1, len(elements), figsize=(4.2 * len(elements), 4.6))
    for axis, (name, radius) in zip(axes, elements.items()):
        element = seg.make_disk_structuring_element(radius)
        axis.imshow(element, cmap="Blues", vmin=0, vmax=1.4)
        if radius <= 7:
            for (row, col), value in np.ndenumerate(element):
                axis.text(col, row, str(value), ha="center", va="center", fontsize=6)
        axis.set_title(f"{name}\n{element.shape[0]}x{element.shape[1]}, {element.sum()} ones", fontsize=9)
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle("My structuring elements: disks built from x^2 + y^2 <= r^2 with numpy")
    figure.tight_layout()
    save_figure(figure, "step3_structuring_elements.png")


def figure_global_threshold(example: dict, result: dict) -> None:
    """Phase 1 output, histogram inside the body with the one threshold marked, bright side, final overlay."""
    figure, axes = plt.subplots(1, 4, figsize=(22, 5.6))
    show(axes[0], example["enhanced"], "Phase 1 output (anisotropic diffusion)", vmin=0, vmax=255)
    body_values = example["enhanced"][example["body"]]
    axes[1].hist(body_values, bins=128, range=(0, 256), color="0.6", label="inside the body")
    axes[1].hist(example["enhanced"][example["ground_truth"]], bins=128, range=(0, 256), color="tab:green",
                 label="kidney (ground truth)")
    axes[1].axvline(result["threshold"], color="tab:red", linewidth=1.5, label=f"global threshold T = {result['threshold']:.1f}")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("grey level")
    axes[1].set_ylabel("pixels (log scale)")
    axes[1].legend(fontsize=8, frameon=False)
    axes[1].set_title("ONE threshold for the whole image (iterative method)", fontsize=9)
    show(axes[2], result["steps"]["1 global threshold (bright side)"], "bright side of T inside the body\n(green = ground truth)")
    outline(axes[2], example["ground_truth"], config.GROUND_TRUTH_CONTOUR_COLOUR)
    dice = metrics.dice_coefficient(result["final"], example["ground_truth"])
    plot_contour_overlay(axes[3], example["normalised"], result["final"], example["ground_truth"],
                         f"after morphology + rule filter: Dice {dice:.2f}\n(red = mine, green = ground truth)")
    figure.suptitle(f"A: basic global thresholding - case {example['case_id']} slice {example['slice_index']} (training)")
    figure.tight_layout()
    save_figure(figure, "step3_global_threshold.png")


def figure_canny(examples: list[dict], results: dict) -> None:
    """For each example: edges on the image, the edge map, the filled edge pieces, the final overlay."""
    figure, axes = plt.subplots(len(examples), 4, figsize=(22, 5.6 * len(examples)), squeeze=False)
    closing_name = [name for name in results[("canny", examples[0]["case_id"], examples[0]["slice_index"])]["steps"]
                    if name.startswith("2 ")][0]
    for row, example in enumerate(examples):
        result = results[("canny", example["case_id"], example["slice_index"])]
        label = f"case {example['case_id']} slice {example['slice_index']}"
        show(axes[row, 0], example["enhanced"], f"{label}: Canny edges (red) on the Phase 1 output", vmin=0, vmax=255)
        outline(axes[row, 0], result["edges"], "red", 0.4)
        show(axes[row, 1], result["edges"], f"edge map (sigma {config.CANNY_SIGMA}, "
                                            f"thresholds {config.CANNY_LOW_THRESHOLD}/{config.CANNY_HIGH_THRESHOLD})")
        show(axes[row, 2], result["steps"][closing_name], closing_name[2:] + "\n(green = ground truth)")
        outline(axes[row, 2], example["ground_truth"], config.GROUND_TRUTH_CONTOUR_COLOUR)
        dice = metrics.dice_coefficient(result["final"], example["ground_truth"])
        plot_contour_overlay(axes[row, 3], example["normalised"], result["final"], example["ground_truth"],
                             f"final: Dice {dice:.2f} (red = mine, green = ground truth)")
    figure.suptitle("B: Canny edge detection -> each edge piece closed and filled -> morphology -> rule filter (training)")
    figure.tight_layout()
    save_figure(figure, "step3_canny_edges.png")


def figure_morphology_steps(example: dict, zones: dict, algorithm: str) -> None:
    """Every stage of one algorithm, with the Dice the rule filter would get if it picked at that stage."""
    result = seg.segment_slice(example["enhanced"], example["body"], example["geometry"], zones, algorithm)
    steps = result["steps"]
    n_columns = 4
    n_rows = int(np.ceil(len(steps) / n_columns))
    figure, axes = plt.subplots(n_rows, n_columns, figsize=(5 * n_columns, 6.2 * n_rows), squeeze=False)
    for axis, (name, mask) in zip(axes.ravel(), steps.items()):
        if "rule filter" in name or "final" in name or name.startswith("1 Canny"):
            picked = mask
        else:
            picked = seg.select_kidney_blobs_by_rules(mask, example["geometry"], zones)
        dice = metrics.dice_coefficient(picked, example["ground_truth"])
        show(axis, mask, f"{name}\n(Dice if kidney blobs picked now: {dice:.2f})")
        outline(axis, example["ground_truth"], config.GROUND_TRUTH_CONTOUR_COLOUR)
    for axis in axes.ravel()[len(steps):]:
        axis.axis("off")
    figure.suptitle(f"Morphology steps - {ALGORITHM_NAMES[algorithm]}, case {example['case_id']} slice "
                    f"{example['slice_index']} (training). Green = ground truth.")
    figure.tight_layout()
    save_figure(figure, f"step3_morphology_steps_{algorithm}.png")


def figure_canny_sweep(sweep: pd.DataFrame) -> None:
    """Training mean Dice over edge-piece closing radius x opening radius, at the chosen sigma, thresholds and pick."""
    rows = sweep[(sweep["algorithm"] == "canny") & (sweep["sigma"] == config.CANNY_SIGMA)
                 & (sweep["low_threshold"] == config.CANNY_LOW_THRESHOLD)
                 & (sweep["pick"] == config.RULE_FILTER_PICK)]
    grid = rows.pivot(index="closing_radius", columns="opening_radius", values="dice_mean")
    figure, axis = plt.subplots(figsize=(7.5, 5))
    image = axis.imshow(grid.values, cmap="Blues", aspect="auto")
    axis.set_xticks(range(len(grid.columns)), [int(v) for v in grid.columns])
    axis.set_yticks(range(len(grid.index)), [int(v) for v in grid.index])
    axis.set_xlabel("opening radius (disk, pixels)")
    axis.set_ylabel("edge-piece closing radius (disk, pixels)")
    midpoint = (np.nanmax(grid.values) + np.nanmin(grid.values)) / 2
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            value = grid.values[r, c]
            axis.text(c, r, f"{value:.3f}", ha="center", va="center", fontsize=8,
                      color="white" if value > midpoint else "black")
    figure.colorbar(image, ax=axis, label="training mean Dice")
    axis.set_title(f"Canny sweep (sigma {config.CANNY_SIGMA}, thresholds {config.CANNY_LOW_THRESHOLD}/"
                   f"{config.CANNY_HIGH_THRESHOLD}, pick {config.RULE_FILTER_PICK}) - 48 training slices", fontsize=9)
    figure.tight_layout()
    save_figure(figure, "step3_canny_sweep.png")


def figure_dice_boxplot(per_slice: pd.DataFrame) -> None:
    """Training Dice per slice: each algorithm with and without morphology."""
    figure, axis = plt.subplots(figsize=(8.5, 5))
    groups, labels = [], []
    for algorithm, morphology in product(ALGORITHMS, ["without", "with"]):
        rows = per_slice[(per_slice["algorithm"] == algorithm) & (per_slice["morphology"] == morphology)]
        groups.append(rows["dice"])
        labels.append(f"{ALGORITHM_NAMES[algorithm]}\n{morphology} morphology")
    axis.boxplot(groups, tick_labels=labels, showmeans=True)
    axis.axhline(config.MIN_TRAINING_MEAN_DICE, color="tab:red", linestyle=":", linewidth=1,
                 label=f"gate: mean Dice {config.MIN_TRAINING_MEAN_DICE}")
    axis.set_ylabel("Dice per slice")
    axis.set_ylim(0, 1)
    axis.grid(axis="y", alpha=0.3)
    axis.legend(fontsize=8, frameon=False, loc="lower left")
    axis.set_title("Dice on the 48 training slices (triangle = mean)", fontsize=10)
    figure.tight_layout()
    save_figure(figure, "step3_dice_boxplot_training.png")


def figure_best_worst(per_slice: pd.DataFrame, slices_by_key: dict, results: dict, algorithm: str) -> None:
    """The best and the worst training slices of one algorithm, thin red (mine) and green (ground truth) outlines."""
    rows = per_slice[(per_slice["algorithm"] == algorithm) & (per_slice["morphology"] == "with")]
    best = rows.nlargest(config.N_BEST_EXAMPLES, "dice")
    worst = rows.nsmallest(config.N_WORST_EXAMPLES, "dice")
    n_columns = 3
    n_rows = int(np.ceil(len(best) / n_columns)) + int(np.ceil(len(worst) / n_columns))
    figure, axes = plt.subplots(n_rows, n_columns, figsize=(5.6 * n_columns, 6.5 * n_rows), squeeze=False)
    panels = [("BEST", row) for _, row in best.iterrows()] + [("WORST", row) for _, row in worst.iterrows()]
    for axis, (kind, row) in zip(axes.ravel(), panels):
        key = (row["case_id"], row["slice_index"])
        reason = "" if kind == "BEST" else "\n" + row["reason"].replace("; ", "\n")
        plot_contour_overlay(axis, slices_by_key[key]["normalised"], results[(algorithm, *key)]["final"],
                             slices_by_key[key]["ground_truth"],
                             f"{kind}: case {key[0]} slice {key[1]} - Dice {row['dice']:.2f}{reason}")
    for axis in axes.ravel()[len(panels):]:
        axis.axis("off")
    figure.suptitle(f"{ALGORITHM_NAMES[algorithm]}: {config.N_BEST_EXAMPLES} best and {config.N_WORST_EXAMPLES} "
                    "worst TRAINING slices (red = mine, green = ground truth; left/right = patient's)")
    figure.tight_layout()
    save_figure(figure, f"step3_best_worst_training_{algorithm}.png")


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    slices = prepare_training_slices()
    slices_by_key = {(s["case_id"], s["slice_index"]): s for s in slices}
    print(f"Training slices: {len(slices)} (the test set is not used in this step)\n")

    # ---- 0. Zones from training ground truth ----
    print("0) Background removal, body-geometry anchor and kidney zones (training ground truth)")
    zones = seg.learn_kidney_zones(slices)
    seg.save_zones(zones)
    print(f"    saved {config.SEGMENTATION_ZONES_FILE.relative_to(config.PROJECT_ROOT)}")
    anchor_table = describe_zone_anchor(slices, zones)
    save_table(anchor_table, "step3_zone_anchor.csv")
    print(anchor_table.round(3).to_string(index=False))
    outside = sum(int((s["ground_truth"] & ~s["body"]).sum()) for s in slices)
    print(f"    ground-truth kidney pixels outside the body mask: {outside}")

    # ---- 1. Sweeps ----
    print(f"\n1) Sweeps on the training slices ({os.cpu_count()} slices at a time)")
    sweep = run_sweep(slices, zones)
    save_table(sweep, "step3_sweep.csv")
    # Canny: the smallest closing radius on the plateau (best Dice within the tolerance of the
    # best radius), then the best of every other setting at that radius.
    canny_rows = sweep[sweep["algorithm"] == "canny"]
    best_per_radius = canny_rows.groupby("closing_radius")[f"dice_{config.SEGMENTATION_SELECTION_STATISTIC}"].max()
    on_plateau = best_per_radius[best_per_radius >= best_per_radius.max() - config.CANNY_CLOSING_PLATEAU_TOLERANCE]
    chosen_radius = on_plateau.index.min()
    print("    Canny best mean Dice per closing radius:", {int(r): round(d, 3) for r, d in best_per_radius.items()},
          f"-> smallest on the plateau: {int(chosen_radius)}")
    best_canny = best_row(canny_rows[canny_rows["closing_radius"] == chosen_radius])
    # The rule filter has one pick rule for both algorithms: the one the Canny winner uses.
    best_global = best_row(sweep[(sweep["algorithm"] == "global_threshold") & (sweep["pick"] == best_canny["pick"])])
    for name, row in [("A global threshold", best_global), ("B Canny", best_canny)]:
        print(f"    {name:20s} best: mean Dice {row['dice_mean']:.3f} (median {row['dice_median']:.3f}) | "
              f"mean IoU {row['iou_mean']:.3f}")
    print("\n    Chosen on training vs config.py:")
    report_choice("rule filter pick", best_canny["pick"], config.RULE_FILTER_PICK)
    report_choice("global threshold: opening radius", number(best_global["opening_radius"]), config.GLOBAL_OPENING_RADIUS)
    report_choice("Canny: sigma", number(best_canny["sigma"]), config.CANNY_SIGMA)
    report_choice("Canny: (low, high) thresholds",
                  (number(best_canny["low_threshold"]), number(best_canny["high_threshold"])),
                  (config.CANNY_LOW_THRESHOLD, config.CANNY_HIGH_THRESHOLD))
    report_choice("Canny: edge-piece closing radius", number(best_canny["closing_radius"]), config.CANNY_PIECE_CLOSING_RADIUS)
    report_choice("Canny: opening radius", number(best_canny["opening_radius"]), config.CANNY_OPENING_RADIUS)

    # ---- 2. Evaluation with config.py ----
    print("\n2) Both algorithms with the config.py settings (training)")
    per_slice, results = evaluate_with_config(slices, zones)
    save_table(per_slice, "step3_training_per_slice.csv")
    summary = summarise(per_slice, ["algorithm", "morphology"], ["dice", "iou", "precision", "recall"])
    save_table(summary, "step3_training_summary.csv")
    print(summary[["algorithm", "morphology", "dice_mean", "dice_median", "dice_std", "iou_mean", "iou_median"]]
          .round(3).to_string(index=False))
    # The sweep repeats segment_slice's steps; with the config.py settings both must agree.
    config_sweep_rows = {
        "global_threshold": sweep[(sweep["algorithm"] == "global_threshold") & (sweep["pick"] == config.RULE_FILTER_PICK)
                                  & (sweep["opening_radius"] == config.GLOBAL_OPENING_RADIUS)],
        "canny": sweep[(sweep["algorithm"] == "canny") & (sweep["pick"] == config.RULE_FILTER_PICK)
                       & (sweep["sigma"] == config.CANNY_SIGMA) & (sweep["low_threshold"] == config.CANNY_LOW_THRESHOLD)
                       & (sweep["high_threshold"] == config.CANNY_HIGH_THRESHOLD)
                       & (sweep["closing_radius"] == config.CANNY_PIECE_CLOSING_RADIUS)
                       & (sweep["opening_radius"] == config.CANNY_OPENING_RADIUS)],
    }
    for algorithm, rows in config_sweep_rows.items():
        evaluated = summary[(summary["algorithm"] == algorithm) & (summary["morphology"] == "with")]["dice_mean"].iloc[0]
        agrees = len(rows) == 1 and np.isclose(rows["dice_mean"].iloc[0], evaluated)
        print(f"    check: sweep and segment_slice agree for {algorithm}: {'yes' if agrees else 'NO - investigate'}")

    # ---- 3. Final algorithm and the gate ----
    with_morphology = summary[summary["morphology"] == "with"].set_index("algorithm")
    winner = with_morphology["dice_mean"].idxmax()
    print(f"\n3) Final algorithm (higher training mean Dice): {ALGORITHM_NAMES[winner]} "
          f"({with_morphology.loc[winner, 'dice_mean']:.3f})")
    report_choice("final algorithm", winner, config.FINAL_SEGMENTATION_ALGORITHM)
    passed = with_morphology.loc[winner, "dice_mean"] >= config.MIN_TRAINING_MEAN_DICE
    print(f"    gate (training mean Dice >= {config.MIN_TRAINING_MEAN_DICE}): {'PASSED' if passed else 'NOT PASSED'}")

    for algorithm in ALGORITHMS:
        rows = per_slice[(per_slice["algorithm"] == algorithm) & (per_slice["morphology"] == "with")]
        print(f"\n    Worst training slices - {ALGORITHM_NAMES[algorithm]}:")
        print(rows.nsmallest(config.N_WORST_EXAMPLES, "dice")[
            ["case_id", "slice_index", "dice", "precision", "recall", "kidney_px", "reason"]].round(2).to_string(index=False))

    # ---- Figures ----
    print("\n4) Figures")
    example = slices_by_key[config.EXAMPLE_TRAIN_SLICE]
    figure_background_and_zones(slices, example, zones)
    figure_structuring_elements()
    figure_global_threshold(example, results[("global_threshold", *config.EXAMPLE_TRAIN_SLICE)])
    canny_rows = per_slice[(per_slice["algorithm"] == "canny") & (per_slice["morphology"] == "with")]
    hard_canny = canny_rows.nsmallest(1, "dice").iloc[0]
    figure_canny([example, slices_by_key[(hard_canny["case_id"], hard_canny["slice_index"])]], results)
    for algorithm in ALGORITHMS:
        figure_morphology_steps(example, zones, algorithm)
    figure_canny_sweep(sweep)
    figure_dice_boxplot(per_slice)
    for algorithm in ALGORITHMS:
        figure_best_worst(per_slice, slices_by_key, results, algorithm)


if __name__ == "__main__":
    main()
