"""
Step 5 - final evaluation of the finished pipeline. Uses config.py and models/ only:
NO setting is changed or chosen here. This is where the test set's segmentation is scored.

Run from the project folder:  .venv/bin/python scripts/step5_evaluate_test_set.py

    1. both segmentation algorithms (A global thresholding, B Canny = final) on every
       training and test slice: Dice, IoU, precision, recall, and a rule-based reason
       for every slice below config.FAILURE_DICE_THRESHOLD; the final pipeline
       (src.pipeline.segment_kidney_with_details) is also timed on the test slices
    2. tables: per slice, per patient, mean / median / std per algorithm and split, and
       one summary of every phase (Phase 1 from step 2, Phase 3 from
       scripts/phase3_train_classifier.py)
    3. figures: pipeline block diagram, best / median / worst test slices, Dice per
       patient, one figure per failure cause, and the two hardest patients (12 and 37)
    4. results/failure_analysis.md
    5. sample_training_images/ and sample_test_images/: the 48 training and 24 test
       slices as .npz, plus a PNG of the normalised image and a PNG of the ground-truth
       mask for each, and a README per folder

Without data/ (a fresh copy of the repository) the slices are read from those two
folders instead (src.data_loading.load_split), so every number is the same; nothing is
exported then, because the folders already hold the slices.

Outputs:
    results/tables/final_segmentation_per_slice.csv
    results/tables/final_segmentation_per_patient.csv
    results/tables/final_segmentation_summary.csv
    results/tables/final_results_summary.csv
    results/figures/final_pipeline_block_diagram.png
    results/figures/final_test_results_panel.png
    results/figures/final_dice_per_patient.png
    results/figures/failure_<cause>.png, failure_case_12.png, failure_case_37.png
    results/failure_analysis.md
    sample_training_images/, sample_test_images/
"""

import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")  # save figures to file without opening windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

import config  # noqa: E402
from src import data_loading, metrics  # noqa: E402
from src import phase1_enhancement as enh  # noqa: E402
from src import phase2_segmentation as seg  # noqa: E402
from src.pipeline import plot_contour_overlay, segment_kidney_with_details  # noqa: E402

ALGORITHMS = ["canny", "global_threshold"]  # the final algorithm first
FINAL = config.FINAL_SEGMENTATION_ALGORITHM
ALGORITHM_NAMES = {"global_threshold": "A: global thresholding", "canny": "B: Canny edges (final)"}

# Failure causes of the final algorithm (categories of seg.explain_segmentation_failure):
# what happens, and a realistic fix. Written after looking at the failure figures.
FAILURE_CAUSES = {
    "nothing kept": (
        "No candidate region inside the learned kidney zone had a kidney-like size, so the slice gets an "
        "empty mask. On test slice 16/70 one long edge - the inner border of the abdominal wall - runs almost "
        "all the way round the abdomen. The closing seals that loop, and filling turns the whole abdominal "
        "cavity into one region that swallows both kidneys and is far too large for the kidney zone.",
        "Reject filled regions far larger than any kidney and fall back to the regions enclosed inside them "
        "(the kidney outlines are still there), or close only edge pieces of kidney-like length."),
    "outline not closed": (
        "Canny found only parts of the kidney's outline. The gaps were wider than the closing disk "
        f"(radius {config.CANNY_PIECE_CLOSING_RADIUS}) can bridge, so the kidney was never filled in as a "
        "region. Typical for a kidney with a large tumour or cyst: its outline bulges, it is much larger than "
        "the usual kidney, and parts of its border with fat or bowel are faint.",
        "Fill the convex hull of the edge pieces inside the kidney zone when no closed region is found, or "
        "use 3D context; a dedicated lesion segmentation would capture large tumours directly."),
    "outside the kidney zone": (
        "The kidney's region was found, but the rule filter rejected it because its centre or size falls "
        "outside the zone learned from the training kidneys. It happens in two ways: the region joined a touching "
        "organ through a gap in the edges, which drags its centre or inflates its size (test slice 37/27: only "
        "44% of the joined region is kidney); or the kidney itself is unusual (test slice 37/44: the 9 cm tumour "
        "pushes the kidney's centre further to the side than any training kidney).",
        "Split joined regions at their narrowest neck before the zone check, and learn the zones from more, and "
        "more varied, training patients (including large tumours)."),
    "wrong blob picked": (
        "The kidney was a candidate, but the rule filter kept a different blob on that side - a bowel loop "
        "or vessel that is larger or nearer the usual kidney position.",
        "Choose between the candidates with grey-level and texture evidence as well as position and size "
        "(for example the per-image features of each candidate)."),
    "false kidney": (
        "A blob was kept on a side that has no kidney on this slice (the two kidneys start and end at "
        "different levels).",
        "Use 3D context, or require stronger kidney evidence (size, brightness) before accepting a blob."),
    "leak": (
        "The kidney region includes neighbouring tissue (precision below 75%): a gap in the outline let the "
        "filled region spread into an adjacent structure, or the closing joined them.",
        "A smaller closing disk for large edge pieces, or cut the region at strong edges inside it."),
    "lesion not captured": (
        "Most of the missed kidney is tumour or cyst. Its intensity differs from the kidney, so Canny finds an "
        "edge between them and only the healthy part is filled.",
        "Merge the regions enclosed by the kidney's outer outline, or add a tumour/cyst segmentation and "
        "join its mask to the kidney's."),
    "under-segmented": (
        "Both kidneys were found, but less than 75% of the ground truth is covered: the outline was "
        "placed inside the true boundary.",
        "Grow the final mask outwards to the strongest edge nearby."),
    "boundary disagreement": (
        "Both kidneys were found; the outline differs from the expert's mostly at the hilum (where the "
        "vessels enter) and along blurred edges.",
        "Do not fill the hilum notch, and refine the final boundary on the normalised (not diffused) image."),
}

# Notes on the two hardest patients, written after looking at their figures.
CASE_NOTES = {
    12: ("Training patient with a large tumour in the left kidney (slices 18-32; on slice 23 about 9,700 "
         "tumour pixels, roughly 8 cm across). The tumour bulges into the fat and bowel around it and its border "
         "is faint in places, so Canny finds only scattered pieces of the left kidney's outline. The gaps are far "
         "wider than the closing disk can bridge, so the tumour-bearing kidney is never filled in (slices 18-32, "
         "'outline not closed'). The right kidney, without tumour, is found on slices 14-27 (slice 14: Dice "
         "0.96). On slice 32 a bowel region is kept on the right side instead of the small tip of the right "
         "kidney, and on slice 36, below the right kidney, a bowel region is kept there as a false kidney."),
    37: ("Test patient with a very large tumour in the left kidney (slices 33-49; on slice 44 about 7,700 "
         "tumour pixels, roughly 9 cm across) and small cysts. From slice 38 down the tumour replaces most of the "
         "left kidney - on slices 44 and 49 the ground-truth 'kidney' is almost entirely tumour. On slices 33 and "
         "38 Canny finds only parts of the tumour's faint border and the left kidney is never filled in "
         "('outline not closed'). On slice 44 the round tumour is found and filled, but its centre lies further "
         "to the side than any training kidney, so the rule filter rejects it; on slice 27 the left kidney's "
         "region joined a neighbouring region and is rejected for the same reason ('outside the kidney zone'). "
         "On slice 49 the tumour is missed and a region is kept on the right, where there is no kidney. The "
         "right kidney is found on slices 27-44 but missed at its top (slice 22, a small tip). This is the same "
         "failure as case 12 in training: the method expects a closed outline of usual size and position, and a "
         "large tumour gives neither."),
}


# =============================================================================
# Helpers
# =============================================================================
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


def file_name_for(cause: str) -> str:
    """failure_<cause>.png with spaces and slashes replaced."""
    return "failure_" + cause.replace(" ", "_").replace("/", "_") + ".png"


def evaluate_slice(job: tuple[dict, dict]) -> dict:
    """Phase 1 + both Phase 2 algorithms on one slice, scored against its ground truth (one worker's job)."""
    slice_data, zones = job
    truth = slice_data["ground_truth"]
    normalised = enh.normalise_by_contrast_stretching(slice_data["hu"])
    enhanced = enh.enhance_slice(slice_data["hu"])
    body = seg.remove_background(normalised)
    geometry = seg.body_geometry(body)

    results, rows = {}, []
    sides = seg.ground_truth_kidney_per_side(truth, geometry)
    smallest_side = min((int(piece.sum()) for piece in sides.values() if piece is not None), default=0)
    for algorithm in ALGORITHMS:
        result = seg.segment_slice(enhanced, body, geometry, zones, algorithm)
        predicted = result["final"]
        dice = metrics.dice_coefficient(predicted, truth)
        overlap = (predicted & truth).sum()
        reasons = seg.explain_segmentation_failure(result, truth, slice_data["label_map"], geometry, algorithm) \
            if dice < config.FAILURE_DICE_THRESHOLD else []
        rows.append({
            "split": slice_data["split"], "case_id": slice_data["case_id"], "slice_index": slice_data["slice_index"],
            "algorithm": algorithm, "dice": dice, "iou": metrics.iou_score(predicted, truth),
            "precision": overlap / predicted.sum() if predicted.any() else 0.0, "recall": overlap / truth.sum(),
            "kidney_px": int(truth.sum()), "predicted_px": int(predicted.sum()),
            "tumour_in_slice": bool((slice_data["label_map"] == config.TUMOUR_LABEL).any()),
            "cyst_in_slice": bool((slice_data["label_map"] == config.CYST_LABEL).any()),
            "sliver_kidney": 0 < smallest_side < config.FAILURE_SLIVER_AREA_PX,
            "failure_cause": reasons[0][0] if reasons else "",
            "reason": "; ".join(text for _, text in reasons),
        })
        # Keep only what the figures need (whole result dicts would be slow to send back).
        results[algorithm] = {"final": predicted, "candidates": result["candidates"], "edges": result.get("edges")}
    return {"slice": slice_data, "normalised": normalised, "enhanced": enhanced, "body": body,
            "geometry": geometry, "results": results, "rows": rows}


def time_final_pipeline(evaluations: list[dict]) -> pd.DataFrame:
    """Run src.pipeline.segment_kidney_with_details (what other programs call) on each slice, timed.

    Also checks that it gives exactly the mask evaluated here, and records its has_kidney
    and has_tumor predictions.
    """
    rows = []
    for evaluation in evaluations:
        slice_data = evaluation["slice"]
        start = time.perf_counter()
        details = segment_kidney_with_details(slice_data["hu"])
        rows.append({"case_id": slice_data["case_id"], "slice_index": slice_data["slice_index"],
                     "runtime_s": time.perf_counter() - start,
                     "same_mask_as_evaluation": bool(np.array_equal(details["mask"], evaluation["results"][FINAL]["final"])),
                     "predicted_has_kidney": details["predictions"].get("has_kidney"),
                     "predicted_has_tumor": details["predictions"].get("has_tumor")})
    return pd.DataFrame(rows)


# =============================================================================
# Tables
# =============================================================================
def per_patient_table(per_slice: pd.DataFrame) -> pd.DataFrame:
    """One row per patient and algorithm: Dice and IoU (mean, median, min), slices below the threshold."""
    grouped = per_slice.groupby(["split", "case_id", "algorithm"], sort=False)
    table = grouped.agg(n_slices=("dice", "size"), dice_mean=("dice", "mean"), dice_median=("dice", "median"),
                        dice_min=("dice", "min"), iou_mean=("iou", "mean"), iou_median=("iou", "median"),
                        slices_below_threshold=("dice", lambda d: int((d < config.FAILURE_DICE_THRESHOLD).sum())),
                        tumour_slices=("tumour_in_slice", "sum"), cyst_slices=("cyst_in_slice", "sum"))
    return table.reset_index()


def summary_table(per_slice: pd.DataFrame) -> pd.DataFrame:
    """Mean, median and standard deviation of Dice and IoU per algorithm and split."""
    grouped = per_slice.groupby(["algorithm", "split"], sort=False)
    table = grouped.agg(n_slices=("dice", "size"), dice_mean=("dice", "mean"), dice_median=("dice", "median"),
                        dice_std=("dice", "std"), iou_mean=("iou", "mean"), iou_median=("iou", "median"),
                        iou_std=("iou", "std"),
                        slices_below_threshold=("dice", lambda d: int((d < config.FAILURE_DICE_THRESHOLD).sum())))
    return table.reset_index()


def results_summary(segmentation: pd.DataFrame, runtimes: pd.DataFrame) -> pd.DataFrame:
    """Every phase in one table: Phase 1 (step 2), Phase 2 (here), Phase 3 (k-NN on the shared
    features, scripts/phase3_train_classifier.py), runtime."""
    rows = []
    phase1 = pd.read_csv(config.TABLES_DIR / "step2_phase1_comparison.csv")
    for algorithm in ["normalised_input", config.PHASE1_ALGORITHM_FOR_SEGMENTATION]:
        for _, row in phase1[phase1["algorithm"] == algorithm].iterrows():
            for metric in ("psnr", "cnr"):
                if pd.notna(row[f"{metric}_mean"]):
                    rows.append({"phase": "1 enhancement", "item": f"{algorithm}: {metric.upper()}", "split": row["split"],
                                 "mean": row[f"{metric}_mean"], "median": row[f"{metric}_median"],
                                 "std": row[f"{metric}_std"]})
    for _, row in segmentation.iterrows():
        for metric in ("dice", "iou"):
            rows.append({"phase": "2 segmentation", "item": f"{row['algorithm']}: {metric.upper()}", "split": row["split"],
                         "mean": row[f"{metric}_mean"], "median": row[f"{metric}_median"], "std": row[f"{metric}_std"]})
    phase3 = pd.read_csv(config.SHARED_CLASSIFICATION_RESULTS_CSV)
    for _, row in phase3.iterrows():
        split = "train (cross-validation)" if row["evaluation"].startswith("cross") else "test"
        for metric, name in [("accuracy", "accuracy"), ("sensitivity", "sensitivity"), ("specificity", "specificity"),
                             ("precision", "precision"), ("f1", "F1"), ("roc_auc", "ROC AUC")]:
            if pd.notna(row[metric]):   # ROC AUC is computed on the test rows only
                rows.append({"phase": "3 classification",
                             "item": f"{row['target']} k-NN (k = {row['n_neighbors']}): {name}",
                             "split": split, "mean": row[metric], "median": np.nan, "std": np.nan})
    if not runtimes.empty:
        rows.append({"phase": "pipeline", "item": "runtime per slice (s)", "split": "test",
                     "mean": runtimes["runtime_s"].mean(), "median": runtimes["runtime_s"].median(),
                     "std": runtimes["runtime_s"].std()})
    return pd.DataFrame(rows)


# =============================================================================
# Figures
# =============================================================================
def figure_block_diagram(evaluation: dict, row: pd.Series, predictions: dict) -> None:
    """The pipeline, block by block, with the real intermediate images of one test slice."""
    slice_data, final = evaluation["slice"], evaluation["results"][FINAL]
    truth = slice_data["ground_truth"]
    def yes_no(label: str) -> str:
        return {1: "yes", 0: "no"}.get(predictions.get(label), "-")

    blocks = [
        ("1  CT slice", "raw values\n(shown min to max)", evaluation["normalised"], None),
        ("2  Phase 1", f"contrast stretching to 0-255\nbilateral filter (range sigma {config.BILATERAL_SIGMA_COLOUR},\n"
                       f"spatial sigma {config.BILATERAL_SIGMA_SPACE}; chosen by PSNR + CNR)",
         evaluation["enhanced"], None),
        ("3  Background removal", "one global threshold\nlargest blob, holes filled\nbody midline + back edge",
         evaluation["normalised"], "body"),
        ("4  Phase 2: Canny", f"sigma {config.CANNY_SIGMA}, thresholds\n{config.CANNY_LOW_THRESHOLD}/"
                              f"{config.CANNY_HIGH_THRESHOLD}", evaluation["enhanced"], "edges"),
        ("5  Morphology", f"each edge piece closed\n(disk r {config.CANNY_PIECE_CLOSING_RADIUS}) + filled,\n"
                          f"opening (disk r {config.CANNY_OPENING_RADIUS})", final["candidates"], None),
        ("6  Output", f"one kidney per side (zones)\nred = mine, green = truth\nDice {row['dice']:.2f}",
         evaluation["normalised"], "overlay"),
        ("7  Phase 3", f"30 shared features -> k-NN\nhas_kidney: {yes_no('has_kidney')}\n"
                       f"has_tumor: {yes_no('has_tumor')}",
         evaluation["normalised"], "mask"),
    ]
    figure, axes = plt.subplots(1, len(blocks), figsize=(3.6 * len(blocks), 5.8))
    for axis, (title, text, image, overlay) in zip(axes, blocks):
        axis.imshow(image, cmap="gray", vmin=0, vmax=255 if image.dtype == np.uint8 else 1)
        if overlay == "body":
            axis.contour(evaluation["body"], levels=[0.5], colors="cyan", linewidths=0.8)
            axis.axvline(evaluation["geometry"]["midline_col"], color="orange", linewidth=0.8)
            axis.axhline(evaluation["geometry"]["back_row"], color="orange", linewidth=0.8)
        if overlay == "edges":
            axis.contour(final["edges"], levels=[0.5], colors="red", linewidths=0.4)
        if overlay == "overlay":
            axis.contour(truth, levels=[0.5], colors=config.GROUND_TRUTH_CONTOUR_COLOUR, linewidths=0.8)
            axis.contour(final["final"], levels=[0.5], colors=config.PREDICTED_CONTOUR_COLOUR, linewidths=0.8)
        if overlay == "mask":
            axis.imshow(np.ma.masked_where(~final["final"], final["final"]), cmap="autumn", alpha=0.5)
        axis.set_title(title, fontsize=11, fontweight="bold")
        axis.text(0.5, -0.04, text, transform=axis.transAxes, ha="center", va="top", fontsize=9)
        axis.axis("off")
    figure.subplots_adjust(wspace=0.22, bottom=0.25)
    for left, right in zip(axes[:-1], axes[1:]):
        start, end = left.get_position(), right.get_position()
        y = (start.y0 + start.y1) / 2
        figure.add_artist(FancyArrowPatch((start.x1 + 0.002, y), (end.x0 - 0.002, y), transform=figure.transFigure,
                                          arrowstyle="-|>", mutation_scale=16, color="black"))
    figure.suptitle(f"Kidney pipeline, end to end - test case {slice_data['case_id']} slice {slice_data['slice_index']}",
                    fontsize=13)
    save_figure(figure, "final_pipeline_block_diagram.png")


def figure_results_panel(test_rows: pd.DataFrame, by_key: dict) -> None:
    """Best, median and worst test slice of the final algorithm."""
    ordered = test_rows.sort_values("dice").reset_index(drop=True)
    picks = [("best", ordered.iloc[-1]), ("median", ordered.iloc[len(ordered) // 2]), ("worst", ordered.iloc[0])]
    figure, axes = plt.subplots(1, 3, figsize=(16, 5.8))
    for axis, (name, row) in zip(axes, picks):
        evaluation = by_key[(row["case_id"], row["slice_index"])]
        plot_contour_overlay(axis, evaluation["normalised"], evaluation["results"][FINAL]["final"],
                             evaluation["slice"]["ground_truth"],
                             f"{name.upper()} test slice: case {row['case_id']} slice {row['slice_index']} - "
                             f"Dice {row['dice']:.2f}")
    figure.suptitle("Final pipeline on the test set (red = mine, green = ground truth)", fontsize=12)
    figure.tight_layout()
    save_figure(figure, "final_test_results_panel.png")


def figure_dice_per_patient(per_slice: pd.DataFrame) -> None:
    """Dice of every slice, by patient (training patients, then test patients), both algorithms."""
    patients = per_slice[["split", "case_id"]].drop_duplicates()
    patients = pd.concat([patients[patients["split"] == "train"], patients[patients["split"] == "test"]])
    figure, axis = plt.subplots(figsize=(12, 5))
    for offset, algorithm, colour, marker in [(-0.15, "global_threshold", "0.55", "s"), (0.15, FINAL, "tab:blue", "o")]:
        for position, (_, patient) in enumerate(patients.iterrows()):
            rows = per_slice[(per_slice["case_id"] == patient["case_id"]) & (per_slice["algorithm"] == algorithm)]
            axis.scatter(np.full(len(rows), position + offset), rows["dice"], s=22, color=colour, marker=marker,
                         alpha=0.8, label=ALGORITHM_NAMES[algorithm] if position == 0 else None)
            axis.plot([position + offset - 0.12, position + offset + 0.12], [rows["dice"].mean()] * 2,
                      color=colour, linewidth=2)
    n_train = int((patients["split"] == "train").sum())
    if 0 < n_train < len(patients):
        axis.axvline(n_train - 0.5, color="black", linewidth=1, linestyle="--")
        axis.text(n_train - 0.45, 1.02, "test patients ->", fontsize=9)
    axis.set_xticks(range(len(patients)), [f"case {c}\n({s})" for s, c in zip(patients["split"], patients["case_id"])],
                    fontsize=8)
    axis.axhline(config.MIN_TRAINING_MEAN_DICE, color="tab:red", linestyle=":", linewidth=1)
    axis.set_ylabel("Dice per slice (bar = patient mean)")
    axis.set_ylim(-0.03, 1.07)
    axis.grid(axis="y", alpha=0.3)
    axis.legend(fontsize=8, frameon=False, loc="lower right")
    axis.set_title("Dice per slice and patient (dotted line = 0.75 quality gate)", fontsize=10)
    figure.tight_layout()
    save_figure(figure, "final_dice_per_patient.png")


def figure_failure_examples(cause: str, rows: pd.DataFrame, by_key: dict) -> str:
    """Up to three slices of one failure cause: overlay, and the candidate regions with the edges."""
    examples = rows.nsmallest(3, "dice")
    figure, axes = plt.subplots(2, len(examples), figsize=(5.4 * len(examples), 10.6), squeeze=False)
    for column, (_, row) in enumerate(examples.iterrows()):
        evaluation = by_key[(row["case_id"], row["slice_index"])]
        final, truth = evaluation["results"][FINAL], evaluation["slice"]["ground_truth"]
        plot_contour_overlay(axes[0, column], evaluation["normalised"], final["final"], truth,
                             f"{row['split']}: case {row['case_id']} slice {row['slice_index']} - Dice {row['dice']:.2f}\n"
                             + row["reason"].replace("; ", "\n"))
        axes[1, column].imshow(evaluation["enhanced"], cmap="gray", vmin=0, vmax=255)
        axes[1, column].imshow(np.ma.masked_where(~final["candidates"], final["candidates"]), cmap="autumn", alpha=0.35)
        axes[1, column].contour(final["edges"], levels=[0.5], colors="red", linewidths=0.3)
        axes[1, column].contour(truth, levels=[0.5], colors=config.GROUND_TRUTH_CONTOUR_COLOUR, linewidths=0.8)
        axes[1, column].set_title("Canny edges (red), filled candidate regions (orange),\nground truth (green)",
                                  fontsize=8)
        axes[1, column].axis("off")
    figure.suptitle(f"Failure cause: {cause}", fontsize=12)
    figure.tight_layout()
    name = file_name_for(cause)
    save_figure(figure, name)
    return name


def figure_patient(case_id: int, rows: pd.DataFrame, by_key: dict) -> str:
    """All six slices of one patient: final overlay on top, edges and candidate regions below."""
    rows = rows.sort_values("slice_index")
    figure, axes = plt.subplots(2, len(rows), figsize=(4.2 * len(rows), 9.2), squeeze=False)
    for column, (_, row) in enumerate(rows.iterrows()):
        evaluation = by_key[(row["case_id"], row["slice_index"])]
        final, truth = evaluation["results"][FINAL], evaluation["slice"]["ground_truth"]
        plot_contour_overlay(axes[0, column], evaluation["normalised"], final["final"], truth,
                             f"slice {row['slice_index']} - Dice {row['dice']:.2f}"
                             + (f"\n{row['failure_cause']}" if row["failure_cause"] else ""))
        axes[1, column].imshow(evaluation["enhanced"], cmap="gray", vmin=0, vmax=255)
        axes[1, column].imshow(np.ma.masked_where(~final["candidates"], final["candidates"]), cmap="autumn", alpha=0.35)
        axes[1, column].contour(final["edges"], levels=[0.5], colors="red", linewidths=0.3)
        axes[1, column].contour(truth, levels=[0.5], colors=config.GROUND_TRUTH_CONTOUR_COLOUR, linewidths=0.8)
        lesion = evaluation["slice"]["label_map"] >= config.TUMOUR_LABEL
        if lesion.any():
            axes[1, column].contour(lesion, levels=[0.5], colors="magenta", linewidths=0.8)
        axes[1, column].axis("off")
    split = rows["split"].iloc[0]
    figure.suptitle(f"Case {case_id} ({split}): top = final result (red = mine, green = ground truth); "
                    "bottom = Canny edges (red), filled candidates (orange), tumour/cyst (magenta)", fontsize=11)
    figure.tight_layout()
    name = f"failure_case_{case_id}.png"
    save_figure(figure, name)
    return name


# =============================================================================
# Failure analysis document
# =============================================================================
def slice_list(rows: pd.DataFrame) -> str:
    """'12/14: 0.00, 38/23: 0.51' for a table cell."""
    return ", ".join(f"{r['case_id']}/{r['slice_index']}: {r['dice']:.2f}" for _, r in rows.iterrows()) or "-"


def write_failure_analysis(per_slice: pd.DataFrame, summary: pd.DataFrame, by_key: dict) -> None:
    """results/failure_analysis.md: every slice below the Dice threshold, by cause, plus cases 12 and 37."""
    final_rows = per_slice[per_slice["algorithm"] == FINAL]
    failures = final_rows[final_rows["failure_cause"] != ""]
    splits = [s for s in ("train", "test") if (final_rows["split"] == s).any()]
    names = {"train": "Training", "test": "Test"}

    lines = ["# Failure analysis - final pipeline (Canny edges)", "",
             "Generated by `scripts/step5_evaluate_test_set.py`. Every setting was fixed on the training slices "
             "before the test slices were scored. A slice counts as a failure if its Dice is below "
             f"{config.FAILURE_DICE_THRESHOLD}; each failure gets one primary cause from fixed rules "
             "(`src/phase2_segmentation.py`, `explain_segmentation_failure`).", "",
             "| | " + " | ".join(f"{names[s]} ({int((final_rows['split'] == s).sum())} slices)" for s in splits) + " |",
             "|---|" + "---|" * len(splits)]
    for algorithm in ALGORITHMS:
        cells = []
        for split in splits:
            row = summary[(summary["algorithm"] == algorithm) & (summary["split"] == split)].iloc[0]
            cells.append(f"Dice {row['dice_mean']:.3f} (median {row['dice_median']:.3f}), IoU {row['iou_mean']:.3f}")
        lines.append(f"| {ALGORITHM_NAMES[algorithm]} | " + " | ".join(cells) + " |")
    lines.append("| Canny slices below the threshold | " + " | ".join(
        str(int((failures["split"] == s).sum())) for s in splits) + " |")
    lines += ["", "## Causes", "", "| Cause | " + " | ".join(f"{names[s]} slices (case/slice: Dice)" for s in splits) + " |",
              "|---|" + "---|" * len(splits)]
    causes = [cause for cause in FAILURE_CAUSES if (failures["failure_cause"] == cause).any()]
    for cause in causes:
        cells = [slice_list(failures[(failures["failure_cause"] == cause) & (failures["split"] == s)]) for s in splits]
        lines.append(f"| {cause} | " + " | ".join(cells) + " |")
    lesion_failures = failures["tumour_in_slice"] | failures["cyst_in_slice"]
    lines += ["", f"{int(lesion_failures.sum())} of the {len(failures)} failures are slices with tumour or cyst; "
                  f"{int(failures['sliver_kidney'].sum())} have a kidney tip under {config.FAILURE_SLIVER_AREA_PX} "
                  "pixels on one side.", ""]

    for cause in causes:
        what, fix = FAILURE_CAUSES[cause]
        rows = failures[failures["failure_cause"] == cause]
        figure_name = figure_failure_examples(cause, rows, by_key)
        lines += [f"### {cause.capitalize()} ({len(rows)})", "", f"**What happens.** {what}", "",
                  f"![{cause}](figures/{figure_name})", "", f"**Realistic fix (future work).** {fix}", ""]

    for case_id in CASE_NOTES:
        rows = final_rows[final_rows["case_id"] == case_id]
        if rows.empty:
            continue
        figure_name = figure_patient(case_id, rows, by_key)
        split = rows["split"].iloc[0]
        others = final_rows[(final_rows["split"] == split) & (final_rows["case_id"] != case_id)]
        lines += [f"## Case {case_id} ({names[split].lower()})", "", CASE_NOTES[case_id], "",
                  f"Patient mean Dice {rows['dice'].mean():.3f} (median {rows['dice'].median():.3f}); the other "
                  f"{names[split].lower()} patients together: mean {others['dice'].mean():.3f} "
                  f"(median {others['dice'].median():.3f}).", "",
                  f"![case {case_id}](figures/{figure_name})", "",
                  "| Slice | Dice | IoU | Tumour | Cyst | Cause |", "|---|---|---|---|---|---|"]
        for _, row in rows.sort_values("slice_index").iterrows():
            lines.append(f"| {row['slice_index']} | {row['dice']:.2f} | {row['iou']:.2f} | "
                         f"{'yes' if row['tumour_in_slice'] else ''} | {'yes' if row['cyst_in_slice'] else ''} | "
                         f"{row['failure_cause'] or '-'} |")
        lines.append("")

    global_rows = per_slice[per_slice["algorithm"] == "global_threshold"]
    counts = global_rows[global_rows["failure_cause"] != ""]["failure_cause"].value_counts()
    test_patients = []
    for case_id, rows in global_rows[global_rows["split"] == "test"].groupby("case_id"):
        causes = rows[rows["failure_cause"] != ""]["failure_cause"].value_counts()
        detail = ", ".join(f"{cause} {count}" for cause, count in causes.items())
        test_patients.append(f"case {case_id}: mean Dice {rows['dice'].mean():.2f}" + (f" ({detail})" if detail else ""))
    lines += ["## Global thresholding (algorithm A)", "",
              "One threshold puts liver, spleen, muscle and bowel wall on the same bright side as the kidney. "
              f"An opening (disk radius {config.GLOBAL_OPENING_RADIUS}) is needed to cut the kidney free, which "
              "also erases small kidney tips. Where a patient has little fat around the kidneys, they lie directly "
              "against the back muscles and the spine: kidneys, muscles and spine then form one bright blob that "
              "the opening cannot split, and it is rejected as far too large for a kidney - so nothing is kept. "
              "Test case 16 is the clearest example. This is why algorithm A generalises worse than Canny.", "",
              "Test patients: " + "; ".join(test_patients) + ".", "",
              "All its failures (Dice below the threshold, training and test), by primary cause: "
              + ", ".join(f"{cause} {count}" for cause, count in counts.items()) + ".", ""]
    config.FAILURE_ANALYSIS_FILE.write_text("\n".join(lines), encoding="utf-8")
    print(f"    saved {config.FAILURE_ANALYSIS_FILE.relative_to(config.PROJECT_ROOT)}")


# =============================================================================
# Sample test images
# =============================================================================
def write_png(path: Path, image: np.ndarray) -> None:
    """Save a 2D uint8 array as a lossless greyscale PNG (works with any characters in the path)."""
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"could not encode {path}")
    encoded.tofile(path)


# Where each split's slices are exported, and how its README describes them.
SAMPLE_IMAGE_FOLDERS = {
    "train": (config.SAMPLE_TRAINING_IMAGES_DIR, "training", "used to tune and choose every setting"),
    "test": (config.SAMPLE_TEST_IMAGES_DIR, "test", "used for the final evaluation"),
}


def export_sample_images(evaluations: list[dict], split: str) -> None:
    """sample_training_images/ or sample_test_images/: each slice of one split as .npz +
    normalised PNG + ground-truth mask PNG, and a README.

    Inputs:
        evaluations: the evaluate_slice results of the slices of this split.
        split: "train" or "test".
    """
    folder, split_word, purpose = SAMPLE_IMAGE_FOLDERS[split]
    folder.mkdir(parents=True, exist_ok=True)
    for old_file in list(folder.glob("case_*.npz")) + list(folder.glob("case_*.png")):
        old_file.unlink()  # remove the previous export (the cases may have changed)
    for evaluation in evaluations:
        slice_data = evaluation["slice"]
        source = data_loading.slice_file_path(slice_data["case_id"], slice_data["slice_index"])
        shutil.copy2(source, folder / source.name)
        write_png(folder / source.with_suffix(".png").name, evaluation["normalised"])
        write_png(folder / (source.stem + "_mask.png"), slice_data["ground_truth"].astype(np.uint8) * 255)
    cases = ", ".join(str(c) for c in sorted({e["slice"]["case_id"] for e in evaluations}))
    readme = f"""# Sample {split_word} images

The {len(evaluations)} {split_word.upper()} slices {purpose} (KiTS23 cases {cases}; 6 slices each),
included so the results can be checked without downloading the full dataset.

For each slice `case_XXXXX_slice_YYY`:
- `.npz` - the raw data: `hu` (int16 raw CT values), `kidney_mask` (1 = kidney, KiTS labels 1+2+3),
  `label_map` (KiTS labels 0-3), `pixel_spacing` (row_mm, col_mm), `case_id`, `slice_index`.
  Load with `numpy.load`.
- `.png` - the NORMALISED slice: 8-bit greyscale, stretched from the slice's own lowest value
  (0) to its own highest value (255). This is exactly the first step of the pipeline, so
  `src.pipeline.segment_kidney` gives the same mask from this PNG as from the `.npz`.
- `_mask.png` - the ground-truth kidney mask: 255 = kidney (KiTS labels 1+2+3), 0 = not kidney.

PNGs from other sources may be scaled differently (another window, another grey-level range,
other software) and can give different results. The Phase 3 features of a PNG are measured on its
8-bit grey levels, so they can differ by a few percent from those of the `.npz` (the mask is the same).

Orientation: standard radiology view (patient's front at the top, patient's right on the image left).

## Source and licence

Data from the **KiTS23** challenge (2023 Kidney and Kidney Tumor Segmentation Challenge),
https://kits-challenge.org/kits23/ - Heller, N., Isensee, F., Trofimova, D., et al. (2023).
The KiTS21 challenge: Automatic segmentation of kidneys, renal tumors, and renal cysts in
corticomedullary-phase CT. arXiv:2307.01984.

The KiTS23 data is licensed under **CC BY-NC-SA 4.0**
(https://creativecommons.org/licenses/by-nc-sa/4.0/): attribution, non-commercial use
only, and derivatives shared under the same licence. The `.npz` slices are extracted from
the original volumes without changing their values; the PNGs are derived from them.
"""
    (folder / "README.md").write_text(readme, encoding="utf-8")
    print(f"    exported {len(evaluations)} {split_word} slices (.npz + 2 PNGs each) to {folder.relative_to(config.PROJECT_ROOT)}/")


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    zones = seg.load_zones()
    print(f"Final pipeline: Phase 1 {config.PHASE1_ALGORITHM_FOR_SEGMENTATION}, Phase 2 {FINAL} "
          f"(compared with global thresholding), Phase 3 k-NN on the shared features for has_kidney and has_tumor")
    jobs, have_training_data = [], True
    for split in ("train", "test"):
        try:
            slices = data_loading.load_split(split)
        except FileNotFoundError:
            # Neither data/ nor the folder shipped with the repository has this split's slices.
            print(f"    ({split} slices not available - run scripts/step1_prepare_data.py; continuing without them)")
            have_training_data = False
            continue
        for slice_data in slices:
            slice_data["split"] = split
            jobs.append((slice_data, zones))

    print(f"\n1) Both algorithms on {len(jobs)} slices")
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        evaluations = list(pool.map(evaluate_slice, jobs))
    by_key = {(e["slice"]["case_id"], e["slice"]["slice_index"]): e for e in evaluations}
    per_slice = pd.DataFrame([row for e in evaluations for row in e["rows"]])
    test_evaluations = [e for e in evaluations if e["slice"]["split"] == "test"]
    runtimes = time_final_pipeline(test_evaluations)
    print(f"    final pipeline on the test slices: median {runtimes['runtime_s'].median():.2f} s per slice; "
          f"same mask as evaluated here on {int(runtimes['same_mask_as_evaluation'].sum())} of {len(runtimes)}")

    print("\n2) Tables")
    summary = summary_table(per_slice)
    save_table(per_slice, "final_segmentation_per_slice.csv")
    save_table(per_patient_table(per_slice), "final_segmentation_per_patient.csv")
    save_table(summary, "final_segmentation_summary.csv")
    save_table(results_summary(summary, runtimes), "final_results_summary.csv")
    print(summary[["algorithm", "split", "n_slices", "dice_mean", "dice_median", "dice_std", "iou_mean", "iou_median",
                   "slices_below_threshold"]].round(3).to_string(index=False))

    print("\n3) Figures")
    test_rows = per_slice[(per_slice["split"] == "test") & (per_slice["algorithm"] == FINAL)]
    median_row = test_rows.sort_values("dice").iloc[len(test_rows) // 2]
    median_key = (median_row["case_id"], median_row["slice_index"])
    pipeline_predictions = runtimes.set_index(["case_id", "slice_index"]).loc[median_key]
    predictions = {label: int(pipeline_predictions[f"predicted_{label}"]) for label in ("has_kidney", "has_tumor")
                   if pd.notna(pipeline_predictions[f"predicted_{label}"])}
    figure_block_diagram(by_key[median_key], median_row, predictions)
    figure_results_panel(test_rows, by_key)
    figure_dice_per_patient(per_slice)

    print("\n4) Failure analysis")
    write_failure_analysis(per_slice, summary, by_key)
    failures = per_slice[(per_slice["algorithm"] == FINAL) & (per_slice["failure_cause"] != "")]
    print(failures[["split", "case_id", "slice_index", "dice", "failure_cause"]].round(2).to_string(index=False))

    # The export copies the .npz files from data/slices/, so it runs only when data/ was prepared
    # (on a fresh copy the slices are read from these same folders, so nothing needs exporting).
    if have_training_data and config.SPLIT_FILE.exists():
        print("\n5) Exporting the training and test slices")
        export_sample_images([e for e in evaluations if e["slice"]["split"] == "train"], "train")
        export_sample_images(test_evaluations, "test")


if __name__ == "__main__":
    main()
