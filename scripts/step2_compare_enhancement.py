"""
Step 2 - Phase 1: normalise every slice, tune the six enhancement algorithms, compare them.

Run from the project folder:  .venv/bin/python scripts/step2_compare_enhancement.py

Every slice is first normalised to 0-255 by full-range contrast stretching. The six
algorithms are then each applied SEPARATELY to the normalised slice (never chained):

    0. normalisation check  full range vs stretch limits from the slice's own percentiles
                            (grey levels the kidney keeps, kidney pixels clipped, CNR)
    1. tuning, on the 48 TRAINING slices only:
         histogram equalisation   no settings
         CLAHE                    clip limit x tile grid                 -> highest CNR
         bilateral filter         range sigma x spatial sigma            -> highest CNR that keeps
         median                   kernel 3, 5, 7                            >= 90% of the kidney
         Gaussian low-pass        cut-off D0                                edge strength
         homomorphic              gamma_low x gamma_high x D0            -> highest CNR
       The winners must be copied into config.py (the script flags any difference).
    2. comparison: the six algorithms with the config.py settings on the training AND
       test slices - mean (and median) PSNR, CNR and edge ratio per split and over all
       72 images. Test numbers are reported only, never used to choose anything.

Metrics (src/metrics.py), each against the normalised slice:
    CNR  = |mean(kidney) - mean(ring around kidney)| / std(ring)          higher = kidney stands out more
    PSNR = 10 log10(255^2 / MSE(normalised, output)), in dB                 higher = output closer to the input
    edge ratio = kidney-boundary gradient after / before                    < 1 = edges blurred

Outputs:
    results/tables/step2_normalisation_check.csv
    results/tables/step2_tuning.csv                  every candidate setting, training summary
    results/tables/step2_phase1_comparison.csv       the six algorithms: train / test / all
    results/tables/step2_phase1_per_slice.csv
    results/figures/step2_normalisation.png
    results/figures/step2_six_algorithms_train_example.png
    results/figures/step2_six_algorithms_hard_test_example.png
    results/figures/step2_smoothing_comparison.png   (kidney-edge zoom + what each filter removed)
    results/figures/step2_bilateral_sweep.png
    results/figures/step2_lowpass_and_median_sweep.png
    results/figures/step2_he_vs_clahe.png            (with histograms)
    results/figures/step2_frequency_filters.png      (spectra before/after + filter shapes)
    results/figures/step2_psnr_vs_cnr.png
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # save figures to file without opening windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy import ndimage  # noqa: E402

import config  # noqa: E402
from src import data_loading, metrics  # noqa: E402
from src import phase1_enhancement as enh  # noqa: E402

METRIC_COLUMNS = ["cnr", "psnr", "edge_ratio"]
SMOOTHING_ALGORITHMS = ["bilateral", "median", "gaussian_lowpass"]
DISPLAY_NAMES = {
    "normalised_input": "normalised input (reference)",
    "histogram_equalisation": "histogram equalisation",
    "clahe": "CLAHE",
    "bilateral": "bilateral filter",
    "median": "median filter",
    "gaussian_lowpass": "Gaussian low-pass",
    "homomorphic": "homomorphic filter",
}


# =============================================================================
# Helpers
# =============================================================================
def load_normalised_slices(split: str) -> list[dict]:
    """Load one split, add its normalised image and the CNR background ring to every slice."""
    slices = data_loading.load_split(split)
    for slice_data in slices:
        slice_data["normalised"] = enh.normalise_by_contrast_stretching(slice_data["hu"])
        slice_data["ring"] = metrics.make_background_ring(slice_data["ground_truth"], config.CNR_BACKGROUND_RING_PX)
        slice_data["split"] = split
    return slices


def score_image(image: np.ndarray, slice_data: dict) -> dict:
    """CNR of the image, plus PSNR and edge-strength ratio relative to the normalised slice."""
    reference, kidney = slice_data["normalised"], slice_data["ground_truth"]
    return {
        "cnr": metrics.cnr(image, kidney, slice_data["ring"]),
        "psnr": metrics.psnr(reference, image),
        "edge_ratio": metrics.edge_strength_on_boundary(image, kidney)
        / metrics.edge_strength_on_boundary(reference, kidney),
    }


def summarise(per_slice: pd.DataFrame, group_columns: list[str], metric_columns: list[str]) -> pd.DataFrame:
    """Mean, standard deviation and median of each metric over slices, one row per group."""
    grouped = per_slice.groupby(group_columns, sort=False, dropna=False)
    summary = grouped[metric_columns].agg(["mean", "std", "median"])
    summary.columns = [f"{metric}_{statistic}" for metric, statistic in summary.columns]
    summary.insert(0, "n_slices", grouped.size())
    return summary.reset_index()


def save_table(table: pd.DataFrame, name: str) -> None:
    """Write a CSV to results/tables/ with numbers rounded for readability."""
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(config.TABLES_DIR / name, index=False)
    print(f"    saved results/tables/{name}")


def save_figure(figure, name: str) -> None:
    """Write a PNG to results/figures/ and close it."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure.tight_layout(rect=(0, 0, 1, 0.95))  # leave room for the suptitle; stop labels overlapping
    figure.savefig(config.FIGURES_DIR / name, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(figure)
    print(f"    saved results/figures/{name}")


def find_slice(slices: list[dict], case_id: int, slice_index: int) -> dict:
    """Pick one slice dict by case and slice number."""
    for slice_data in slices:
        if slice_data["case_id"] == case_id and slice_data["slice_index"] == slice_index:
            return slice_data
    raise KeyError(f"case {case_id} slice {slice_index} not found")


def kidney_zoom_box(kidney_mask: np.ndarray, margin: int = 20) -> tuple[int, int, int, int]:
    """Square box (row0, row1, col0, col1) around the largest kidney piece, for edge close-ups."""
    labelled, _ = ndimage.label(kidney_mask)
    sizes = np.bincount(labelled.ravel())
    sizes[0] = 0
    rows, cols = np.nonzero(labelled == sizes.argmax())
    centre_row, centre_col = (rows.min() + rows.max()) // 2, (cols.min() + cols.max()) // 2
    half = max(rows.max() - rows.min(), cols.max() - cols.min()) // 2 + margin
    return (max(centre_row - half, 0), centre_row + half, max(centre_col - half, 0), centre_col + half)


def show(axis, image, title, box=None, **imshow_options) -> None:
    """Display an image without axes, optionally cropped to a zoom box."""
    if box is not None:
        row0, row1, col0, col1 = box
        image = image[row0:row1, col0:col1]
    imshow_options.setdefault("cmap", "gray")
    if imshow_options["cmap"] == "gray" and image.dtype == np.uint8:
        # Show 8-bit images on the fixed 0-255 scale, so differences in contrast are visible.
        imshow_options.setdefault("vmin", 0)
        imshow_options.setdefault("vmax", 255)
    axis.imshow(image, **imshow_options)
    axis.set_title(title, fontsize=8)
    axis.axis("off")


def outline_kidney(axis, kidney_mask: np.ndarray, box=None) -> None:
    """Thin green ground-truth outline, so the image underneath stays visible."""
    if box is not None:
        kidney_mask = kidney_mask[box[0]:box[1], box[2]:box[3]]
    axis.contour(kidney_mask, levels=[0.5], colors=config.GROUND_TRUTH_CONTOUR_COLOUR, linewidths=0.6)


def psnr_text(value: float) -> str:
    """PSNR for a figure title ("inf" when the output equals the input)."""
    return "inf" if np.isinf(value) else f"{value:.1f} dB"


# =============================================================================
# 0. Normalisation check
# =============================================================================
def check_normalisation(train_slices: list[dict]) -> pd.DataFrame:
    """Compare full-range stretching with stretch limits from each slice's own percentiles.

    For each option and training slice: how many raw units one grey level spans, how
    many distinct grey levels the kidney occupies, the spread of the kidney's grey
    levels (5th-95th percentile), how much of the kidney is clipped to white, and the
    CNR before (raw values) and after (8-bit). A linear stretch cannot change CNR by
    itself, so any change comes from rounding to 256 levels or from clipping.
    """
    rows = []
    for slice_data in train_slices:
        raw, kidney, ring = slice_data["hu"], slice_data["ground_truth"], slice_data["ring"]
        options = {"full range (min-max)": (float(raw.min()), float(raw.max()))}
        for low_percent, high_percent in config.NORMALISATION_PERCENTILE_CANDIDATES:
            low, high = np.percentile(raw, (low_percent, high_percent))
            options[f"percentiles {low_percent}-{high_percent}"] = (float(low), float(high))

        cnr_raw = metrics.cnr(raw, kidney, ring)
        for option, (low, high) in options.items():
            normalised = enh.normalise_by_contrast_stretching(raw, low, high)
            kidney_levels = normalised[kidney]
            cnr_8bit = metrics.cnr(normalised, kidney, ring)
            rows.append({
                "option": option,
                "raw_units_per_grey_level": (high - low) / 255,
                "kidney_distinct_grey_levels": len(np.unique(kidney_levels)),
                "kidney_grey_level_spread_p5_p95": np.percentile(kidney_levels, 95) - np.percentile(kidney_levels, 5),
                "kidney_mean_grey_level": kidney_levels.mean(),
                "kidney_clipped_white_pct": 100 * np.mean(kidney_levels == 255),
                "cnr_raw": cnr_raw,
                "cnr_8bit": cnr_8bit,
                "cnr_change_pct": 100 * (cnr_8bit / cnr_raw - 1),
            })
    per_slice = pd.DataFrame(rows)
    grouped = per_slice.groupby("option", sort=False)
    table = grouped.median()
    table.columns = [f"{column}_median" for column in table.columns]
    table["kidney_distinct_grey_levels_min"] = grouped["kidney_distinct_grey_levels"].min()
    table["kidney_clipped_white_pct_max"] = grouped["kidney_clipped_white_pct"].max()
    table["cnr_change_pct_worst"] = grouped["cnr_change_pct"].min()
    return table.reset_index()


# =============================================================================
# 1. Tuning (training slices only)
# =============================================================================
def candidate_settings() -> list[dict]:
    """Every (algorithm, setting) tried during tuning, with its parameters."""
    settings = [{"algorithm": "histogram_equalisation", "setting": "global (no settings)"}]
    for clip_limit in config.CLAHE_CLIP_CANDIDATES:
        for tiles in config.CLAHE_TILE_CANDIDATES:
            settings.append({"algorithm": "clahe", "setting": f"clip {clip_limit}, tiles {tiles[0]}x{tiles[1]}",
                             "clip_limit": clip_limit, "tiles": tiles[0]})
    for sigma_colour in config.BILATERAL_SIGMA_COLOUR_CANDIDATES:
        for sigma_space in config.BILATERAL_SIGMA_SPACE_CANDIDATES:
            settings.append({"algorithm": "bilateral",
                             "setting": f"range sigma {sigma_colour}, spatial sigma {sigma_space}",
                             "sigma_colour": sigma_colour, "sigma_space": sigma_space})
    for kernel in config.MEDIAN_KERNEL_CANDIDATES:
        settings.append({"algorithm": "median", "setting": f"kernel {kernel}x{kernel}", "kernel": kernel})
    for cutoff in config.GAUSSIAN_LOWPASS_CUTOFF_CANDIDATES:
        settings.append({"algorithm": "gaussian_lowpass", "setting": f"D0 {cutoff}", "cutoff_d0": cutoff})
    for gamma_low in config.HOMOMORPHIC_GAMMA_LOW_CANDIDATES:
        for gamma_high in config.HOMOMORPHIC_GAMMA_HIGH_CANDIDATES:
            for cutoff in config.HOMOMORPHIC_CUTOFF_D0_CANDIDATES:
                settings.append({"algorithm": "homomorphic", "setting": f"gL {gamma_low}, gH {gamma_high}, D0 {cutoff}",
                                 "gamma_low": gamma_low, "gamma_high": gamma_high, "cutoff_d0": cutoff})
    return settings


def run_with_setting(image: np.ndarray, setting: dict) -> np.ndarray:
    """Run one algorithm with explicit parameters (the tuning candidates, not config.py)."""
    algorithm = setting["algorithm"]
    if algorithm == "histogram_equalisation":
        return enh.histogram_equalisation(image)
    if algorithm == "clahe":
        return enh.clahe_enhancement(image, setting["clip_limit"], (setting["tiles"], setting["tiles"]))
    if algorithm == "bilateral":
        return enh.bilateral_filter(image, setting["sigma_colour"], setting["sigma_space"])
    if algorithm == "median":
        return enh.median_filter(image, setting["kernel"])
    if algorithm == "gaussian_lowpass":
        return enh.gaussian_lowpass_filter(image, setting["cutoff_d0"])
    if algorithm == "homomorphic":
        return enh.homomorphic_filter(image, setting["gamma_low"], setting["gamma_high"],
                                      setting["cutoff_d0"], config.HOMOMORPHIC_SHARPNESS_C)
    raise ValueError(algorithm)


def score_all_settings_on_one_slice(slice_data: dict) -> list[dict]:
    """Run every candidate setting on one training slice and score it (one worker's job)."""
    rows = []
    for setting in candidate_settings():
        output = run_with_setting(slice_data["normalised"], setting)
        rows.append({**setting, "case_id": slice_data["case_id"], "slice_index": slice_data["slice_index"],
                     **score_image(output, slice_data)})
    return rows


def tune_on_training(train_slices: list[dict]) -> pd.DataFrame:
    """Score every candidate setting on every training slice; one summary row per setting.

    The slices are independent, so they are processed in parallel (one slice per CPU
    core), which keeps the whole sweep under a minute.
    """
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        rows_per_slice = list(pool.map(score_all_settings_on_one_slice, train_slices))
    per_slice = pd.DataFrame([row for rows in rows_per_slice for row in rows])
    parameter_columns = ["algorithm", "setting", "clip_limit", "tiles", "sigma_colour", "sigma_space",
                         "kernel", "cutoff_d0", "gamma_low", "gamma_high"]
    return summarise(per_slice, parameter_columns, METRIC_COLUMNS)


def pick_best_setting(tuning_table: pd.DataFrame, algorithm: str) -> pd.Series:
    """The training winner for one algorithm (see config: MIN_EDGE_STRENGTH_RATIO, SELECTION_STATISTIC).

    Smoothing filters: the highest CNR among settings that keep enough kidney edge
    strength. CLAHE and homomorphic: the highest CNR.
    """
    rows = tuning_table[tuning_table["algorithm"] == algorithm]
    if algorithm in SMOOTHING_ALGORITHMS:
        acceptable = rows[rows[f"edge_ratio_{config.SELECTION_STATISTIC}"] >= config.MIN_EDGE_STRENGTH_RATIO]
        if acceptable.empty:
            print(f"    WARNING: no {algorithm} setting keeps {config.MIN_EDGE_STRENGTH_RATIO:.0%} edge strength")
        else:
            rows = acceptable
    return rows.loc[rows[f"cnr_{config.SELECTION_STATISTIC}"].idxmax()]


def report_choice(name: str, chosen_on_training: tuple, value_in_config: tuple) -> None:
    """Print the training winner next to what config.py holds, flagging any mismatch."""
    chosen_on_training = tuple(float(v) for v in chosen_on_training)
    value_in_config = tuple(float(v) for v in value_in_config)
    status = "OK" if chosen_on_training == value_in_config else "<-- UPDATE config.py"
    print(f"    {name:34s} training winner: {str(chosen_on_training):20s} config.py: {str(value_in_config):20s} {status}")


def report_all_choices(winners: dict) -> None:
    """Compare every training winner with config.py."""
    clahe, bilateral, median = winners["clahe"], winners["bilateral"], winners["median"]
    lowpass, homomorphic = winners["gaussian_lowpass"], winners["homomorphic"]
    report_choice("CLAHE (clip, tiles)", (clahe["clip_limit"], clahe["tiles"]),
                  (config.CLAHE_CLIP_LIMIT, config.CLAHE_TILE_GRID[0]))
    report_choice("bilateral (range, spatial sigma)", (bilateral["sigma_colour"], bilateral["sigma_space"]),
                  (config.BILATERAL_SIGMA_COLOUR, config.BILATERAL_SIGMA_SPACE))
    report_choice("median (kernel)", (median["kernel"],), (config.MEDIAN_KERNEL_SIZE,))
    report_choice("Gaussian low-pass (D0)", (lowpass["cutoff_d0"],), (config.GAUSSIAN_LOWPASS_CUTOFF_D0,))
    report_choice("homomorphic (gL, gH, D0)",
                  (homomorphic["gamma_low"], homomorphic["gamma_high"], homomorphic["cutoff_d0"]),
                  (config.HOMOMORPHIC_GAMMA_LOW, config.HOMOMORPHIC_GAMMA_HIGH, config.HOMOMORPHIC_CUTOFF_D0))


# =============================================================================
# 2. Comparison of the six (config.py settings) on train and test
# =============================================================================
def score_six_algorithms_on_one_slice(slice_data: dict) -> list[dict]:
    """Run the six algorithms (config.py settings) on one slice, plus the unprocessed reference."""
    identity = {"split": slice_data["split"], "case_id": slice_data["case_id"],
                "slice_index": slice_data["slice_index"]}
    # Reference row: the normalised slice itself. PSNR against itself is infinite, so it is left empty.
    reference_scores = score_image(slice_data["normalised"], slice_data)
    rows = [{**identity, "algorithm": "normalised_input", **reference_scores, "psnr": np.nan}]
    for algorithm in config.PHASE1_ALGORITHMS:
        output = enh.apply_phase1_algorithm(slice_data["normalised"], algorithm)
        rows.append({**identity, "algorithm": algorithm, **score_image(output, slice_data)})
    return rows


def compare_six_algorithms(all_slices: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-slice scores of the six algorithms, and their summary for train, test and all images."""
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        rows_per_slice = list(pool.map(score_six_algorithms_on_one_slice, all_slices))
    per_slice = pd.DataFrame([row for rows in rows_per_slice for row in rows])

    by_split = summarise(per_slice, ["split", "algorithm"], METRIC_COLUMNS)
    all_images = summarise(per_slice, ["algorithm"], METRIC_COLUMNS)
    all_images.insert(0, "split", "all")
    comparison = pd.concat([by_split, all_images], ignore_index=True)
    return per_slice, comparison


def print_comparison(comparison: pd.DataFrame) -> None:
    """Print mean PSNR and CNR (and the medians) of the six algorithms per split."""
    for split in ["train", "test", "all"]:
        rows = comparison[comparison["split"] == split].copy()
        rows["algorithm"] = rows["algorithm"].map(DISPLAY_NAMES)
        print(f"    {split.upper()} ({int(rows['n_slices'].iloc[0])} images)")
        print(rows[["algorithm", "psnr_mean", "cnr_mean", "psnr_median", "cnr_median", "edge_ratio_median"]]
              .round(2).to_string(index=False))


def choose_phase1_output(comparison: pd.DataFrame) -> dict:
    """Apply the Phase 1 rule on the TRAINING rows, with the mean and with the median.

    RULE (config.py): keep the algorithms whose training PSNR is at least
    config.PHASE1_MIN_PSNR_DB, then take the one with the highest training CNR.

    Outputs:
        {"mean": winner by the means, "median": winner by the medians}
    """
    train = comparison[(comparison["split"] == "train") & (comparison["algorithm"] != "normalised_input")]
    winners = {}
    for statistic in ("mean", "median"):
        allowed = train[train[f"psnr_{statistic}"] >= config.PHASE1_MIN_PSNR_DB]
        winners[statistic] = allowed.loc[allowed[f"cnr_{statistic}"].idxmax(), "algorithm"]
    return winners


# =============================================================================
# Figures
# =============================================================================
def figure_normalisation(slice_data: dict) -> None:
    """Full-range stretching vs percentile limits: image, kidney zoom and histogram for each."""
    raw, kidney = slice_data["hu"], slice_data["ground_truth"]
    options = {"full range (min-max) - used": (None, None)}
    for low_percent, high_percent in config.NORMALISATION_PERCENTILE_CANDIDATES:
        low, high = np.percentile(raw, (low_percent, high_percent))
        options[f"percentiles {low_percent}-{high_percent}"] = (low, high)

    box = kidney_zoom_box(kidney)
    figure, axes = plt.subplots(len(options), 3, figsize=(12, 3.6 * len(options)))
    for row, (name, (low, high)) in enumerate(options.items()):
        normalised = enh.normalise_by_contrast_stretching(raw, low, high)
        kidney_levels = normalised[kidney]
        cnr_value = metrics.cnr(normalised, kidney, slice_data["ring"])
        show(axes[row, 0], normalised, f"{name}\nCNR {cnr_value:.2f}")
        show(axes[row, 1], normalised, f"kidney zoom: {len(np.unique(kidney_levels))} distinct grey levels, "
                                       f"{100 * np.mean(kidney_levels == 255):.1f}% clipped white", box)
        outline_kidney(axes[row, 1], kidney, box)
        axes[row, 2].hist(normalised.ravel(), bins=256, range=(0, 256), color="0.6", label="whole slice")
        axes[row, 2].hist(kidney_levels, bins=256, range=(0, 256), color="tab:green", label="kidney")
        axes[row, 2].set_yscale("log")  # the air peak would otherwise hide everything else
        axes[row, 2].set_xlabel("grey level")
        axes[row, 2].set_ylabel("pixels (log scale)")
        axes[row, 2].legend(fontsize=7, frameon=False)
    figure.suptitle(f"Normalisation by contrast stretching - case {slice_data['case_id']} "
                    f"slice {slice_data['slice_index']} (training). Green = ground-truth kidney.")
    save_figure(figure, "step2_normalisation.png")


def figure_six_algorithms(slice_data: dict, file_name: str, split_label: str) -> None:
    """The normalised slice and the six outputs: full slice and kidney zoom, with CNR and PSNR."""
    images = {"normalised_input": slice_data["normalised"]}
    for algorithm in config.PHASE1_ALGORITHMS:
        images[algorithm] = enh.apply_phase1_algorithm(slice_data["normalised"], algorithm)

    box = kidney_zoom_box(slice_data["ground_truth"])
    figure, axes = plt.subplots(2, len(images), figsize=(3.1 * len(images), 7.8))
    for column, (algorithm, image) in enumerate(images.items()):
        scores = score_image(image, slice_data)
        show(axes[0, column], image, f"{DISPLAY_NAMES[algorithm]}\nCNR {scores['cnr']:.2f} | "
                                     f"PSNR {psnr_text(scores['psnr'])}")
        show(axes[1, column], image, "zoom on kidney", box)
        outline_kidney(axes[1, column], slice_data["ground_truth"], box)
    figure.suptitle(f"Six Phase 1 algorithms, each applied to the normalised slice - case {slice_data['case_id']} "
                    f"slice {slice_data['slice_index']} ({split_label}). Green = ground-truth kidney.")
    save_figure(figure, file_name)


def figure_smoothing(slice_data: dict) -> None:
    """The three smoothing filters: full slice, kidney-edge zoom, and what each one removed."""
    normalised = slice_data["normalised"]
    results = {
        "normalised input": normalised,
        f"median {config.MEDIAN_KERNEL_SIZE}x{config.MEDIAN_KERNEL_SIZE}": enh.median_filter(normalised),
        f"bilateral filter\nrange sigma {config.BILATERAL_SIGMA_COLOUR}, spatial sigma {config.BILATERAL_SIGMA_SPACE}":
            enh.bilateral_filter(normalised),
        f"Gaussian low-pass D0 {config.GAUSSIAN_LOWPASS_CUTOFF_D0}": enh.gaussian_lowpass_filter(normalised),
    }
    box = kidney_zoom_box(slice_data["ground_truth"])
    figure, axes = plt.subplots(3, len(results), figsize=(3.4 * len(results), 10.5))
    for column, (name, image) in enumerate(results.items()):
        scores = score_image(image, slice_data)
        show(axes[0, column], image, f"{name}\nCNR {scores['cnr']:.2f} | PSNR {psnr_text(scores['psnr'])} | "
                                     f"edge {scores['edge_ratio']:.2f}")
        axes[0, column].add_patch(Rectangle((box[2], box[0]), box[3] - box[2], box[1] - box[0],
                                            fill=False, edgecolor="yellow", linewidth=0.8))
        show(axes[1, column], image, "zoom on kidney edge", box)
        # What the filter took away: ideally only grainy noise, no kidney outline.
        removed = normalised.astype(float) - image.astype(float)
        show(axes[2, column], removed, "removed (input - output)", box, cmap="seismic", vmin=-8, vmax=8)
    figure.suptitle(f"Smoothing filters - case {slice_data['case_id']} slice {slice_data['slice_index']} (training). "
                    "Bottom row: a kidney outline = the filter removed edge, not just noise.", fontsize=10)
    save_figure(figure, "step2_smoothing_comparison.png")


def figure_bilateral_sweep(tuning_table: pd.DataFrame) -> None:
    """Heatmaps of median training CNR and edge ratio over range sigma x spatial sigma."""
    rows = tuning_table[tuning_table["algorithm"] == "bilateral"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for axis, column, title in [(axes[0], "cnr_median", "median CNR (higher = better)"),
                                (axes[1], "edge_ratio_median", "median edge-strength ratio (1 = edges kept)")]:
        grid = rows.pivot(index="sigma_colour", columns="sigma_space", values=column)
        image = axis.imshow(grid.values, cmap="Blues", aspect="auto")
        axis.set_xticks(range(len(grid.columns)), [f"{v:g}" for v in grid.columns])
        axis.set_yticks(range(len(grid.index)), [f"{v:g}" for v in grid.index])
        axis.set_xlabel("spatial sigma (pixels)")
        axis.set_ylabel("range sigma (grey levels)")
        axis.set_title(title, fontsize=9)
        midpoint = (np.nanmax(grid.values) + np.nanmin(grid.values)) / 2
        for r in range(grid.shape[0]):
            for c in range(grid.shape[1]):
                value = grid.values[r, c]
                axis.text(c, r, f"{value:.2f}", ha="center", va="center", fontsize=8,
                          color="white" if value > midpoint else "black")
        figure.colorbar(image, ax=axis)
    figure.suptitle(f"Bilateral filter sweep on 48 training slices. Chosen: range sigma {config.BILATERAL_SIGMA_COLOUR}, "
                    f"spatial sigma {config.BILATERAL_SIGMA_SPACE} (highest CNR with edge ratio >= "
                    f"{config.MIN_EDGE_STRENGTH_RATIO})")
    save_figure(figure, "step2_bilateral_sweep.png")


def figure_lowpass_and_median_sweep(tuning_table: pd.DataFrame) -> None:
    """CNR and edge ratio (separate panels) against the Gaussian low-pass D0 and the median kernel."""
    lowpass = tuning_table[tuning_table["algorithm"] == "gaussian_lowpass"].sort_values("cutoff_d0")
    median = tuning_table[tuning_table["algorithm"] == "median"].sort_values("kernel")
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), sharex="col")
    for column, (rows, x_column, x_label, chosen) in enumerate([
            (lowpass, "cutoff_d0", "Gaussian low-pass cut-off D0 (frequency pixels)", config.GAUSSIAN_LOWPASS_CUTOFF_D0),
            (median, "kernel", "median kernel size", config.MEDIAN_KERNEL_SIZE)]):
        for row, (metric, y_label) in enumerate([("cnr_median", "median CNR"),
                                                 ("edge_ratio_median", "median edge-strength ratio")]):
            axis = axes[row, column]
            axis.plot(rows[x_column], rows[metric], marker="o", markersize=5, linewidth=1.5, color="tab:blue")
            axis.axvline(chosen, color="0.5", linestyle="--", linewidth=1, label="chosen")
            if metric == "edge_ratio_median":
                axis.axhline(config.MIN_EDGE_STRENGTH_RATIO, color="tab:red", linestyle=":", linewidth=1,
                             label=f"minimum {config.MIN_EDGE_STRENGTH_RATIO}")
            axis.set_ylabel(y_label)
            axis.grid(alpha=0.3)
            axis.legend(fontsize=7, frameon=False)
        axes[1, column].set_xlabel(x_label)
    figure.suptitle("Smoothing strength vs CNR and edge strength (48 training slices). "
                    "Rule: highest CNR that keeps the edge ratio above the red line.", fontsize=10)
    save_figure(figure, "step2_lowpass_and_median_sweep.png")


def figure_he_vs_clahe(slice_data: dict) -> None:
    """Normalised input vs global HE vs chosen CLAHE, with their histograms."""
    normalised = slice_data["normalised"]
    images = {"normalised input": normalised,
              "global histogram equalisation": enh.histogram_equalisation(normalised),
              f"CLAHE clip {config.CLAHE_CLIP_LIMIT}, tiles {config.CLAHE_TILE_GRID[0]}x{config.CLAHE_TILE_GRID[1]}":
                  enh.clahe_enhancement(normalised)}
    figure, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    for column, (name, image) in enumerate(images.items()):
        scores = score_image(image, slice_data)
        show(axes[0, column], image, f"{name}\nCNR {scores['cnr']:.2f} | PSNR {psnr_text(scores['psnr'])}")
        axes[1, column].hist(image.ravel(), bins=256, range=(0, 256), color="0.6", label="whole slice")
        axes[1, column].hist(image[slice_data["ground_truth"]], bins=256, range=(0, 256), color="tab:green",
                             label="kidney")
        axes[1, column].set_yscale("log")  # the air peak would otherwise hide everything else
        axes[1, column].set_xlabel("grey level")
        axes[1, column].set_ylabel("pixels (log scale)")
        axes[1, column].legend(fontsize=7, frameon=False)
    figure.suptitle(f"Histogram equalisation vs CLAHE - case {slice_data['case_id']} slice {slice_data['slice_index']} (training)")
    save_figure(figure, "step2_he_vs_clahe.png")


def figure_frequency_filters(slice_data: dict) -> None:
    """For each frequency filter: spectrum before, filter H, H's profile, spectrum after, output image."""
    normalised = slice_data["normalised"]
    filters = [
        ("Gaussian low-pass", f"D0 {config.GAUSSIAN_LOWPASS_CUTOFF_D0}",
         enh.gaussian_lowpass_transfer_function(normalised.shape), enh.gaussian_lowpass_filter(normalised),
         config.GAUSSIAN_LOWPASS_CUTOFF_D0),
        ("homomorphic", f"gL {config.HOMOMORPHIC_GAMMA_LOW}, gH {config.HOMOMORPHIC_GAMMA_HIGH}, "
                        f"D0 {config.HOMOMORPHIC_CUTOFF_D0}",
         enh.gaussian_high_emphasis_filter(normalised.shape), enh.homomorphic_filter(normalised),
         config.HOMOMORPHIC_CUTOFF_D0),
    ]
    spectrum_before = enh.dft_log_magnitude_spectrum(normalised)
    figure, axes = plt.subplots(len(filters), 5, figsize=(19, 4.2 * len(filters)))
    for row, (name, settings, transfer_function, output, cutoff) in enumerate(filters):
        spectrum_after = enh.dft_log_magnitude_spectrum(output)
        # Same colour scale before and after, so the removed / boosted frequencies show as a change.
        colour_range = {"vmin": spectrum_before.min(), "vmax": spectrum_before.max()}
        show(axes[row, 0], spectrum_before, "log-magnitude spectrum BEFORE\n(normalised slice)",
             cmap="magma", **colour_range)
        show(axes[row, 1], transfer_function, f"{name} filter H(u,v)\n{settings}", cmap="Blues")
        profile = transfer_function[transfer_function.shape[0] // 2, transfer_function.shape[1] // 2:]
        axes[row, 2].plot(profile, color="tab:blue", linewidth=1.5)
        axes[row, 2].axvline(cutoff, linestyle="--", color="0.5", linewidth=1, label="D0")
        axes[row, 2].set_xlabel("distance D from centre (frequency pixels)")
        axes[row, 2].set_ylabel("gain H")
        axes[row, 2].set_title(f"{name}: gain vs frequency", fontsize=8)
        axes[row, 2].grid(alpha=0.3)
        axes[row, 2].legend(fontsize=7, frameon=False)
        show(axes[row, 3], spectrum_after, "log-magnitude spectrum AFTER", cmap="magma", **colour_range)
        scores = score_image(output, slice_data)
        show(axes[row, 4], output, f"{name} output\nCNR {scores['cnr']:.2f} | PSNR {psnr_text(scores['psnr'])}")
    figure.suptitle(f"Frequency-domain filters (2D DFT) - case {slice_data['case_id']} "
                    f"slice {slice_data['slice_index']} (training)")
    save_figure(figure, "step2_frequency_filters.png")


def figure_psnr_vs_cnr(comparison: pd.DataFrame) -> None:
    """Training mean PSNR against mean CNR for the six algorithms (one point each, labelled)."""
    rows = comparison[(comparison["split"] == "train") & (comparison["algorithm"] != "normalised_input")]
    input_cnr = comparison[(comparison["split"] == "train")
                           & (comparison["algorithm"] == "normalised_input")]["cnr_mean"].iloc[0]
    figure, axis = plt.subplots(figsize=(7.5, 5))
    axis.scatter(rows["psnr_mean"], rows["cnr_mean"], s=50, color="tab:blue", zorder=3)
    for _, row in rows.iterrows():
        axis.annotate(DISPLAY_NAMES[row["algorithm"]], (row["psnr_mean"], row["cnr_mean"]),
                      textcoords="offset points", xytext=(6, 4), fontsize=8)
    axis.axhline(input_cnr, color="0.5", linestyle="--", linewidth=1, label=f"normalised input CNR {input_cnr:.2f}")
    axis.set_xlabel("mean PSNR vs normalised input (dB)  -> closer to the input")
    axis.set_ylabel("mean CNR (kidney vs ring)  -> kidney stands out more")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8, frameon=False, loc="lower right")
    figure.suptitle("Phase 1: PSNR vs CNR on the 48 training slices (means)")
    save_figure(figure, "step2_psnr_vs_cnr.png")


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    train_slices = load_normalised_slices("train")
    test_slices = load_normalised_slices("test")
    print(f"Training slices: {len(train_slices)}   Test slices: {len(test_slices)} (test is only reported)\n")

    # ---- 0. Normalisation ----
    print("0) Normalisation check (training): full range vs percentile limits")
    normalisation_table = check_normalisation(train_slices)
    save_table(normalisation_table, "step2_normalisation_check.csv")
    print(normalisation_table[["option", "raw_units_per_grey_level_median", "kidney_distinct_grey_levels_median",
                               "kidney_distinct_grey_levels_min", "kidney_clipped_white_pct_max",
                               "cnr_8bit_median", "cnr_change_pct_median", "cnr_change_pct_worst"]]
          .round(2).to_string(index=False))

    # ---- 1. Tuning ----
    print(f"\n1) Tuning each algorithm on the training slices ({os.cpu_count()} slices at a time)")
    tuning_table = tune_on_training(train_slices)
    save_table(tuning_table, "step2_tuning.csv")
    winners = {}
    for algorithm in config.PHASE1_ALGORITHMS:
        winners[algorithm] = pick_best_setting(tuning_table, algorithm)
        row = winners[algorithm]
        print(f"    {DISPLAY_NAMES[algorithm]:24s} {row['setting']:26s} CNR median {row['cnr_median']:.2f} "
              f"(mean {row['cnr_mean']:.2f}) | PSNR median {row['psnr_median']:.1f} dB | "
              f"edge ratio {row['edge_ratio_median']:.3f}")
    print("\n    Chosen on training vs config.py:")
    report_all_choices(winners)

    # ---- 2. Comparison of the six (config.py settings) ----
    print("\n2) The six algorithms with the config.py settings")
    per_slice, comparison = compare_six_algorithms(train_slices + test_slices)
    save_table(per_slice, "step2_phase1_per_slice.csv")
    save_table(comparison, "step2_phase1_comparison.csv")
    print_comparison(comparison)
    winners = choose_phase1_output(comparison)
    print(f"\n    Phase 1 choice (PSNR >= {config.PHASE1_MIN_PSNR_DB} dB, then highest CNR; training): "
          f"by mean -> {winners['mean']}, by median -> {winners['median']}")
    print(f"    config.PHASE1_ALGORITHM_FOR_SEGMENTATION = {config.PHASE1_ALGORITHM_FOR_SEGMENTATION}")

    # ---- 3. Figures ----
    print("\n3) Figures")
    example = find_slice(train_slices, *config.EXAMPLE_TRAIN_SLICE)
    hard_test = find_slice(test_slices, *config.EXAMPLE_HARD_TEST_SLICE)
    figure_normalisation(example)
    figure_six_algorithms(example, "step2_six_algorithms_train_example.png", "training")
    figure_six_algorithms(hard_test, "step2_six_algorithms_hard_test_example.png", "TEST - reported only")
    figure_smoothing(example)
    figure_bilateral_sweep(tuning_table)
    figure_lowpass_and_median_sweep(tuning_table)
    figure_he_vs_clahe(example)
    figure_frequency_filters(example)
    figure_psnr_vs_cnr(comparison)


if __name__ == "__main__":
    main()
