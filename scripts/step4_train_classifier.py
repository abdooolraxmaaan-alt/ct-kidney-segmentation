"""
Step 4 - Phase 3: one feature row per image, and a k-NN for each yes/no label.

Run from the project folder:  .venv/bin/python scripts/step4_train_classifier.py

    1. segment every image (train and test) with the final Phase 2 algorithm and
       measure 19 features on its mask: 10 shape, 5 GLCM, 4 grey-level statistics
       (GLCM and grey levels on the NORMALISED image, not the smoothed Phase 1 output)
    2. the feature table (CSV): one row per image (48 train, 24 test) with case, slice, Kidney
       and Tumor labels, plus 20 all-zero rows (15 train, 5 test)
    3. rank the features on the Tumor label, training images with a non-empty mask (|Cohen's d|)
    4. for each label (Kidney, Tumor): standardise -> k-NN, k tuned by 5-fold CV
       grouped by patient on the training rows; out-of-fold CV scores; then one model
       on all training rows, scored once on the test rows

The Kidney label is trivially separated by the all-zero rows (they have every feature
0); its scores mainly check the pipeline end to end. The Tumor label is the
informative one. Only training rows are used to choose anything.

Outputs:
    results/tables/step4_features.csv               the feature table (config.FEATURE_TABLE_CSV)
    results/tables/step4_feature_list.csv           feature -> group, unit, descriptor name
    results/tables/step4_feature_ranking_tumor.csv
    results/tables/step4_k_tuning.csv
    results/tables/step4_classification_results.csv CV (training) and test, both labels
    models/knn_kidney.joblib, models/knn_tumor.joblib
    results/figures/step4_feature_extraction_example.png
    results/figures/step4_feature_ranking_tumor.png
    results/figures/step4_top_tumor_features.png
    results/figures/step4_k_tuning.png
    results/figures/step4_confusion_matrices.png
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
from scipy import ndimage  # noqa: E402
from skimage.feature import graycomatrix  # noqa: E402
from skimage.measure import regionprops  # noqa: E402
from skimage.morphology import convex_hull_image  # noqa: E402

import config  # noqa: E402
from src import data_loading, metrics  # noqa: E402
from src import phase1_enhancement as enh  # noqa: E402
from src import phase2_segmentation as seg  # noqa: E402
from src import phase3_classification as cls  # noqa: E402

FEATURE_GROUPS = {**dict.fromkeys(cls.SHAPE_FEATURES, "shape"), **dict.fromkeys(cls.GLCM_FEATURES, "GLCM texture"),
                  **dict.fromkeys(cls.GREY_LEVEL_FEATURES, "grey-level statistics")}
GROUP_COLOURS = {"shape": "tab:blue", "GLCM texture": "tab:orange", "grey-level statistics": "tab:green"}
FEATURE_UNITS = {"area_mm2": "mm^2", "perimeter_mm": "mm", "perimeter_to_area": "1/mm", "major_axis_mm": "mm",
                 "minor_axis_mm": "mm", "diameter_mm": "mm", "grey_mean": "grey level", "grey_variance": "grey level^2"}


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


def segment_and_measure(job: tuple[dict, dict]) -> dict:
    """Phase 1 + Phase 2 + Phase 3 features for one slice (one worker's job).

    Returns the slice with its normalised image, final mask and 19 features added.
    """
    slice_data, zones = job
    normalised = enh.normalise_by_contrast_stretching(slice_data["hu"])
    enhanced = enh.enhance_slice(slice_data["hu"])
    body = seg.remove_background(normalised)
    final_mask = seg.segment_slice(enhanced, body, seg.body_geometry(body), zones,
                                   config.FINAL_SEGMENTATION_ALGORITHM)["final"]
    return {**slice_data, "normalised": normalised, "final_mask": final_mask,
            "features": cls.image_features(normalised, final_mask, slice_data["pixel_spacing"])}


def build_feature_table(train_slices: list[dict], test_slices: list[dict]) -> pd.DataFrame:
    """The feature table: real images (train, then test) and the all-zero rows (15 train, 5 test)."""
    rows = [cls.image_row(s, s["features"], "train") for s in train_slices]
    rows += cls.all_zero_rows(config.N_ALL_ZERO_ROWS_TRAIN, "train", first_number=1)
    rows += [cls.image_row(s, s["features"], "test") for s in test_slices]
    rows += cls.all_zero_rows(config.N_ALL_ZERO_ROWS_TEST, "test", first_number=config.N_ALL_ZERO_ROWS_TRAIN + 1)
    table = pd.DataFrame(rows)
    table["case_id"] = table["case_id"].astype("Int64")       # whole numbers; empty for all-zero rows
    table["slice_index"] = table["slice_index"].astype("Int64")
    return table


def classify_label(table: pd.DataFrame, label: str) -> dict:
    """Tune k, score out-of-fold on training, fit on all training rows, score once on test."""
    rows = cls.rows_for_label(table, label)
    train, test = rows[rows["split"] == "train"], rows[rows["split"] == "test"]
    x_train, y_train = train[cls.FEATURE_COLUMNS].to_numpy(), train[label].to_numpy()
    groups = train["cv_group"].to_numpy()

    best_k, k_table = cls.tune_k_by_grouped_cv(x_train, y_train, groups)
    cv_predicted = cls.cross_validated_predictions(x_train, y_train, groups, best_k)
    model = cls.train_final_model(x_train, y_train, best_k)
    cls.save_model(model, label)
    test_predicted = model.predict(test[cls.FEATURE_COLUMNS].to_numpy())

    k_table.insert(0, "label", label)
    results = []
    for evaluation, truth, predicted, n_rows in [("cross-validation (training)", y_train, cv_predicted, len(train)),
                                                 ("test", test[label].to_numpy(), test_predicted, len(test))]:
        scores = metrics.binary_classification_scores(truth, predicted)
        results.append({"label": label, "evaluation": evaluation, "k": best_k, "n_rows": n_rows,
                        "n_positive": int(truth.sum()), **scores})
    return {"k": best_k, "k_table": k_table, "results": results}


def report_choice(name: str, chosen_on_training, value_in_config) -> None:
    """Print the training winner next to what config.py holds, flagging any mismatch."""
    status = "OK" if chosen_on_training == value_in_config else "<-- UPDATE config.py"
    print(f"    {name:20s} training winner: {str(chosen_on_training):6s} config.py: {str(value_in_config):6s} {status}")


# =============================================================================
# Figures
# =============================================================================
def basic_rectangle_corners(piece_mask: np.ndarray) -> np.ndarray:
    """Corners (row, col) of the basic rectangle, the same construction as cls.basic_rectangle_extent."""
    rows, cols = np.nonzero(piece_mask)
    coordinates = np.column_stack([rows, cols]).astype(np.float64)
    centre = coordinates.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(coordinates - centre, rowvar=False))
    projected = (coordinates - centre) @ axes
    low, high = projected.min(axis=0) - 0.5, projected.max(axis=0) + 0.5
    corners = np.array([[low[0], low[1]], [low[0], high[1]], [high[0], high[1]], [high[0], low[1]], [low[0], low[1]]])
    return corners @ axes.T + centre


def figure_feature_extraction(example: dict, row: pd.Series) -> None:
    """How the features are measured on one training image: shape overlays, a GLCM, the histogram, the values."""
    mask, normalised = example["final_mask"], example["normalised"]
    labelled, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    rows, cols = np.nonzero(mask)
    box = (max(rows.min() - 25, 0), rows.max() + 25, max(cols.min() - 25, 0), cols.max() + 25)

    figure, axes = plt.subplots(1, 4, figsize=(24, 6.4), gridspec_kw={"width_ratios": [1.6, 1, 1, 1.05]})
    axes[0].imshow(normalised, cmap="gray", vmin=0, vmax=255)
    axes[0].contour(mask, levels=[0.5], colors=config.PREDICTED_CONTOUR_COLOUR, linewidths=0.9)
    for piece in regionprops(labelled):
        piece_mask = labelled == piece.label
        axes[0].contour(convex_hull_image(piece_mask), levels=[0.5], colors="deepskyblue", linewidths=0.8,
                        linestyles="dashed")
        corners = basic_rectangle_corners(piece_mask)
        axes[0].plot(corners[:, 1], corners[:, 0], color="yellow", linewidth=0.9)
        centre_row, centre_col = piece.centroid
        angle = piece.orientation
        for length, (d_row, d_col) in [(piece.axis_major_length, (np.cos(angle), np.sin(angle))),
                                       (piece.axis_minor_length, (-np.sin(angle), np.cos(angle)))]:
            half = length / 2
            axes[0].plot([centre_col - d_col * half, centre_col + d_col * half],
                         [centre_row - d_row * half, centre_row + d_row * half], color="orange", linewidth=0.9)
    axes[0].set_xlim(box[2], box[3])
    axes[0].set_ylim(box[1], box[0])
    axes[0].set_title("my mask (red), convex hull (blue dashed),\nbasic rectangle (yellow), major/minor axes (orange)",
                      fontsize=9)
    axes[0].axis("off")

    # GLCM at 0 degrees, inside the mask only, shown over the grey levels the kidney uses.
    values = normalised[mask]
    low, high = int(values.min()), int(values.max())
    inside = (normalised.astype(np.int32) + 1) * mask
    glcm = graycomatrix(inside.astype(np.uint16), distances=[1], angles=[0], levels=257, symmetric=True)[1:, 1:, 0, 0]
    shown = glcm[low:high + 1, low:high + 1].astype(np.float64)
    image = axes[1].imshow(np.log1p(shown), cmap="Blues", extent=(low - 0.5, high + 0.5, high + 0.5, low - 0.5))
    axes[1].set_xlabel("neighbour's grey level j")
    axes[1].set_ylabel("pixel's grey level i")
    axes[1].set_title("co-occurrence matrix, 0 degrees, distance 1\n(inside the mask; colour = log(1 + count))", fontsize=9)
    figure.colorbar(image, ax=axes[1], fraction=0.046)

    axes[2].hist(values, bins=np.arange(low, high + 2) - 0.5, color="tab:green")
    axes[2].axvline(values.mean(), color="black", linestyle="--", linewidth=1, label=f"mean {values.mean():.1f}")
    axes[2].set_xlabel("grey level (normalised image)")
    axes[2].set_ylabel("pixels")
    axes[2].legend(fontsize=8, frameon=False)
    axes[2].set_title("grey-level histogram inside the mask\n(source of the 4 statistical moments)", fontsize=9)
    axes[2].grid(alpha=0.3)

    lines = [f"{name:18s} {row[name]:>10.3f}" for name in cls.FEATURE_COLUMNS]
    axes[3].text(0.0, 1.0, "\n".join(lines), family="monospace", fontsize=9, va="top")
    axes[3].set_title("the 19 features of this image (one CSV row)", fontsize=9)
    axes[3].axis("off")
    figure.suptitle(f"Phase 3 features - case {example['case_id']} slice {example['slice_index']} (training)")
    figure.tight_layout()
    save_figure(figure, "step4_feature_extraction_example.png")


def figure_feature_ranking(ranking: pd.DataFrame, n_images: int) -> None:
    """|Cohen's d| of every feature on the Tumor label (training), coloured by feature group."""
    ordered = ranking.iloc[::-1]  # largest at the top
    figure, axis = plt.subplots(figsize=(9, 7))
    colours = [GROUP_COLOURS[FEATURE_GROUPS[name]] for name in ordered["feature"]]
    axis.barh(ordered["feature"], ordered["abs_cohens_d"], color=colours, height=0.65)
    for position, (_, row) in enumerate(ordered.iterrows()):
        sign = "higher" if row["cohens_d"] > 0 else "lower"
        axis.text(row["abs_cohens_d"] + 0.01, position, f"{row['abs_cohens_d']:.2f} ({sign} with tumour)",
                  va="center", fontsize=8)
    for value, name in [(0.2, "small"), (0.5, "medium"), (0.8, "large")]:
        axis.axvline(value, color="0.6", linestyle=":", linewidth=1)
        axis.text(value, len(ordered) - 0.4, name, fontsize=7, color="0.4", ha="center")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colour) for colour in GROUP_COLOURS.values()]
    axis.legend(handles, GROUP_COLOURS.keys(), fontsize=8, frameon=False, loc="lower right")
    axis.set_xlabel("|Cohen's d| (tumour vs no tumour)")
    axis.set_xlim(0, max(1.0, ranking["abs_cohens_d"].max() * 1.45))
    axis.grid(axis="x", alpha=0.3)
    axis.set_title(f"Feature importance on the Tumor label - {n_images} training images (non-empty mask)", fontsize=10)
    figure.tight_layout()
    save_figure(figure, "step4_feature_ranking_tumor.png")


def figure_top_tumor_features(table: pd.DataFrame, ranking: pd.DataFrame, n_features: int = 4) -> None:
    """The best-ranked Tumor features: each training image as a dot, by tumour / no tumour."""
    train = table[(table["split"] == "train") & (table["Kidney"] == 1) & (table["area_mm2"] > 0)]
    top = ranking["feature"].head(n_features).tolist()
    figure, axes = plt.subplots(1, n_features, figsize=(4.2 * n_features, 4.6))
    random_generator = np.random.default_rng(config.RANDOM_SEED)  # fixed jitter so the figure is reproducible
    for axis, feature in zip(axes, top):
        groups = [train[train["Tumor"] == value][feature] for value in (0, 1)]
        axis.boxplot(groups, tick_labels=["no tumour", "tumour"], showfliers=False, widths=0.5)
        for position, values in enumerate(groups, start=1):
            jitter = random_generator.uniform(-0.12, 0.12, len(values))
            axis.scatter(position + jitter, values, s=14, color="tab:blue", alpha=0.7, zorder=3)
        d = ranking.set_index("feature").loc[feature, "cohens_d"]
        axis.set_title(f"{feature}\n{cls.DESCRIPTOR_NAMES[feature]}\nCohen's d = {d:.2f}", fontsize=8)
        axis.grid(axis="y", alpha=0.3)
    figure.suptitle(f"Top-ranked features for the Tumor label ({len(train)} training images with a non-empty mask; "
                    "one dot per image)", fontsize=10)
    figure.tight_layout()
    save_figure(figure, "step4_top_tumor_features.png")


def figure_k_tuning(k_tables: pd.DataFrame, chosen: dict) -> None:
    """Cross-validated F1 against k for both labels, the chosen k marked."""
    figure, axis = plt.subplots(figsize=(8, 4.8))
    for label, colour in zip(config.LABELS, ["tab:blue", "tab:orange"]):
        rows = k_tables[k_tables["label"] == label]
        axis.plot(rows["k"], rows["f1"], marker="o", markersize=6, linewidth=1.8, color=colour, label=label)
        best = rows[rows["k"] == chosen[label]].iloc[0]
        axis.scatter([best["k"]], [best["f1"]], s=140, facecolors="none", edgecolors=colour, linewidths=1.8, zorder=4)
        axis.annotate(f"{label}: k = {chosen[label]}", (best["k"], best["f1"]), textcoords="offset points",
                      xytext=(10, -14 if label == "Tumor" else 8), fontsize=8, color="black")
    axis.set_xlabel("k (number of neighbours)")
    axis.set_ylabel("cross-validated F1 (5 folds grouped by patient)")
    axis.set_xticks(config.KNN_K_CANDIDATES)
    axis.set_ylim(0, 1.05)
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8, frameon=False, loc="lower left")
    axis.set_title("Choosing k on the training rows (circle = chosen; ties -> smallest k)", fontsize=10)
    figure.tight_layout()
    save_figure(figure, "step4_k_tuning.png")


def figure_confusion_matrices(results: pd.DataFrame) -> None:
    """2 x 2 confusion matrices: rows = label, columns = cross-validation (training) and test."""
    figure, axes = plt.subplots(len(config.LABELS), 2, figsize=(10, 9.5))
    for row_number, label in enumerate(config.LABELS):
        for column, evaluation in enumerate(["cross-validation (training)", "test"]):
            result = results[(results["label"] == label) & (results["evaluation"] == evaluation)].iloc[0]
            matrix = np.array([[result["true_negatives"], result["false_positives"]],
                               [result["false_negatives"], result["true_positives"]]])
            axis = axes[row_number, column]
            axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max(matrix.max(), 1))
            for (r, c), value in np.ndenumerate(matrix):
                axis.text(c, r, str(value), ha="center", va="center", fontsize=14,
                          color="white" if value > matrix.max() / 2 else "black")
            axis.set_xticks([0, 1], ["predicted 0", "predicted 1"])
            axis.set_yticks([0, 1], [f"true 0", f"true 1"])
            axis.set_title(f"{label} - {evaluation} (k = {result['k']})\naccuracy {result['accuracy']:.2f} | "
                           f"sensitivity {result['recall']:.2f} | specificity {result['specificity']:.2f} | "
                           f"F1 {result['f1']:.2f}", fontsize=9)
    figure.suptitle("k-NN confusion matrices (rows = true class, columns = predicted)", fontsize=11)
    figure.tight_layout()
    save_figure(figure, "step4_confusion_matrices.png")


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    zones = seg.load_zones()
    print("1) Segmenting every image (final Phase 2 algorithm) and measuring its 19 features")
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        train_slices = list(pool.map(segment_and_measure, [(s, zones) for s in data_loading.load_split("train")]))
        test_slices = list(pool.map(segment_and_measure, [(s, zones) for s in data_loading.load_split("test")]))
    for name, slices in [("train", train_slices), ("test", test_slices)]:
        empty = sum(not s["final_mask"].any() for s in slices)
        print(f"    {name}: {len(slices)} images, {empty} with an empty mask (all-zero features)")

    # ---- 2. The feature table ----
    print("\n2) The feature table (CSV)")
    table = build_feature_table(train_slices, test_slices)
    config.FEATURE_TABLE_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(config.FEATURE_TABLE_CSV, index=False)
    print(f"    saved {config.FEATURE_TABLE_CSV.relative_to(config.PROJECT_ROOT)}: {len(table)} rows "
          f"({(table['split'] == 'train').sum()} train incl. {config.N_ALL_ZERO_ROWS_TRAIN} all-zero, "
          f"{(table['split'] == 'test').sum()} test incl. {config.N_ALL_ZERO_ROWS_TEST} all-zero)")
    print(table.groupby("split")[config.LABELS].sum().to_string())
    feature_list = pd.DataFrame({"feature": cls.FEATURE_COLUMNS,
                                 "group": [FEATURE_GROUPS[f] for f in cls.FEATURE_COLUMNS],
                                 "unit": [FEATURE_UNITS.get(f, "-") for f in cls.FEATURE_COLUMNS],
                                 "descriptor_name": [cls.DESCRIPTOR_NAMES[f] for f in cls.FEATURE_COLUMNS]})
    save_table(feature_list, "step4_feature_list.csv")

    # ---- 3. Ranking on the Tumor label (training, real images) ----
    print("\n3) Feature ranking on the Tumor label (training images only)")
    # Images whose mask came out empty are left out of the ranking: their features are
    # placeholders (0), not measurements, and one such row can swing Cohen's d a lot.
    # (The k-NN models still use every row of the CSV.)
    training_images = table[(table["split"] == "train") & (table["Kidney"] == 1) & (table["area_mm2"] > 0)]
    print(f"    {len(training_images)} training images with a non-empty mask")
    ranking = cls.rank_features_by_cohens_d(training_images, "Tumor")
    save_table(ranking, "step4_feature_ranking_tumor.csv")
    print(ranking[["rank", "feature", "cohens_d", "abs_cohens_d"]].round(3).to_string(index=False))

    # ---- 4. k-NN per label ----
    print("\n4) k-NN per label (k tuned by grouped 5-fold CV on training rows)")
    k_tables, results, chosen = [], [], {}
    for label in config.LABELS:
        outcome = classify_label(table, label)
        chosen[label] = outcome["k"]
        k_tables.append(outcome["k_table"])
        results.extend(outcome["results"])
        report_choice(f"k for {label}", outcome["k"], config.KNN_K_FOR_LABEL[label])
    k_tables = pd.concat(k_tables, ignore_index=True)
    results = pd.DataFrame(results)
    save_table(k_tables, "step4_k_tuning.csv")
    save_table(results, "step4_classification_results.csv")
    print(results[["label", "evaluation", "k", "n_rows", "n_positive", "true_negatives", "false_positives",
                   "false_negatives", "true_positives", "accuracy", "recall", "specificity", "f1"]]
          .rename(columns={"recall": "sensitivity"}).round(3).to_string(index=False))

    # ---- Figures ----
    print("\n5) Figures")
    example = next(s for s in train_slices if (s["case_id"], s["slice_index"]) == config.EXAMPLE_TRAIN_SLICE)
    example_row = table[(table["case_id"] == example["case_id"]) & (table["slice_index"] == example["slice_index"])].iloc[0]
    figure_feature_extraction(example, example_row)
    figure_feature_ranking(ranking, int(((table["split"] == "train") & (table["area_mm2"] > 0)).sum()))
    figure_top_tumor_features(table, ranking)
    figure_k_tuning(k_tables, chosen)
    figure_confusion_matrices(results)


if __name__ == "__main__":
    main()
