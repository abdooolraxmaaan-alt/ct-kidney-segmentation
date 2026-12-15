"""
Phase 3 (shared format) - k-NN on the shared feature rows.

Run from the project folder:
    .venv/bin/python scripts/phase3_train_classifier.py                   # my rows (default table)
    .venv/bin/python scripts/phase3_train_classifier.py --features PATH   # another table, e.g. a combined one

Input: results/tables/phase3_shared_features.csv (config.SHARED_FEATURE_TABLE_CSV), or --features.
The classifier's inputs are ONLY the 30 feature columns (shared_features.FEATURES), selected by
name; member, organ, case, slice, split, image_id and the label columns never are.

For each target:
    standardise (fitted on the training rows only) -> k-NN. k is chosen by 5-fold
    cross-validation on the training rows, grouped by patient (each all-zero row is its own
    group), scored by F1, ties -> the smaller k. Then one model on all training rows, scored
    once on the test rows.
Targets:
    has_kidney - my organ's label, the main target: all my rows, including the all-zero rows
    has_tumor  - my real rows only (no all-zero rows): can kidney-mask features detect tumour?
    own_organ  - only when the table also holds other members' rows: trained on EVERY training
                 row, with the target built per row (has_kidney on kidney rows, has_tumor on
                 tumour rows), and tested on my test rows only. With only my rows in the table it
                 must equal has_kidney exactly; the script runs it as a check and stops if not.
Feature ranking: |Cohen's d| of each of the 30 features on has_tumor, my real training rows
with a non-empty mask.

Everything is chosen on the training rows. The test rows are scored once, after the model is
fixed, and nothing is changed afterwards.

Outputs:
    results/tables/phase3_classification_results.csv   CV (training) and test scores per target
    results/tables/phase3_k_tuning.csv                  CV scores for every k, per target
    results/tables/phase3_feature_ranking.csv           the 30 features by |Cohen's d| on has_tumor
    results/figures/phase3_confusion_matrices.png
    models/knn_has_kidney.joblib, models/knn_has_tumor.joblib
    (+ models/knn_own_organ.joblib when the table holds other members' rows)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")  # save figures to file without opening windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from src import metrics  # noqa: E402
from src import phase3_classification as cls  # noqa: E402
from src import shared_features as shared  # noqa: E402

# Case number of the all-zero rows (shared convention: they are not real slices).
ALL_ZERO_CASE = -1
# Which label column is a row's "own organ" label, by its organ column.
OWN_ORGAN_LABEL = {"kidney": "has_kidney", "tumor": "has_tumor"}
EVALUATIONS = ["cross-validation (training)", "test"]
# Which rows each target uses (written into the results table).
ROWS_USED = {"has_kidney": "my rows, incl. all-zero",
             "has_tumor": "my real rows (no all-zero)",
             "own_organ": "trained on all members' rows; tested on my rows"}
RESULT_COLUMNS = ["target", "evaluation", "rows_used", "k", "n_rows", "n_positive",
                  "true_negatives", "false_positives", "false_negatives", "true_positives",
                  "accuracy", "sensitivity", "specificity", "precision", "f1"]


# =============================================================================
# The table and its rows
# =============================================================================
def load_feature_table(path: Path) -> pd.DataFrame:
    """Read a shared feature table and check it can be used.

    Inputs:
        path: CSV with (at least) the shared columns (shared_features.COLUMNS).
    Outputs:
        The table as a DataFrame.
    """
    table = pd.read_csv(path)
    missing = [column for column in shared.COLUMNS if column not in table.columns]
    if missing:
        raise ValueError(f"{path.name} lacks the shared columns {missing}")
    if table[shared.FEATURES].isna().any().any():
        raise ValueError(f"{path.name} has missing feature values")
    unknown_organs = set(table["organ"]) - set(OWN_ORGAN_LABEL)
    if unknown_organs:
        raise ValueError(f"unknown organ values {unknown_organs}; expected {list(OWN_ORGAN_LABEL)}")
    if not (table["member"] == shared.MEMBER).any():
        raise ValueError(f"no rows with member = {shared.MEMBER}")
    return table


def cv_groups(table: pd.DataFrame) -> pd.Series:
    """Cross-validation group of every row: the patient for a real image, the row itself
    for an all-zero row (so grouped folds can place each all-zero row anywhere).

    Grouping by patient keeps every slice of one patient in the same fold, so a patient is
    never in both the part a fold trains on and the part it is scored on.
    """
    patient = "case_" + table["case"].astype(str)
    own_row = "all_zero_row_" + table.index.astype(str)
    return pd.Series(np.where(table["case"] == ALL_ZERO_CASE, own_row, patient), index=table.index)


def own_organ_labels(table: pd.DataFrame) -> pd.Series:
    """One label per row: has_kidney on kidney rows, has_tumor on tumour rows."""
    labels = pd.Series(0, index=table.index)
    for organ, label_column in OWN_ORGAN_LABEL.items():
        rows = table["organ"] == organ
        labels[rows] = table.loc[rows, label_column]
    return labels


def rows_and_labels(table: pd.DataFrame, target: str) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Which rows a target trains and is tested on, and its 0/1 answers.

    Inputs:
        table: the feature table.
        target: "has_kidney", "has_tumor" or "own_organ".
    Outputs:
        (training rows, test rows, labels) - two True/False row selections and the label of every row.
    """
    mine = table["member"] == shared.MEMBER
    real = table["case"] != ALL_ZERO_CASE
    training, test = table["split"] == "train", table["split"] == "test"
    if target == "has_kidney":
        return mine & training, mine & test, table["has_kidney"]
    if target == "has_tumor":
        return mine & real & training, mine & real & test, table["has_tumor"]
    if target == "own_organ":
        return training, mine & test, own_organ_labels(table)
    raise ValueError(f"unknown target {target}")


# =============================================================================
# Classifier
# =============================================================================
def scores_row(truth: np.ndarray, predicted: np.ndarray) -> dict:
    """Confusion-matrix counts and scores, with recall named sensitivity (TP / (TP + FN))."""
    scores = metrics.binary_classification_scores(truth, predicted)
    scores["sensitivity"] = scores.pop("recall")
    return scores


def evaluate_target(table: pd.DataFrame, target: str) -> dict:
    """Choose k on the training rows, fit one model on all of them, score the test rows once.

    Inputs:
        table: the feature table.
        target: "has_kidney", "has_tumor" or "own_organ" (see rows_and_labels).
    Outputs:
        {"k", "k_table", "model", "cv_predicted", "test_predicted", "results" (two result rows)}
    """
    training_rows, test_rows, labels = rows_and_labels(table, target)
    # Only the 30 feature columns, by name. Passing a DataFrame makes the model remember
    # the column names, so it refuses a table whose columns are different or reordered.
    x_train, y_train = table.loc[training_rows, shared.FEATURES], labels[training_rows].to_numpy()
    groups = cv_groups(table)[training_rows].to_numpy()

    # 1. Training rows only: k by grouped 5-fold CV (F1, ties -> smaller k), out-of-fold predictions.
    #    In every fold the standardiser is fitted on that fold's training part only.
    best_k, k_table = cls.tune_k_by_grouped_cv(x_train, y_train, groups)
    cv_predicted = cls.cross_validated_predictions(x_train, y_train, groups, best_k)
    # 2. One model (standardiser + k-NN) on all training rows.
    model = cls.train_final_model(x_train, y_train, best_k)
    # 3. Scored once on the test rows.
    x_test, y_test = table.loc[test_rows, shared.FEATURES], labels[test_rows].to_numpy()
    test_predicted = model.predict(x_test)

    results = []
    for evaluation, truth, predicted in [(EVALUATIONS[0], y_train, cv_predicted),
                                         (EVALUATIONS[1], y_test, test_predicted)]:
        results.append({"target": target, "evaluation": evaluation, "rows_used": ROWS_USED[target],
                        "k": best_k, "n_rows": len(truth), "n_positive": int(truth.sum()),
                        **scores_row(truth, predicted)})
    k_table = k_table.rename(columns={"recall": "sensitivity"})
    k_table.insert(0, "target", target)
    return {"k": best_k, "k_table": k_table, "model": model, "cv_predicted": cv_predicted,
            "test_predicted": test_predicted, "results": results}


def check_own_organ_equals_has_kidney(own_organ: dict, has_kidney: dict) -> None:
    """With only my rows in the table, the own-organ mode must reproduce has_kidney exactly:
    same chosen k, same CV scores for every k, same CV and test predictions."""
    same = (own_organ["k"] == has_kidney["k"]
            and own_organ["k_table"].drop(columns="target").equals(has_kidney["k_table"].drop(columns="target"))
            and np.array_equal(own_organ["cv_predicted"], has_kidney["cv_predicted"])
            and np.array_equal(own_organ["test_predicted"], has_kidney["test_predicted"]))
    if not same:
        raise RuntimeError("own-organ mode on my rows only does not reproduce has_kidney")


# =============================================================================
# Feature ranking
# =============================================================================
def feature_group(feature: str) -> str:
    """Which family a shared feature belongs to."""
    if feature in shared.SHAPE_COLUMNS:
        return "shape"
    if feature in shared.GLCM_COLUMNS:
        return "GLCM texture"
    return "grey-level statistics"


def rank_features_on_tumour(table: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Rank the 30 features by |Cohen's d| on has_tumor (training rows only).

    Uses my real training rows. Rows whose predicted mask came out empty are left out:
    their features are placeholders (0), not measurements.

    Outputs:
        (ranking table, number of images used)
    """
    rows = table[(table["member"] == shared.MEMBER) & (table["case"] != ALL_ZERO_CASE)
                 & (table["split"] == "train")]
    empty_mask = (rows[shared.FEATURES] == 0).all(axis=1)
    rows = rows[~empty_mask]
    tumour, no_tumour = rows[rows["has_tumor"] == 1], rows[rows["has_tumor"] == 0]
    ranking = []
    for feature in shared.FEATURES:
        d = cls.cohens_d(tumour[feature], no_tumour[feature])
        ranking.append({"feature": feature, "group": feature_group(feature),
                        "mean_tumour": tumour[feature].mean(), "mean_no_tumour": no_tumour[feature].mean(),
                        "cohens_d": d, "abs_cohens_d": abs(d)})
    ranking = pd.DataFrame(ranking).sort_values("abs_cohens_d", ascending=False).reset_index(drop=True)
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    return ranking, len(rows)


# =============================================================================
# Outputs
# =============================================================================
def save_table(table: pd.DataFrame, path: Path) -> None:
    """Write a CSV with numbers rounded for readability."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(path, index=False)
    print(f"    saved {path.relative_to(config.PROJECT_ROOT)}")


def figure_confusion_matrices(results: pd.DataFrame, targets: list[str]) -> None:
    """2 x 2 confusion matrices: one row per target, columns = cross-validation (training) and test."""
    figure, axes = plt.subplots(len(targets), 2, figsize=(10, 4.9 * len(targets)), squeeze=False)
    cell_names = [["TN", "FP"], ["FN", "TP"]]
    for row_number, target in enumerate(targets):
        for column, evaluation in enumerate(EVALUATIONS):
            result = results[(results["target"] == target) & (results["evaluation"] == evaluation)].iloc[0]
            matrix = np.array([[result["true_negatives"], result["false_positives"]],
                               [result["false_negatives"], result["true_positives"]]])
            axis = axes[row_number, column]
            axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max(matrix.max(), 1))
            for (r, c), value in np.ndenumerate(matrix):
                axis.text(c, r, f"{value}\n{cell_names[r][c]}", ha="center", va="center", fontsize=13,
                          color="white" if value > matrix.max() / 2 else "black")
            axis.set_xticks([0, 1], ["predicted 0", "predicted 1"])
            axis.set_yticks([0, 1], ["true 0", "true 1"])
            axis.set_title(f"{target} - {evaluation}\n{result['rows_used']}, {result['n_rows']} rows, k = {result['k']}\n"
                           f"accuracy {result['accuracy']:.2f} | sensitivity {result['sensitivity']:.2f} | "
                           f"specificity {result['specificity']:.2f}\nprecision {result['precision']:.2f} | "
                           f"F1 {result['f1']:.2f}", fontsize=9)
    figure.suptitle("k-NN on the shared feature rows: confusion matrices (rows = true class, columns = predicted)",
                    fontsize=11)
    figure.tight_layout()
    path = config.SHARED_CONFUSION_MATRICES_FIGURE
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(figure)
    print(f"    saved {path.relative_to(config.PROJECT_ROOT)}")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="k-NN on the shared Phase 3 feature rows")
    parser.add_argument("--features", type=Path, default=config.SHARED_FEATURE_TABLE_CSV,
                        help="feature table CSV (default: results/tables/phase3_shared_features.csv)")
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    # Guard: no identity, split or label column may ever be a classifier input.
    assert not set(shared.FEATURES) & set(shared.ID_COLUMNS + shared.LABEL_COLUMNS + shared.EXTRA_COLUMNS)

    table = load_feature_table(arguments.features)
    combined = bool((table["member"] != shared.MEMBER).any())
    print(f"1) Feature table: {arguments.features.name}, {len(table)} rows; rows per member: "
          f"{table['member'].value_counts().to_dict()}")
    print(f"    mode: {'combined table (own_organ target added)' if combined else 'my rows only'}")

    targets = ["has_kidney", "has_tumor"] + (["own_organ"] if combined else [])
    print("\n2) k-NN per target (k by grouped 5-fold CV on training rows, F1, ties -> smaller k)")
    outcomes = {target: evaluate_target(table, target) for target in targets}
    if not combined:
        check_own_organ_equals_has_kidney(evaluate_target(table, "own_organ"), outcomes["has_kidney"])
        print("    check: own-organ mode on my rows only = has_kidney (same k, CV scores for every k, "
              "CV and test predictions)")

    results = pd.DataFrame([row for target in targets for row in outcomes[target]["results"]])[RESULT_COLUMNS]
    k_tables = pd.concat([outcomes[target]["k_table"] for target in targets], ignore_index=True)
    print(results.drop(columns="rows_used").round(3).to_string(index=False))

    print("\n3) Feature ranking on has_tumor (my real training rows, non-empty mask)")
    ranking, n_images = rank_features_on_tumour(table)
    print(f"    {n_images} images")
    print(ranking[["rank", "feature", "group", "cohens_d"]].head(10).round(3).to_string(index=False))

    print("\n4) Saving")
    for target in targets:
        path = config.SHARED_KNN_MODEL_FILES[target]
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(outcomes[target]["model"], path)
        print(f"    saved {path.relative_to(config.PROJECT_ROOT)}")
    save_table(results, config.SHARED_CLASSIFICATION_RESULTS_CSV)
    save_table(k_tables, config.SHARED_K_TUNING_CSV)
    save_table(ranking, config.SHARED_FEATURE_RANKING_CSV)
    figure_confusion_matrices(results, targets)


if __name__ == "__main__":
    main()
