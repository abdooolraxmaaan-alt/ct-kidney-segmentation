"""
Phase 3 (shared format) - classifiers on the shared feature rows, following the example
notebook Credit_Risk_Multiclass_Classification_Level3.ipynb step by step.

Run from the project folder:
    .venv/bin/python scripts/phase3_train_classifier.py                   # my rows (default table)
    .venv/bin/python scripts/phase3_train_classifier.py --features PATH   # another table, e.g. a combined one

The notebook's steps and code are kept, in its order; each section below names the notebook
step it comes from. Kept unchanged: inspecting the data and the class distribution, the
data-quality check, the preprocessing (median imputer + StandardScaler, fitted on the training
rows only), the same 9 classifiers with the same settings and SEED = 73, the comparison table
and bar chart, the classification report, the confusion matrix, the Random Forest feature
importance and the sample-predictions table.

Changed from the notebook (each marked "CHANGED (n)" where it happens, with the reason):
    1. the table is read from results/tables/phase3_shared_features.csv, not uploaded
    2. X = only the 30 shared feature columns (shared_features.FEATURES), by name
    3. the duplicate check runs on whole rows including image_id
    4. train / test come from the split column, not a random train_test_split
    5. binary 0/1 targets: binary metrics (positive class = 1), plus specificity; a binary ROC
    6. 5-fold cross-validation on the training rows, grouped by patient, for all 9 classifiers
    7. no "best" model is picked by test score: k-NN is my classifier, fixed in advance, so the
       classification report, confusion matrix, ROC and saved models are k-NN's; the other 8
       classifiers appear in the comparison table only

Targets (each goes through the notebook's steps):
    has_kidney - my organ's label, the main target: all my rows (72 kidney slices and 20 slices
                 without a kidney)
    has_tumor  - my kidney rows only (has_kidney = 1): can kidney-mask features detect tumour?
    own_organ  - only when the table also holds other members' rows: trained on EVERY training
                 row, with the target built per row (has_kidney on kidney rows, has_tumor on
                 tumour rows), and tested on my test rows only. With only my rows in the table it
                 must equal has_kidney exactly; the script runs it as a check and stops if not.
Feature importance (notebook step 15): Random Forest importance on has_tumor, my kidney training
rows with a non-empty mask, with |Cohen's d| alongside for comparison.

Only training rows are used to fit anything; the test rows are scored once.

Outputs:
    results/tables/phase3_classifier_comparison.csv    all 9 classifiers, CV (training) and test
    results/tables/phase3_classification_results.csv   k-NN: CV and test, with ROC AUC on test
    results/tables/phase3_feature_ranking.csv          Random Forest importance + |Cohen's d|
    results/figures/phase3_classifier_comparison.png   notebook step 11 bar chart
    results/figures/phase3_confusion_matrices.png      notebook step 13, k-NN
    results/figures/phase3_roc_curves.png              notebook step 14 (binary), k-NN
    results/figures/phase3_class_distribution.png      notebook step 4
    results/figures/phase3_feature_importance.png      notebook step 15
    models/knn_has_kidney.joblib, models/knn_has_tumor.joblib (preprocessing + k-NN, fitted on
    the training rows) (+ models/knn_own_organ.joblib when the table holds other members' rows)
"""

import argparse
import random
import sys
import warnings
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")  # save figures to file (the notebook shows them with plt.show())
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, auc, classification_report, confusion_matrix,  # noqa: E402
                             f1_score, precision_score, recall_score, roc_curve)
from sklearn.model_selection import GroupKFold, cross_val_predict  # noqa: E402
from sklearn.naive_bayes import GaussianNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

import config  # noqa: E402
from src import phase3_classification as cls  # noqa: E402
from src import shared_features as shared  # noqa: E402

# ---- Notebook step 1: Import libraries (unchanged seed) ----
SEED = 73

# CHANGED (5): the targets are binary, 0 = no, 1 = yes (the notebook has Low / Medium / High).
CLASS_ORDER = [0, 1]
CLASS_NAMES = {"has_kidney": ["no kidney", "kidney"], "has_tumor": ["no tumour", "tumour"],
               "own_organ": ["no own organ", "own organ"]}
# CHANGED (7): my classifier is k-NN, fixed in advance (each member uses a different algorithm).
# It is never chosen by test score; the other 8 classifiers are for comparison only.
MY_CLASSIFIER = "K-Nearest Neighbours"
METRICS = ["Accuracy", "Precision", "Sensitivity", "Specificity", "F1"]
EVALUATIONS = ["cross-validation (training)", "test"]
N_SAMPLE_PREDICTIONS = 12        # notebook step 16 shows the first 12 test rows
N_TOP_IMPORTANCES = 15           # notebook step 15 plots the top 15 features
# The notebook's float32 conversion after preprocessing (step 8), as a pipeline step so the
# cross-validation folds and the saved models process the features exactly the same way.
TO_FLOAT32 = partial(np.asarray, dtype=np.float32)

# Case number of all-zero placeholder rows (shared convention: they are not real slices). My own
# table no longer has any (my no-kidney rows are real slices); a combined table may still hold
# other members' placeholder rows, so cv_groups keeps handling them.
ALL_ZERO_CASE = -1
# Which label column is a row's "own organ" label, by its organ column.
OWN_ORGAN_LABEL = {"kidney": "has_kidney", "tumor": "has_tumor"}
# Which rows each target uses (written into the results tables).
ROWS_USED = {"has_kidney": "my rows, kidney + no-kidney slices",
             "has_tumor": "my kidney rows only, has_kidney = 1",
             "own_organ": "trained on all members' rows; tested on my rows"}


# =============================================================================
# Notebook step 2: Upload and load the dataset
# =============================================================================
def load_feature_table(path: Path) -> pd.DataFrame:
    """Read a shared feature table and check it can be used.

    CHANGED (1): read from the project's results folder (or --features), not a Colab upload.

    Inputs:
        path: CSV with (at least) the shared columns (shared_features.COLUMNS).
    Outputs:
        The table as a DataFrame.
    """
    data = pd.read_csv(path)
    missing = [column for column in shared.COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"{path.name} lacks the shared columns {missing}")
    unknown_organs = set(data["organ"]) - set(OWN_ORGAN_LABEL)
    if unknown_organs:
        raise ValueError(f"unknown organ values {unknown_organs}; expected {list(OWN_ORGAN_LABEL)}")
    if not (data["member"] == shared.MEMBER).any():
        raise ValueError(f"no rows with member = {shared.MEMBER}")
    print("Dataset shape:", data.shape)
    print(data.head().to_string())
    return data


# =============================================================================
# Notebook step 3: Inspect columns and data types (unchanged)
# =============================================================================
def inspect_columns(data: pd.DataFrame) -> None:
    """Data types, non-missing counts and descriptive statistics of every column."""
    data.info()
    print("\nColumn names:", data.columns.tolist())
    print(data.describe(include="all").T.to_string())


# =============================================================================
# Notebook step 5: Check data quality
# =============================================================================
def check_data_quality(data: pd.DataFrame) -> pd.DataFrame:
    """Missing values per column, then duplicate rows removed.

    CHANGED (3): duplicates are checked on WHOLE rows, including image_id. Different images can
    have identical features and labels (every slice whose mask came out empty has all 30
    features 0, and other members' all-zero placeholder rows are identical); they are separate
    images and must not be merged.
    """
    print(data.isnull().sum().to_frame("Missing values").to_string())
    print("Duplicate rows:", data.duplicated().sum())
    data = data.drop_duplicates().reset_index(drop=True)
    print("Shape after duplicate removal:", data.shape)
    return data


# =============================================================================
# Which rows and labels a target uses (my targets; not in the notebook)
# =============================================================================
def own_organ_labels(data: pd.DataFrame) -> pd.Series:
    """One label per row: has_kidney on kidney rows, has_tumor on tumour rows."""
    labels = pd.Series(0, index=data.index)
    for organ, label_column in OWN_ORGAN_LABEL.items():
        rows = data["organ"] == organ
        labels[rows] = data.loc[rows, label_column]
    return labels


def rows_for_target(data: pd.DataFrame, target: str) -> pd.DataFrame:
    """The rows a target uses, with its 0/1 answers in a column named after the target.

    Inputs:
        data: the feature table.
        target: "has_kidney", "has_tumor" or "own_organ".
    Outputs:
        The rows used (training and test), in table order.
    """
    mine = data["member"] == shared.MEMBER
    if target == "has_kidney":
        return data[mine].copy()
    if target == "has_tumor":
        return data[mine & (data["has_kidney"] == 1)].copy()   # tumour is only asked of kidney slices
    if target == "own_organ":
        used = data[(data["split"] == "train") | mine].copy()   # every training row; my test rows only
        used["own_organ"] = own_organ_labels(used)
        return used
    raise ValueError(f"unknown target {target}")


def cv_groups(target_data: pd.DataFrame) -> np.ndarray:
    """Cross-validation group of every row: the patient for a real image (kidney or no-kidney
    slice), the row itself for an all-zero placeholder row (other members' tables only), so
    grouped folds can place each placeholder anywhere.

    Grouping by patient keeps every slice of one patient in the same fold, so a patient is
    never in both the part a fold trains on and the part it is scored on.
    """
    patient = "case_" + target_data["case"].astype(str)
    own_row = "all_zero_row_" + target_data.index.astype(str)
    return np.where(target_data["case"] == ALL_ZERO_CASE, own_row, patient)


# =============================================================================
# Notebook step 8: Preprocess numerical and categorical features (unchanged)
# =============================================================================
def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    """The notebook's preprocessor: numbers median-imputed and standardised; categories imputed
    and one-hot encoded. All 30 shared features are numbers, so the categorical part gets no
    columns and is skipped. Fitted later, on training rows only."""
    try:
        onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        onehot = OneHotEncoder(handle_unknown="ignore", sparse=False)

    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                             ("scaler", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                 ("onehot", onehot)])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, numeric_features),
        ("cat", categorical_pipe, categorical_features)
    ])
    return preprocessor


# =============================================================================
# Notebook step 9: Define classical classifiers (unchanged)
# =============================================================================
def define_classifiers() -> dict:
    """The notebook's 9 classifiers with its settings (fresh, unfitted copies)."""
    models = {
        "Dummy baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=2500, random_state=SEED),
        "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=7),
        "Support Vector Machine": SVC(kernel="rbf", probability=True, decision_function_shape="ovr", random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=SEED, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=250, random_state=SEED, class_weight="balanced"),
        "Extra Trees": ExtraTreesClassifier(n_estimators=250, random_state=SEED, class_weight="balanced"),
        "Gaussian Naive Bayes": GaussianNB(),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=SEED)
    }
    return models


def notebook_pipeline(model, numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    """The notebook's preprocessing (step 8) + float32 conversion + an unfitted copy of a classifier,
    as one pipeline: fitted as a whole, so each CV fold fits its own preprocessor on its own
    training part, and the saved model takes the 30 feature columns by name."""
    return Pipeline([("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                     ("float32", FunctionTransformer(TO_FLOAT32)),
                     ("model", clone(model))])


def binary_metrics(y_true, pred) -> dict:
    """CHANGED (5): binary metrics with positive class 1 (the notebook averages over 3 classes),
    plus specificity = TN / (TN + FP), which classification needs alongside sensitivity."""
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=CLASS_ORDER).ravel()
    return {"Accuracy": accuracy_score(y_true, pred),
            "Precision": precision_score(y_true, pred, pos_label=1, zero_division=0),
            "Sensitivity": recall_score(y_true, pred, pos_label=1, zero_division=0),
            "Specificity": tn / (tn + fp) if tn + fp > 0 else 0.0,
            "F1": f1_score(y_true, pred, pos_label=1, zero_division=0),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


# =============================================================================
# One target through the notebook's steps 4, 6-14 and 16
# =============================================================================
def run_target(data: pd.DataFrame, target: str) -> dict:
    """Run one target through the notebook: class distribution, features/target, split,
    preprocessing, the 9 classifiers (CV + test), comparison, and k-NN's report, confusion
    matrix, ROC and sample predictions.

    Inputs:
        data: the whole feature table (after the data-quality step).
        target: "has_kidney", "has_tumor" or "own_organ".
    Outputs:
        dict with the comparison table, k-NN's predictions and probabilities, the confusion
        matrices, the ROC curve, the fitted k-NN model and the class counts.
    """
    print(f"\n{'=' * 100}\nTARGET: {target} ({ROWS_USED[target]})\n{'=' * 100}")
    target_data = rows_for_target(data, target)

    # ---- Notebook step 4: Identify the target and class distribution (unchanged) ----
    TARGET = target
    print(target_data[TARGET].value_counts().reindex(CLASS_ORDER))
    print("\nClass proportions:")
    print(target_data[TARGET].value_counts(normalize=True).reindex(CLASS_ORDER).round(3))

    # ---- Notebook step 6: Separate features and target ----
    # CHANGED (2): X = only the 30 shared feature columns, by name. The notebook's
    # data.drop(columns=[TARGET]) would also feed in member, organ, case, slice, split,
    # image_id and the other label column.
    X = target_data[shared.FEATURES]
    y = target_data[TARGET].astype(int)          # CHANGED (5): 0/1 integers (the notebook: strings)
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    print("Input feature count:", X.shape[1])
    print("Numerical:", numeric_features)
    print("Categorical:", categorical_features)
    print("Classes:", sorted(y.unique()))

    # ---- Notebook step 7: Split training and testing data ----
    # CHANGED (4): training and test rows come from the split column (whole patients: 8 for
    # training, 4 for testing), not train_test_split. A random split would put slices of the
    # same patient in both sets, and the test score would be too optimistic.
    is_train = (target_data["split"] == "train").to_numpy()
    X_train, X_test, y_train, y_test = X[is_train], X[~is_train], y[is_train], y[~is_train]
    print("Training records:", len(X_train), "| Test records:", len(X_test))
    print("\nTraining proportions:")
    print(y_train.value_counts(normalize=True).reindex(CLASS_ORDER).round(3))
    print("\nTesting proportions:")
    print(y_test.value_counts(normalize=True).reindex(CLASS_ORDER).round(3))

    # ---- Notebook step 8: Preprocess (unchanged): fitted on the training rows only ----
    preprocessor = build_preprocessor(numeric_features, categorical_features)
    X_train_processed = np.asarray(preprocessor.fit_transform(X_train), dtype=np.float32)
    X_test_processed = np.asarray(preprocessor.transform(X_test), dtype=np.float32)
    print("Processed train shape:", X_train_processed.shape)
    print("Processed test shape:", X_test_processed.shape)
    print("Features after encoding:", X_train_processed.shape[1])
    print(pd.DataFrame(X_train_processed[:5]).round(3).to_string())

    # ---- Notebook step 9: Define classical classifiers (unchanged) ----
    models = define_classifiers()
    print("Models:", list(models.keys()))

    # ---- Added - CHANGED (6): 5-fold cross-validation on the training rows, grouped by patient ----
    # Each training row is predicted once, by a model fitted (preprocessing included) on the
    # other folds, which never saw its patient (its kidney and no-kidney slices stay together).
    groups = cv_groups(target_data[is_train])
    cv_predictions, cv_results = {}, []
    for name, model in models.items():
        pipeline = notebook_pipeline(model, numeric_features, categorical_features)
        cv_predictions[name] = cross_val_predict(pipeline, X_train, y_train, groups=groups,
                                                 cv=GroupKFold(n_splits=config.CV_FOLDS))
        cv_results.append({"Model": name, **binary_metrics(y_train, cv_predictions[name])})

    # ---- Notebook step 10: Train all classifiers (metrics CHANGED (5)) ----
    trained_models, predictions, probabilities, results = {}, {}, {}, []
    for name, model in models.items():
        print("Training:", name)
        model.fit(X_train_processed, y_train)
        pred = model.predict(X_test_processed)
        raw_prob = model.predict_proba(X_test_processed)
        model_classes = list(model.classes_)
        aligned_prob = np.zeros((len(X_test_processed), len(CLASS_ORDER)))
        for j, class_label in enumerate(CLASS_ORDER):
            if class_label in model_classes:
                aligned_prob[:, j] = raw_prob[:, model_classes.index(class_label)]

        trained_models[name] = model
        predictions[name] = pred
        probabilities[name] = aligned_prob
        results.append({"Model": name, **binary_metrics(y_test, pred)})
    print("Training completed.")

    # ---- Notebook step 11: Compare classifier performance ----
    # Sorted by the TRAINING cross-validation F1 (the notebook sorts by its test score);
    # CHANGED (7): nothing is ranked or chosen on the test rows.
    cv_df = pd.DataFrame(cv_results).assign(Evaluation=EVALUATIONS[0])
    test_df = pd.DataFrame(results).assign(Evaluation=EVALUATIONS[1])
    model_order = cv_df.sort_values("F1", ascending=False, kind="stable")["Model"].tolist()
    results_df = pd.concat([cv_df, test_df], ignore_index=True)
    results_df["Model"] = pd.Categorical(results_df["Model"], categories=model_order, ordered=True)
    results_df = results_df.sort_values(["Evaluation", "Model"]).reset_index(drop=True)
    results_df.insert(0, "Target", target)
    results_df = results_df[["Target", "Evaluation", "Model", *METRICS, "TN", "FP", "FN", "TP"]]
    print(results_df.drop(columns="Target").round(4).to_string(index=False))

    # ---- Notebook step 12: Detailed classification report - CHANGED (7): for k-NN, not the "best" ----
    knn_pred = predictions[MY_CLASSIFIER]
    print("My classifier (fixed in advance):", MY_CLASSIFIER)
    print(classification_report(y_test, knn_pred, labels=CLASS_ORDER,
                                target_names=CLASS_NAMES[target], zero_division=0))

    # ---- Notebook step 13: Confusion matrix (k-NN; test, plus CV from CHANGED (6)) ----
    cm_test = confusion_matrix(y_test, knn_pred, labels=CLASS_ORDER)
    cm_cv = confusion_matrix(y_train, cv_predictions[MY_CLASSIFIER], labels=CLASS_ORDER)

    # ---- Notebook step 14: ROC - CHANGED (5): one binary ROC curve (the notebook's one-vs-rest
    # multiclass version does not apply to 0/1 targets) ----
    knn_prob = probabilities[MY_CLASSIFIER]
    fpr, tpr, _ = roc_curve(y_test, knn_prob[:, 1])
    roc_auc = auc(fpr, tpr)
    print("ROC-AUC (test, k-NN):", round(roc_auc, 4))

    # ---- Notebook step 16: Inspect individual predictions (k-NN, unchanged otherwise) ----
    sample_prob = probabilities[MY_CLASSIFIER][:N_SAMPLE_PREDICTIONS]
    sample_pred = predictions[MY_CLASSIFIER][:N_SAMPLE_PREDICTIONS]
    sample_table = pd.DataFrame({
        "Actual category": y_test.iloc[:N_SAMPLE_PREDICTIONS].to_numpy(),
        "Predicted category": sample_pred,
        "P(0)": sample_prob[:, 0].round(3),
        "P(1)": sample_prob[:, 1].round(3)
    })
    print(sample_table.to_string(index=False))

    # The saved model: preprocessing + k-NN as one pipeline, fitted on the same training rows.
    # It must give exactly the predictions reported above.
    knn_model = notebook_pipeline(models[MY_CLASSIFIER], numeric_features, categorical_features).fit(X_train, y_train)
    if not (np.array_equal(knn_model.predict(X_test), knn_pred)
            and np.allclose(knn_model.predict_proba(X_test), knn_prob)):
        raise RuntimeError(f"{target}: the saved k-NN pipeline does not reproduce the reported predictions")

    return {"comparison": results_df, "target_column": target_data[[TARGET]].astype(int),
            "cv_pred": cv_predictions[MY_CLASSIFIER], "test_pred": knn_pred, "test_prob": knn_prob,
            "cm_cv": cm_cv, "cm_test": cm_test, "fpr": fpr, "tpr": tpr, "roc_auc": roc_auc,
            "knn_model": knn_model, "n_train": len(y_train), "n_test": len(y_test),
            "n_positive": {EVALUATIONS[0]: int(y_train.sum()), EVALUATIONS[1]: int(y_test.sum())}}


def check_own_organ_equals_has_kidney(own_organ: dict, has_kidney: dict) -> None:
    """With only my rows in the table, the own-organ mode must reproduce has_kidney exactly:
    the same comparison table (all 9 classifiers, CV and test) and the same k-NN predictions."""
    same = (own_organ["comparison"].drop(columns="Target").equals(has_kidney["comparison"].drop(columns="Target"))
            and np.array_equal(own_organ["cv_pred"], has_kidney["cv_pred"])
            and np.array_equal(own_organ["test_pred"], has_kidney["test_pred"])
            and np.array_equal(own_organ["test_prob"], has_kidney["test_prob"]))
    if not same:
        raise RuntimeError("own-organ mode on my rows only does not reproduce has_kidney")


def knn_results_table(outcomes: dict) -> pd.DataFrame:
    """k-NN's CV (training) and test scores per target, with ROC AUC on the test rows."""
    rows = []
    for target, outcome in outcomes.items():
        knn_rows = outcome["comparison"][outcome["comparison"]["Model"] == MY_CLASSIFIER]
        for _, row in knn_rows.iterrows():
            evaluation = row["Evaluation"]
            rows.append({"target": target, "evaluation": evaluation, "rows_used": ROWS_USED[target],
                         "n_neighbors": define_classifiers()[MY_CLASSIFIER].n_neighbors,
                         "n_rows": outcome["n_train"] if evaluation == EVALUATIONS[0] else outcome["n_test"],
                         "n_positive": outcome["n_positive"][evaluation],
                         "true_negatives": row["TN"], "false_positives": row["FP"],
                         "false_negatives": row["FN"], "true_positives": row["TP"],
                         "accuracy": row["Accuracy"], "sensitivity": row["Sensitivity"],
                         "specificity": row["Specificity"], "precision": row["Precision"], "f1": row["F1"],
                         "roc_auc": outcome["roc_auc"] if evaluation == EVALUATIONS[1] else np.nan})
    return pd.DataFrame(rows)


# =============================================================================
# Notebook step 15: Random Forest feature importance (+ |Cohen's d| alongside)
# =============================================================================
def feature_group(feature: str) -> str:
    """Which family a shared feature belongs to."""
    if feature in shared.SHAPE_COLUMNS:
        return "shape"
    if feature in shared.GLCM_COLUMNS:
        return "GLCM texture"
    return "grey-level statistics"


def rank_features_on_tumour(data: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Rank the 30 features by the notebook's Random Forest importance on has_tumor.

    Rows: my kidney training rows (has_kidney = 1) with a non-empty mask (an empty mask's
    features are placeholders, 0, not measurements). Same preprocessing and Random Forest settings as the
    notebook, fitted on these rows. |Cohen's d| (one feature at a time) is added for comparison.

    Outputs:
        (ranking table sorted by Random Forest importance, number of images used)
    """
    rows = data[(data["member"] == shared.MEMBER) & (data["has_kidney"] == 1) & (data["split"] == "train")]
    rows = rows[~(rows[shared.FEATURES] == 0).all(axis=1)]
    X, y = rows[shared.FEATURES], rows["has_tumor"].astype(int)
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    preprocessor = build_preprocessor(numeric_features, categorical_features)
    X_processed = np.asarray(preprocessor.fit_transform(X), dtype=np.float32)
    rf = define_classifiers()["Random Forest"].fit(X_processed, y)

    feature_names = preprocessor.get_feature_names_out()
    importance_df = pd.DataFrame({
        "Feature": [name.removeprefix("num__") for name in feature_names],   # "num__area" -> "area"
        "Importance": rf.feature_importances_
    }).sort_values("Importance", ascending=False).reset_index(drop=True)

    tumour, no_tumour = rows[rows["has_tumor"] == 1], rows[rows["has_tumor"] == 0]
    importance_df["group"] = [feature_group(f) for f in importance_df["Feature"]]
    importance_df["cohens_d"] = [cls.cohens_d(tumour[f], no_tumour[f]) for f in importance_df["Feature"]]
    importance_df["abs_cohens_d"] = importance_df["cohens_d"].abs()
    importance_df["rank_by_abs_cohens_d"] = importance_df["abs_cohens_d"].rank(ascending=False, method="min").astype(int)
    importance_df["mean_tumour"] = [tumour[f].mean() for f in importance_df["Feature"]]
    importance_df["mean_no_tumour"] = [no_tumour[f].mean() for f in importance_df["Feature"]]
    importance_df.insert(0, "rank", np.arange(1, len(importance_df) + 1))
    ranking = importance_df.rename(columns={"Feature": "feature", "Importance": "rf_importance"})
    return ranking, len(rows)


# =============================================================================
# Figures (the notebook's charts, saved instead of shown)
# =============================================================================
def save_figure(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(figure)
    print(f"    saved {path.relative_to(config.PROJECT_ROOT)}")


def figure_class_distribution(outcomes: dict) -> None:
    """Notebook step 4: number of rows per class, one panel per target."""
    figure, axes = plt.subplots(1, len(outcomes), figsize=(7 * len(outcomes), 4), squeeze=False)
    for axis, (target, outcome) in zip(axes[0], outcomes.items()):
        sns.countplot(data=outcome["target_column"], x=target, order=CLASS_ORDER, ax=axis)
        axis.set_title(f"{target} class distribution ({ROWS_USED[target]})")
        axis.set_xlabel(f"{target} (0 = {CLASS_NAMES[target][0]}, 1 = {CLASS_NAMES[target][1]})")
        axis.set_ylabel("Number of images")
    figure.tight_layout()
    save_figure(figure, config.SHARED_CLASS_DISTRIBUTION_FIGURE)


def figure_classifier_comparison(comparison: pd.DataFrame, targets: list[str]) -> None:
    """Notebook step 11 bar chart: every classifier's scores, per target, CV (training) and test."""
    figure, axes = plt.subplots(len(targets), 2, figsize=(22, 6.5 * len(targets)), squeeze=False)
    for row_number, target in enumerate(targets):
        for column, evaluation in enumerate(EVALUATIONS):
            results_df = comparison[(comparison["Target"] == target) & (comparison["Evaluation"] == evaluation)]
            plot_data = results_df.melt(id_vars="Model", value_vars=METRICS, var_name="Metric", value_name="Score")
            axis = axes[row_number, column]
            sns.barplot(data=plot_data, x="Model", y="Score", hue="Metric", ax=axis)
            sns.move_legend(axis, "upper left", bbox_to_anchor=(1.0, 1.0))   # outside, so no bar is hidden
            axis.tick_params(axis="x", rotation=40)
            for label in axis.get_xticklabels():
                label.set_horizontalalignment("right")
            axis.set_ylim(0, 1.05)
            axis.set_xlabel("")
            axis.set_title(f"{target} - {evaluation} (my classifier: k-NN; sorted by CV F1)")
    figure.suptitle("Classifier performance comparison (binary metrics, positive class = 1)")
    figure.tight_layout()
    save_figure(figure, config.SHARED_CLASSIFIER_COMPARISON_FIGURE)


def figure_confusion_matrices(outcomes: dict, knn_results: pd.DataFrame) -> None:
    """Notebook step 13 for k-NN: rows = target, columns = CV (training) and test."""
    figure, axes = plt.subplots(len(outcomes), 2, figsize=(12, 5.4 * len(outcomes)), squeeze=False)
    for row_number, (target, outcome) in enumerate(outcomes.items()):
        for column, (evaluation, cm) in enumerate(zip(EVALUATIONS, [outcome["cm_cv"], outcome["cm_test"]])):
            scores = knn_results[(knn_results["target"] == target) & (knn_results["evaluation"] == evaluation)].iloc[0]
            axis = axes[row_number, column]
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axis,
                        xticklabels=CLASS_NAMES[target], yticklabels=CLASS_NAMES[target])
            axis.set_title(f"Confusion matrix: k-NN (k = 7), {target} - {evaluation}\n"
                           f"accuracy {scores['accuracy']:.2f} | sensitivity {scores['sensitivity']:.2f} | "
                           f"specificity {scores['specificity']:.2f} | precision {scores['precision']:.2f} | "
                           f"F1 {scores['f1']:.2f}", fontsize=9)
            axis.set_xlabel("Predicted class")
            axis.set_ylabel("Actual class")
    figure.tight_layout()
    save_figure(figure, config.SHARED_CONFUSION_MATRICES_FIGURE)


def figure_roc_curves(outcomes: dict) -> None:
    """Notebook step 14, binary: k-NN's ROC curve on the test rows, one panel per target."""
    figure, axes = plt.subplots(1, len(outcomes), figsize=(7 * len(outcomes), 6.5), squeeze=False)
    for axis, (target, outcome) in zip(axes[0], outcomes.items()):
        axis.plot(outcome["fpr"], outcome["tpr"], label=f"k-NN (AUC = {outcome['roc_auc']:.3f})")
        axis.plot([0, 1], [0, 1], "k--", label="Random classifier")
        axis.set_xlabel("False Positive Rate")
        axis.set_ylabel("True Positive Rate")
        axis.set_title(f"ROC: k-NN, {target} (test rows)")
        axis.legend()
        axis.grid(alpha=0.25)
    figure.tight_layout()
    save_figure(figure, config.SHARED_ROC_FIGURE)


def figure_feature_importance(ranking: pd.DataFrame, n_images: int) -> None:
    """Notebook step 15 chart: the top 15 Random Forest importances (has_tumor)."""
    figure = plt.figure(figsize=(9, 6))
    sns.barplot(data=ranking.head(N_TOP_IMPORTANCES), x="rf_importance", y="feature")
    plt.title(f"Top {N_TOP_IMPORTANCES} Random Forest feature importances - has_tumor "
              f"({n_images} training images)")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    save_figure(figure, config.SHARED_FEATURE_IMPORTANCE_FIGURE)


def save_table(table: pd.DataFrame, path: Path) -> None:
    """Notebook step 17 (export): write a CSV with numbers rounded for readability."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(path, index=False)
    print(f"    saved {path.relative_to(config.PROJECT_ROOT)}")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classifiers on the shared Phase 3 feature rows")
    parser.add_argument("--features", type=Path, default=config.SHARED_FEATURE_TABLE_CSV,
                        help="feature table CSV (default: results/tables/phase3_shared_features.csv)")
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    # Guard: no identity, split or label column may ever be a classifier input.
    assert not set(shared.FEATURES) & set(shared.ID_COLUMNS + shared.LABEL_COLUMNS + shared.EXTRA_COLUMNS)

    # ---- Notebook step 1: seeds (unchanged) ----
    random.seed(SEED)
    np.random.seed(SEED)
    # The notebook's SVC(probability=True) is deprecated from scikit-learn 1.9 (removal planned for
    # 1.11). It is kept unchanged - the pinned 1.9.1 supports it - so only this warning is silenced.
    warnings.filterwarnings("ignore", message="The `probability` parameter was deprecated", category=FutureWarning)
    print("NumPy:", np.__version__, "| Pandas:", pd.__version__)

    # ---- Notebook steps 2, 3 and 5: load, inspect, check data quality (whole table) ----
    data = load_feature_table(arguments.features)
    inspect_columns(data)
    data = check_data_quality(data)
    combined = bool((data["member"] != shared.MEMBER).any())
    print(f"\nRows per member: {data['member'].value_counts().to_dict()} -> "
          f"{'combined table (own_organ target added)' if combined else 'my rows only'}")

    # ---- Each target through notebook steps 4, 6-14 and 16 ----
    targets = ["has_kidney", "has_tumor"] + (["own_organ"] if combined else [])
    outcomes = {target: run_target(data, target) for target in targets}
    if not combined:
        check_own_organ_equals_has_kidney(run_target(data, "own_organ"), outcomes["has_kidney"])
        print("\nCHECK: own-organ mode on my rows only = has_kidney (same comparison table for all 9 "
              "classifiers, same k-NN CV and test predictions and probabilities)")

    # ---- Notebook step 15: Random Forest feature importance (has_tumor) + |Cohen's d| ----
    ranking, n_images = rank_features_on_tumour(data)
    print(f"\nFeature ranking on has_tumor ({n_images} training images):")
    print(ranking[["rank", "feature", "group", "rf_importance", "cohens_d", "rank_by_abs_cohens_d"]]
          .round(3).to_string(index=False))

    # ---- Notebook step 17: Export the model comparison (+ my other outputs) ----
    print("\nSaving")
    comparison = pd.concat([outcomes[target]["comparison"] for target in targets], ignore_index=True)
    knn_results = knn_results_table(outcomes)
    save_table(comparison, config.SHARED_CLASSIFIER_COMPARISON_CSV)
    save_table(knn_results, config.SHARED_CLASSIFICATION_RESULTS_CSV)
    save_table(ranking, config.SHARED_FEATURE_RANKING_CSV)
    for target in targets:
        path = config.SHARED_KNN_MODEL_FILES[target]
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(outcomes[target]["knn_model"], path)
        print(f"    saved {path.relative_to(config.PROJECT_ROOT)}")
    figure_class_distribution(outcomes)
    figure_classifier_comparison(comparison, targets)
    figure_confusion_matrices(outcomes, knn_results)
    figure_roc_curves(outcomes)
    figure_feature_importance(ranking, n_images)


if __name__ == "__main__":
    main()
