"""
Phase 3 (shared format) - one feature row per image, in the shared 38-column layout.

Run from the project folder:  .venv/bin/python scripts/phase3_make_rows.py

For each of my 72 slices (48 train, 24 test):
    grey       = to_grey(raw values): the whole slice stretched to 0-255 between its own
                 0.5th and 99.5th percentiles (no HU window, no extra stretching inside the mask)
    mask       = my final predicted kidney mask (src.pipeline.segment_kidney, Canny), unchanged
    has_kidney = 1 if the ground-truth whole kidney (labels 1 + 2 + 3) has any pixel
    has_tumor  = 1 if the slice has any tumour pixel (label 2; a cyst alone does not count)
    row        = make_row(...) from src/shared_features.py; split from data/split.json,
                 image_id = the slice's file name without ".npz"
Then the all-zero rows (images without a kidney): 15 train + 5 test, each made by make_row
on an empty mask, with case = slice = -1 and both labels 0.

The ground truth fills only the two label columns; it is never used to make the mask.

Output:
    results/tables/phase3_shared_features.csv  (config.SHARED_FEATURE_TABLE_CSV), columns in
    shared_features.COLUMNS order, full precision (not rounded).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from src import data_loading, pipeline  # noqa: E402
from src import shared_features as shared  # noqa: E402

# Placeholder case and slice number for the all-zero rows: they are not real slices.
NO_SLICE = -1
# Input for the all-zero rows. Any size works: an empty mask gives 0 for every feature.
EMPTY_IMAGE = np.zeros((2, 2), np.uint8)
EMPTY_MASK = np.zeros((2, 2), bool)


def real_image_row(slice_data: dict, split: str) -> dict:
    """Make the shared feature row of one of my slices.

    Inputs:
        slice_data: one slice from data_loading.load_split (raw values, ground truth, labels).
        split: "train" or "test" (from data/split.json).
    Outputs:
        dict with the 38 shared columns (shared_features.COLUMNS).
    """
    raw_values = slice_data["hu"]                          # raw scanner values, float32; no HU window applied
    grey = shared.to_grey(raw_values)                      # whole slice -> 0-255, nothing else
    predicted_mask = pipeline.segment_kidney(raw_values)   # final Phase 2 mask (Canny), unchanged

    # Labels come from the ground truth (validation data), never from the prediction.
    has_kidney = int(slice_data["ground_truth"].any())                          # labels 1 + 2 + 3
    has_tumor = int((slice_data["label_map"] == config.TUMOUR_LABEL).any())     # label 2 only

    case_id, slice_index = slice_data["case_id"], slice_data["slice_index"]
    image_id = data_loading.slice_file_path(case_id, slice_index).stem         # e.g. case_00012_slice_014
    return shared.make_row(case_id, slice_index, grey, predicted_mask, has_kidney, has_tumor,
                           member=shared.MEMBER, organ=shared.ORGAN, split=split, image_id=image_id)


def all_zero_row(split: str, number: int) -> dict:
    """Make one all-zero row: an image without a kidney (every feature 0, both labels 0).

    Inputs:
        split: "train" or "test".
        number: 1, 2, ... - gives the image_id, e.g. no_kidney_train_01.
    Outputs:
        dict with the 38 shared columns.
    """
    return shared.make_row(NO_SLICE, NO_SLICE, EMPTY_IMAGE, EMPTY_MASK, has_kidney=0, has_tumor=0,
                           member=shared.MEMBER, organ=shared.ORGAN, split=split,
                           image_id=f"no_kidney_{split}_{number:02d}")


def build_table() -> pd.DataFrame:
    """All rows: the real training images, the real test images, then the all-zero rows.

    Outputs:
        DataFrame with exactly shared_features.COLUMNS, in that order.
    """
    rows = []
    for split in ("train", "test"):
        slices = data_loading.load_split(split)
        print(f"  {split}: {len(slices)} slices")
        for slice_data in slices:
            rows.append(real_image_row(slice_data, split))

    n_zero_rows = {"train": config.N_ALL_ZERO_ROWS_TRAIN, "test": config.N_ALL_ZERO_ROWS_TEST}
    for split, n_rows in n_zero_rows.items():
        rows += [all_zero_row(split, number) for number in range(1, n_rows + 1)]
        print(f"  {split}: {n_rows} all-zero rows")
    return pd.DataFrame(rows, columns=shared.COLUMNS)


def check_table(table: pd.DataFrame) -> None:
    """Stop with an error if the table breaks the shared format.

    Checks: the columns are exactly COLUMNS in order; no missing values; every image_id
    is unique; no two rows are identical; the all-zero rows really are all zero.

    Inputs:
        table: the DataFrame from build_table.
    Outputs:
        None (raises ValueError on the first problem).
    """
    if list(table.columns) != shared.COLUMNS:
        raise ValueError("columns differ from shared_features.COLUMNS")
    if table.isna().any().any():
        raise ValueError("the table has missing values")
    if not table["image_id"].is_unique:
        raise ValueError("image_id values repeat")
    if len(table.drop_duplicates()) != len(table):
        raise ValueError("some rows are exact duplicates")
    zero_rows = table[table["case"] == NO_SLICE]
    if (zero_rows[shared.FEATURES + shared.LABEL_COLUMNS] != 0).any().any():
        raise ValueError("an all-zero row has a non-zero value")


def main() -> None:
    print("Phase 3 - shared feature rows")
    table = build_table()
    check_table(table)

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.SHARED_FEATURE_TABLE_CSV, index=False)

    real = table[table["case"] != NO_SLICE]
    empty_masks = real[(real[shared.FEATURES] == 0).all(axis=1)]
    print(f"  {len(table)} rows x {len(table.columns)} columns -> "
          f"{config.SHARED_FEATURE_TABLE_CSV.relative_to(config.PROJECT_ROOT)}")
    print(f"  real images: {len(real)} (with tumour: {int(real['has_tumor'].sum())}); "
          f"empty predicted mask (all features 0): {list(empty_masks['image_id'])}")


if __name__ == "__main__":
    main()
