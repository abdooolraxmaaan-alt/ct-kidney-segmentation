"""
Phase 3 (shared format) - one feature row per image, in the shared 38-column layout.

Run from the project folder:  .venv/bin/python scripts/phase3_make_rows.py

For each of my 92 images - the 72 kidney slices (48 train, 24 test) and the 20 slices
without a kidney (15 train, 5 test; data/no_kidney_slices/, made by step 1 from the same
patients, 20 mm or 40 mm above or below the kidneys):
    grey       = to_grey(raw values): the whole slice stretched to 0-255 between its own
                 0.5th and 99.5th percentiles (no HU window, no extra stretching inside the mask)
    mask       = my final predicted kidney mask (src.pipeline.segment_kidney, Canny), unchanged.
                 On a no-kidney slice this is whatever the pipeline finds there: empty (all
                 features 0) or a region it wrongly took for a kidney
    grey and mask are then mirrored left-right into the shared orientation (below)
    has_kidney = 1 if the ground-truth whole kidney (labels 1 + 2 + 3) has any pixel
    has_tumor  = 1 if the slice has any tumour or cyst pixel (label >= 2, the shared rule)
    slice      = the shared slice number z = (slices in the volume - 1) - my slice index
    image_id   = the shared name case_XXXXX_zNNN; my own file name is kept only in the
                 file-name -> image_id mapping built here (not as a column)
    row        = make_row(...) from src/shared_features.py; split from data/split.json
Every row is a real image, measured the same way, so has_kidney = 0 rows are no longer
placeholders: the classifier has to tell a kidney mask from what the pipeline finds on a slice
with no kidney. (Until 17 Dec 2026 the "no" rows were 20 all-zero filler rows, case = slice = -1.)

Shared orientation. The shared feature table loads each volume with nibabel's
as_closest_canonical (RAS), then transpose(1, 0, 2) and flip(axis=0). That gives the same
front-at-the-top view as mine, but mirrored left-right (patient's right on the image's RIGHT),
and numbers the slices from the other end (bottom of the body first). Mirroring the grey image
and the mask just before make_row makes every column mean the same thing as in the other rows;
without it the GLCM 45 and 135 degree columns would be swapped. Phases 1-2 still run in my
orientation, so the masks themselves are unchanged. The conversion is
src/phase3_classification.shared_grey_and_mask, which the pipeline's Phase 3 uses too.

The ground truth fills only the two label columns; it is never used to make the mask.

Needs data/ (slices, no_kidney_slices, split.json, and the raw segmentation files, whose
headers give the number of slices per volume).

Output:
    results/tables/phase3_shared_features.csv  (config.SHARED_FEATURE_TABLE_CSV), columns in
    shared_features.COLUMNS order, full precision (not rounded).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import nibabel as nib  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from src import data_loading, pipeline  # noqa: E402
from src import phase3_classification as phase3  # noqa: E402
from src import shared_features as shared  # noqa: E402

# Shared image name, e.g. case_00012_z074 (z = the shared slice number).
SHARED_IMAGE_ID = "case_{case:05d}_z{z:03d}"


# =============================================================================
# Converting my slices to the shared conventions
# =============================================================================
def number_of_slices_in_volume(case_id: int) -> int:
    """Number of axial slices in one patient's volume, read from the file header only.

    Inputs:
        case_id: KiTS23 case number.
    Outputs:
        Number of axial slices (the length of the head-to-feet axis).
    """
    volume = nib.load(data_loading.case_folder(case_id) / "segmentation.nii.gz")  # header only; voxels not read
    axis_codes = nib.aff2axcodes(volume.affine)                                  # ('I', 'P', 'L') for KiTS23
    head_to_feet_axis = next(axis for axis, code in enumerate(axis_codes) if code in ("I", "S"))
    return int(volume.shape[head_to_feet_axis])


def shared_slice_number(my_slice_index: int, n_slices: int) -> int:
    """The shared slice number z of one of my slices: z = (n_slices - 1) - my index.

    My slices are numbered from the top of the body (0 = head end); the shared ones from
    the bottom (0 = feet end), so the numbering is reversed.

    Inputs:
        my_slice_index: slice number in my files (e.g. 14 in case_00012_slice_014.npz).
        n_slices: number of slices in that patient's volume.
    Outputs:
        The shared slice number z.
    """
    return n_slices - 1 - my_slice_index


# =============================================================================
# Rows
# =============================================================================
def real_image_row(slice_data: dict, split: str, n_slices: int) -> dict:
    """Make the shared feature row of one of my slices (a kidney slice or a no-kidney slice).

    Inputs:
        slice_data: one slice from data_loading.load_split (raw values, ground truth, labels).
        split: "train" or "test" (from data/split.json).
        n_slices: number of slices in this patient's volume (for the shared slice number).
    Outputs:
        dict with the 38 shared columns (shared_features.COLUMNS).
    """
    raw_values = slice_data["hu"]                          # raw scanner values, float32; no HU window applied
    predicted_mask = pipeline.segment_kidney(raw_values)   # final Phase 2 mask (Canny), unchanged

    # The whole slice stretched to 0-255 (to_grey) and the mask, both mirrored into the shared
    # orientation - only now, after segmentation, so Phases 1-2 are untouched. The pipeline's
    # Phase 3 uses the same function, so its features are measured exactly like these rows.
    shared_grey, shared_mask = phase3.shared_grey_and_mask(raw_values, predicted_mask)

    # Labels come from the ground truth (validation data), never from the prediction.
    # "Any pixel" does not depend on orientation, so the ground truth is not mirrored.
    has_kidney = int(slice_data["ground_truth"].any())                           # labels 1 + 2 + 3
    has_tumor = int((slice_data["label_map"] >= config.TUMOUR_LABEL).any())      # 2 tumour or 3 cyst

    case_id = slice_data["case_id"]
    z = shared_slice_number(slice_data["slice_index"], n_slices)
    return shared.make_row(case_id, z, shared_grey, shared_mask, has_kidney, has_tumor,
                           member=shared.MEMBER, organ=shared.ORGAN, split=split,
                           image_id=SHARED_IMAGE_ID.format(case=case_id, z=z))


def build_table() -> tuple[pd.DataFrame, dict]:
    """All rows: per split, the kidney slices then the no-kidney slices (training, then test).

    Outputs:
        table: DataFrame with exactly shared_features.COLUMNS, in that order.
        my_file_to_image_id: {my file name: shared image_id}, e.g.
            {"case_00012_slice_014.npz": "case_00012_z074", ...} - links each row back to my slice.
    """
    rows, my_file_to_image_id = [], {}
    for split in ("train", "test"):
        kidney_slices = data_loading.load_split(split)
        no_kidney_slices = data_loading.load_no_kidney_split(split)
        slices = kidney_slices + no_kidney_slices
        n_slices = {case_id: number_of_slices_in_volume(case_id) for case_id in {s["case_id"] for s in slices}}
        print(f"  {split}: {len(kidney_slices)} kidney slices + {len(no_kidney_slices)} no-kidney slices")
        for slice_data in slices:
            row = real_image_row(slice_data, split, n_slices[slice_data["case_id"]])
            rows.append(row)
            my_file = data_loading.slice_file_path(slice_data["case_id"], slice_data["slice_index"]).name
            my_file_to_image_id[my_file] = row["image_id"]
    return pd.DataFrame(rows, columns=shared.COLUMNS), my_file_to_image_id


def check_table(table: pd.DataFrame) -> None:
    """Stop with an error if the table breaks the shared format.

    Checks: the columns are exactly COLUMNS in order; no missing values; every image_id
    is unique; no two rows are identical; every row is a real slice (no placeholder
    case -1); the no-kidney rows have both labels 0 and match config's counts per split.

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
    if (table["case"] < 0).any() or (table["slice"] < 0).any():
        raise ValueError("a row has no real case or slice number")
    no_kidney = table[table["has_kidney"] == 0]
    if (no_kidney["has_tumor"] != 0).any():
        raise ValueError("a no-kidney row has has_tumor = 1")
    expected = {"train": config.N_NO_KIDNEY_SLICES_TRAIN, "test": config.N_NO_KIDNEY_SLICES_TEST}
    found = no_kidney["split"].value_counts().to_dict()
    if any(found.get(split, 0) != n for split, n in expected.items()):
        raise ValueError(f"no-kidney rows per split {found}, expected {expected}")


def main() -> None:
    print("Phase 3 - shared feature rows")
    table, my_file_to_image_id = build_table()
    check_table(table)

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.SHARED_FEATURE_TABLE_CSV, index=False)

    kidney = table[table["has_kidney"] == 1]
    no_kidney = table[table["has_kidney"] == 0]
    empty_mask = (table[shared.FEATURES] == 0).all(axis=1)
    print(f"  {len(table)} rows x {len(table.columns)} columns -> "
          f"{config.SHARED_FEATURE_TABLE_CSV.relative_to(config.PROJECT_ROOT)}")
    print(f"  kidney images: {len(kidney)} (with tumour or cyst: {int(kidney['has_tumor'].sum())}); "
          f"empty predicted mask (all features 0): {list(table.loc[empty_mask & (table['has_kidney'] == 1), 'image_id'])}")
    print(f"  no-kidney images: {len(no_kidney)}; the pipeline kept a region (a false kidney) on "
          f"{int((~empty_mask & (table['has_kidney'] == 0)).sum())}, nothing on "
          f"{int((empty_mask & (table['has_kidney'] == 0)).sum())}")
    first_case = kidney["case"].iloc[0]
    print(f"  my file -> shared image_id (case {first_case}):")
    for my_file, image_id in my_file_to_image_id.items():
        if my_file.startswith(f"case_{first_case:05d}_"):
            print(f"    {my_file} -> {image_id}")


if __name__ == "__main__":
    main()
