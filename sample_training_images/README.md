# Sample training images

The 48 TRAINING slices used to tune and choose every setting (KiTS23 cases 12, 17, 18, 20, 21, 22, 36, 38; 6 slices each),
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
