"""Kidney segmentation for abdominal CT (KiTS23) with classical image processing.

One module per phase:
    data_loading            - download KiTS23 cases, pick 6 slices per patient, train/test split
    phase1_enhancement      - contrast stretching and six enhancement algorithms (no HU window)
    phase2_segmentation     - background removal, global thresholding, Canny edges, morphology, rule filter
    phase3_classification   - the 30 shared features of one image (shared orientation) and the
                              k-NN predictions for has_kidney and has_tumor
    shared_features         - the shared feature function (columns, shape, GLCM, grey statistics)
    metrics                 - PSNR, CNR, Dice, IoU
    pipeline                - segment_kidney(image) -> mask, the entry point for other programs
"""
