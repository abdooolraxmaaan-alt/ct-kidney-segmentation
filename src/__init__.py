"""Kidney segmentation for abdominal CT (KiTS23) with classical image processing.

One module per phase:
    data_loading            - download KiTS23 cases, pick 6 slices per patient, train/test split
    phase1_enhancement      - contrast stretching and six enhancement algorithms (no HU window)
    phase2_segmentation     - background removal, global thresholding, Canny edges, morphology, rule filter
    phase3_classification   - 19 features per image and two k-NN classifiers (Kidney, Tumor)
    metrics                 - PSNR, CNR, Dice, IoU, classification scores
    pipeline                - segment_kidney(image) -> mask, the entry point for other programs
"""
