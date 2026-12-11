"""
phase1_enhancement.py - Phase 1: normalisation and six enhancement algorithms.

Phase 1 covers:
    0. normalise the slice to 8-bit 0-255 by contrast stretching -> normalise_by_contrast_stretching
    then SIX algorithms, each applied SEPARATELY to the normalised slice (never chained):
    1. global histogram equalisation                  -> histogram_equalisation
    2. CLAHE                                          -> clahe_enhancement
    3. Perona-Malik anisotropic diffusion             -> anisotropic_diffusion_perona_malik
    4. median filter                                  -> median_filter
    5. Gaussian low-pass filter (frequency domain)    -> gaussian_lowpass_filter
    6. homomorphic filter (frequency domain)          -> homomorphic_filter
    plus the 2D DFT log-magnitude spectrum            -> dft_log_magnitude_spectrum
    PSNR and CNR for each                             -> see metrics.py

apply_phase1_algorithm() runs any one of the six; enhance_slice() runs the one whose
output goes to Phase 2. Every setting comes from config.py and was chosen on TRAINING
patients only (scripts/step2_compare_enhancement.py).

Textbook references ("Textbook: Ch. N") are to Gonzalez, R. C., & Woods, R. E. (2018).
Digital image processing (4th ed., US edition). Pearson.
"""

import cv2
import numpy as np

import config


# -----------------------------------------------------------------------------
# 0. Normalisation
# -----------------------------------------------------------------------------
def normalise_by_contrast_stretching(raw_slice: np.ndarray,
                                     lower_limit: float | None = None,
                                     upper_limit: float | None = None) -> np.ndarray:
    """Stretch a slice linearly to the full 8-bit range 0-255 (contrast stretching).

        output = (value - lower_limit) / (upper_limit - lower_limit) * 255

    By default the limits are the slice's OWN lowest and highest values (full range):
    the lowest value becomes 0, the highest 255, and nothing is clipped. No fixed
    numbers are used (no HU window), so the same step works on a raw CT slice and on a
    0-255 greyscale image such as a PNG (one that already spans 0-255 comes back unchanged).
    If limits are given, values outside them are clipped to 0 or 255.

    Inputs:
        raw_slice: 2D array of the image's own grey values (any range).
        lower_limit, upper_limit: optional stretch limits; default = the slice's min and max.
    Outputs:
        2D uint8 image in 0-255 (all zeros if the slice is completely flat).
    Textbook: Ch. 3 (Intensity Transformations and Spatial Filtering) - contrast stretching.
    """
    values = raw_slice.astype(np.float64)
    if lower_limit is None:
        lower_limit = values.min()
    if upper_limit is None:
        upper_limit = values.max()
    if upper_limit <= lower_limit:
        # A flat image has no contrast to stretch; avoid dividing by zero.
        return np.zeros(values.shape, dtype=np.uint8)

    clipped = np.clip(values, lower_limit, upper_limit)
    stretched = (clipped - lower_limit) / (upper_limit - lower_limit) * 255.0
    return np.round(stretched).astype(np.uint8)


# -----------------------------------------------------------------------------
# 1-2. Contrast: global histogram equalisation and CLAHE
# -----------------------------------------------------------------------------
def histogram_equalisation(image: np.ndarray) -> np.ndarray:
    """Global histogram equalisation: remap grey levels so the histogram is roughly flat.

    Every grey level v is sent to 255 * CDF(v), so crowded grey levels get spread apart.
    One mapping is used for the whole image.

    Inputs:
        image: 2D uint8 normalised slice.
    Outputs:
        2D uint8 equalised image.
    Textbook: Ch. 3 (Intensity Transformations and Spatial Filtering) - histogram equalisation.
    """
    return cv2.equalizeHist(image)


def clahe_enhancement(image: np.ndarray,
                      clip_limit: float = config.CLAHE_CLIP_LIMIT,
                      tile_grid: tuple[int, int] = config.CLAHE_TILE_GRID) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalisation.

    Equalises each tile separately (local contrast), but clips each tile's histogram
    at clip_limit first so that noise in flat areas is not blown up. Tiles are blended
    with bilinear interpolation so no tile borders show.

    Inputs:
        image: 2D uint8 normalised slice.
        clip_limit, tile_grid: see config (CLAHE_*).
    Outputs:
        2D uint8 enhanced image.
    Textbook: Ch. 3 (Intensity Transformations and Spatial Filtering) - local histogram processing.
        CLAHE: Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization.
        In P. S. Heckbert (Ed.), Graphics gems IV (pp. 474-485). Academic Press.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tuple(tile_grid))
    return clahe.apply(image)


# -----------------------------------------------------------------------------
# 3-4. Spatial smoothing: anisotropic diffusion and median
# -----------------------------------------------------------------------------
def perona_malik_conduction(gradient: np.ndarray, kappa: float, conduction: int) -> np.ndarray:
    """How much "heat" may flow across a given intensity difference.

    Near 1 for small differences (noise -> smooth it), near 0 for large
    differences (an organ edge -> leave it alone). Kappa sets where the switch happens.

        conduction 1: g = exp(-(gradient / kappa)^2)      favours high-contrast edges
        conduction 2: g = 1 / (1 + (gradient / kappa)^2)  favours wide regions

    Inputs:
        gradient: array of differences between a pixel and one neighbour.
        kappa: edge threshold in grey levels.
        conduction: 1 or 2 (which formula).
    Outputs:
        Array of conduction coefficients in (0, 1].
    Reference:
        Perona & Malik (1990), equations for g(.) - see anisotropic_diffusion_perona_malik.
    """
    ratio_squared = (gradient / kappa) ** 2
    if conduction == 1:
        return np.exp(-ratio_squared)
    if conduction == 2:
        return 1.0 / (1.0 + ratio_squared)
    raise ValueError("conduction must be 1 or 2")


def anisotropic_diffusion_perona_malik(image: np.ndarray,
                                       iterations: int = config.ANISO_ITERATIONS,
                                       kappa: float = config.ANISO_KAPPA,
                                       gamma: float = config.ANISO_GAMMA,
                                       conduction: int = config.ANISO_CONDUCTION) -> np.ndarray:
    """Edge-preserving smoothing: blur inside regions but not across edges.

    Each iteration, every pixel looks at its 4 neighbours (north, south, east, west).
    It moves towards each neighbour by  gamma * g(difference) * difference,
    where g() is near 1 for small differences (noise) and near 0 for large ones
    (edges). So noise is averaged away while the kidney/fat boundary stays sharp.

        I_new = I + gamma * (gN*dN + gS*dS + gE*dE + gW*dW)

    Written by hand with numpy (no library call) so every step can be explained.

    Inputs:
        image: 2D uint8 normalised slice.
        iterations: number of update steps (more = smoother).
        kappa: edge threshold in grey levels (see perona_malik_conduction).
        gamma: step size, must be <= 0.25 for the 4-neighbour scheme to be stable.
        conduction: 1 or 2 (see perona_malik_conduction).
    Outputs:
        2D uint8 smoothed image.
    Reference:
        Perona, P., & Malik, J. (1990). Scale-space and edge detection using
        anisotropic diffusion. IEEE Transactions on Pattern Analysis and Machine
        Intelligence, 12(7), 629-639.
    """
    if gamma > 0.25:
        # With 4 neighbours, a larger step can overshoot and make the image oscillate.
        raise ValueError("gamma must be <= 0.25 for a stable 4-neighbour update")

    # Work in float so small fractional updates are not lost to rounding each iteration.
    smoothed = image.astype(np.float64)

    for _ in range(iterations):
        # Difference from each pixel to its neighbour in each direction.
        # Pixels on the image border have no neighbour outside, so their difference
        # in that direction stays 0 (nothing flows in or out of the image).
        difference_north = np.zeros_like(smoothed)
        difference_north[1:, :] = smoothed[:-1, :] - smoothed[1:, :]

        difference_south = np.zeros_like(smoothed)
        difference_south[:-1, :] = smoothed[1:, :] - smoothed[:-1, :]

        difference_east = np.zeros_like(smoothed)
        difference_east[:, :-1] = smoothed[:, 1:] - smoothed[:, :-1]

        difference_west = np.zeros_like(smoothed)
        difference_west[:, 1:] = smoothed[:, :-1] - smoothed[:, 1:]

        # Flow from each direction = conduction coefficient x difference.
        total_flow = (
            perona_malik_conduction(difference_north, kappa, conduction) * difference_north
            + perona_malik_conduction(difference_south, kappa, conduction) * difference_south
            + perona_malik_conduction(difference_east, kappa, conduction) * difference_east
            + perona_malik_conduction(difference_west, kappa, conduction) * difference_west
        )
        smoothed = smoothed + gamma * total_flow

    return np.clip(np.round(smoothed), 0, 255).astype(np.uint8)


def median_filter(image: np.ndarray, kernel_size: int = config.MEDIAN_KERNEL_SIZE) -> np.ndarray:
    """Standard non-linear smoothing: replace each pixel by the median of its neighbourhood.

    The standard baseline that anisotropic diffusion is compared against.

    Inputs:
        image: 2D uint8 normalised slice.
        kernel_size: odd window side length (see config).
    Outputs:
        2D uint8 smoothed image.
    Textbook: Ch. 3 (Intensity Transformations and Spatial Filtering) - order-statistic / median filter.
    """
    return cv2.medianBlur(image, kernel_size)


# -----------------------------------------------------------------------------
# 5-6. Frequency domain: DFT spectrum, Gaussian low-pass and homomorphic filter
# -----------------------------------------------------------------------------
def dft_log_magnitude_spectrum(image: np.ndarray) -> np.ndarray:
    """Compute the 2D Discrete Fourier Transform and return its centred log-magnitude spectrum.

    Inputs:
        image: 2D slice (uint8 or float).
    Outputs:
        2D float array log(1 + |F(u, v)|), shifted so zero frequency is in the centre.
        The log is needed for display: the centre value is millions of times larger
        than the rest and would hide everything else.
    Textbook: Ch. 4 (Filtering in the Frequency Domain) - DFT, fftshift, log transform for display.
    """
    spectrum = np.fft.fftshift(np.fft.fft2(image.astype(np.float64)))
    return np.log1p(np.abs(spectrum))


def distance_from_spectrum_centre_squared(shape: tuple[int, int]) -> np.ndarray:
    """D(u, v)^2: squared distance of every frequency from the centre of a shifted spectrum.

    Both frequency filters are defined in terms of D (low frequencies near the centre,
    high frequencies far from it).

    Inputs:
        shape: (rows, cols) of the image.
    Outputs:
        2D float array of D^2, same shape as the image, centred like fftshift output.
    Textbook: Ch. 4 (Filtering in the Frequency Domain) - distance D(u, v) in filter transfer functions.
    """
    rows, cols = shape
    u = np.arange(rows) - rows // 2
    v = np.arange(cols) - cols // 2
    v_grid, u_grid = np.meshgrid(v, u)
    return (u_grid ** 2 + v_grid ** 2).astype(np.float64)


def filter_in_frequency_domain(image: np.ndarray, transfer_function: np.ndarray) -> np.ndarray:
    """Apply a frequency-domain filter H(u, v) to an image.

        image -> DFT -> shift zero frequency to the centre -> multiply by H
              -> shift back -> inverse DFT -> real part

    No zero padding: the slice is air on every side, so the wrap-around that the DFT
    assumes only joins air to air.

    Inputs:
        image: 2D array (float or uint8).
        transfer_function: 2D H(u, v), same shape, centred like fftshift output.
    Outputs:
        2D float filtered image. The imaginary part is only rounding error (both filters
        are symmetric about the centre), so only the real part is kept.
    Textbook: Ch. 4 (Filtering in the Frequency Domain) - steps for filtering in the frequency domain.
    """
    spectrum = np.fft.fftshift(np.fft.fft2(image.astype(np.float64)))
    filtered_spectrum = spectrum * transfer_function
    return np.real(np.fft.ifft2(np.fft.ifftshift(filtered_spectrum)))


def gaussian_lowpass_transfer_function(shape: tuple[int, int],
                                       cutoff_d0: float = config.GAUSSIAN_LOWPASS_CUTOFF_D0) -> np.ndarray:
    """Build the Gaussian low-pass filter H(u, v) = exp(-D^2 / (2 * D0^2)).

    H = 1 at the centre (the image's average brightness is kept), falls to 0.61 at
    D = D0 and smoothly towards 0 for high frequencies. Being smooth (no sharp cut-off),
    it causes no ringing, unlike an ideal low-pass filter.

    Inputs:
        shape: (rows, cols) of the image.
        cutoff_d0: D0 in frequency pixels (config.GAUSSIAN_LOWPASS_CUTOFF_D0).
    Outputs:
        2D float array H, centred like fftshift output.
    Textbook: Ch. 4 (Filtering in the Frequency Domain) - Gaussian lowpass filters.
    """
    return np.exp(-distance_from_spectrum_centre_squared(shape) / (2.0 * cutoff_d0 ** 2))


def gaussian_lowpass_filter(image: np.ndarray,
                            cutoff_d0: float = config.GAUSSIAN_LOWPASS_CUTOFF_D0) -> np.ndarray:
    """Smooth an image by removing high frequencies with a Gaussian low-pass filter.

    Noise is mostly high-frequency, so attenuating high frequencies reduces it; organ
    edges are high-frequency too, so too small a D0 blurs them (checked with the
    edge-strength ratio in step 2).

    Inputs:
        image: 2D uint8 normalised slice.
        cutoff_d0: D0 in frequency pixels (see config).
    Outputs:
        2D uint8 smoothed image. H(0, 0) = 1 and H >= 0, so the result is a weighted
        average of the input and stays within 0-255; it is only rounded.
    Textbook: Ch. 4 (Filtering in the Frequency Domain) - Gaussian lowpass filters.
    """
    transfer_function = gaussian_lowpass_transfer_function(image.shape, cutoff_d0)
    smoothed = filter_in_frequency_domain(image, transfer_function)
    return np.clip(np.round(smoothed), 0, 255).astype(np.uint8)


def gaussian_high_emphasis_filter(shape: tuple[int, int],
                                  gamma_low: float = config.HOMOMORPHIC_GAMMA_LOW,
                                  gamma_high: float = config.HOMOMORPHIC_GAMMA_HIGH,
                                  cutoff_d0: float = config.HOMOMORPHIC_CUTOFF_D0,
                                  sharpness_c: float = config.HOMOMORPHIC_SHARPNESS_C) -> np.ndarray:
    """Build the homomorphic filter H(u, v) for a centred spectrum.

        H(u, v) = (gamma_high - gamma_low) * (1 - exp(-c * D^2 / D0^2)) + gamma_low

    D(u, v) is the distance from the centre of the spectrum. At D = 0 (slow
    brightness changes) H = gamma_low; far from the centre (fine detail) H -> gamma_high.

    Inputs:
        shape: (rows, cols) of the image.
        gamma_low, gamma_high, cutoff_d0, sharpness_c: see config (HOMOMORPHIC_*).
    Outputs:
        2D float array H, same shape as the image, centred like fftshift output.
    Textbook: Ch. 4 (Filtering in the Frequency Domain) - homomorphic filtering, Gaussian high-emphasis transfer function.
    """
    distance_squared = distance_from_spectrum_centre_squared(shape)
    return (gamma_high - gamma_low) * (1 - np.exp(-sharpness_c * distance_squared / cutoff_d0 ** 2)) + gamma_low


def homomorphic_filter(image: np.ndarray,
                       gamma_low: float = config.HOMOMORPHIC_GAMMA_LOW,
                       gamma_high: float = config.HOMOMORPHIC_GAMMA_HIGH,
                       cutoff_d0: float = config.HOMOMORPHIC_CUTOFF_D0,
                       sharpness_c: float = config.HOMOMORPHIC_SHARPNESS_C) -> np.ndarray:
    """Correct slow brightness gradients and boost detail, working in the frequency domain.

    Model: image = illumination x reflectance. Illumination changes slowly (low
    frequencies), reflectance/detail changes quickly (high frequencies). Taking the
    log turns the product into a sum, so one filter can treat them separately:

        log -> DFT -> multiply by H(u, v) -> inverse DFT -> exp

    gamma_low < 1 flattens slow gradients across the abdomen; gamma_high > 1
    sharpens detail.

    Inputs:
        image: 2D uint8 normalised slice.
        gamma_low, gamma_high, cutoff_d0, sharpness_c: see config (HOMOMORPHIC_*).
    Outputs:
        2D uint8 filtered image, stretched back to 0-255 with the same full-range
        contrast stretching as the normalisation (so H = 1 returns the input unchanged).
    Reference:
        Oppenheim, A. V., Schafer, R. W., & Stockham, T. G. (1968). Nonlinear
        filtering of multiplied and convolved signals. Proceedings of the IEEE,
        56(8), 1264-1291.
        Gonzalez, R. C., & Woods, R. E. (2018). Digital image processing
        (4th ed., US edition). Pearson. (Section on homomorphic filtering.)
    """
    # log(1 + x) instead of log(x): black pixels are 0 and log(0) is undefined.
    log_image = np.log1p(image.astype(np.float64))

    high_emphasis = gaussian_high_emphasis_filter(image.shape, gamma_low, gamma_high, cutoff_d0, sharpness_c)
    filtered_log_image = filter_in_frequency_domain(log_image, high_emphasis)

    # exp(x) - 1 undoes log(1 + x). gamma_low != 1 changes the overall brightness, so
    # the result is stretched back to 0-255 (from its own min and max, like the input).
    filtered_image = np.expm1(filtered_log_image)
    return normalise_by_contrast_stretching(filtered_image)


# -----------------------------------------------------------------------------
# Running the algorithms
# -----------------------------------------------------------------------------
def apply_phase1_algorithm(normalised_image: np.ndarray, algorithm: str) -> np.ndarray:
    """Run ONE of the six Phase 1 algorithms on the normalised slice, with its config.py settings.

    The algorithms are alternatives, never chained: each one gets the normalised slice
    itself as input.

    Inputs:
        normalised_image: 2D uint8 output of normalise_by_contrast_stretching.
        algorithm: one of config.PHASE1_ALGORITHMS.
    Outputs:
        2D uint8 enhanced image.
    """
    if algorithm == "histogram_equalisation":
        return histogram_equalisation(normalised_image)
    if algorithm == "clahe":
        return clahe_enhancement(normalised_image)
    if algorithm == "anisotropic_diffusion":
        return anisotropic_diffusion_perona_malik(normalised_image)
    if algorithm == "median":
        return median_filter(normalised_image)
    if algorithm == "gaussian_lowpass":
        return gaussian_lowpass_filter(normalised_image)
    if algorithm == "homomorphic":
        return homomorphic_filter(normalised_image)
    raise ValueError(f"unknown Phase 1 algorithm {algorithm!r}; expected one of {config.PHASE1_ALGORITHMS}")


def enhance_slice(raw_slice: np.ndarray,
                  algorithm: str | None = config.PHASE1_ALGORITHM_FOR_SEGMENTATION) -> np.ndarray:
    """Phase 1 as the pipeline uses it: normalise, then the ONE algorithm chosen for Phase 2.

    Inputs:
        raw_slice: 2D array of the image's own grey values (raw CT values or a 0-255 image).
        algorithm: which of the six (default config.PHASE1_ALGORITHM_FOR_SEGMENTATION,
            chosen by PSNR + CNR on the training slices in step 2).
    Outputs:
        2D uint8 enhanced image fed into Phase 2.
    """
    if algorithm is None:
        raise ValueError("config.PHASE1_ALGORITHM_FOR_SEGMENTATION is not set yet "
                         "(it is chosen in scripts/step2_compare_enhancement.py)")
    return apply_phase1_algorithm(normalise_by_contrast_stretching(raw_slice), algorithm)
