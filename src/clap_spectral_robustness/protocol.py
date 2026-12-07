"""Every choice fixed before looking at the test folds, in one place."""

from pathlib import Path

from .denoise import SpectralSubtraction, Wiener

DATA_DIR = Path("data/ESC-50")
RESULTS_DIR = Path("results")

MODEL_NAME = "laion/clap-htsat-unfused"
PROMPT = "this is the sound of {}"

NOISES = ("white", "pink")
SNRS_DB = (20, 10, 0)
CONDITIONS = tuple((noise, snr) for noise in NOISES for snr in SNRS_DB)

DEV_FOLDS = (1,)
TEST_FOLDS = (2, 3, 4, 5)

# Seeds must differ by less than 1000 (see `noise.clip_seed`), and the development
# seed stays out of the test seeds so no noise realisation is shared between the two.
DEV_SEED = 7
TEST_SEEDS = (42, 43, 44, 45, 46)

FLOORS = (0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8)
GRID = {
    "subtraction": [SpectralSubtraction(alpha, beta) for alpha in (0.5, 1.0, 1.5, 2.0) for beta in FLOORS],
    "wiener": [Wiener(eta, beta) for eta in (0.0, 0.5, 0.9, 0.98) for beta in FLOORS],
}

FAMILIES = {"subtraction": SpectralSubtraction, "wiener": Wiener}

# Textbook settings, for comparison with the tuned ones. The subtraction is also the
# setting of the 2 December talk; eta = 0.98 is the value of Ephraim & Malah.
CLASSIC = {"subtraction_classic": SpectralSubtraction(alpha=1.0, beta=0.05), "wiener_classic": Wiener(eta=0.98, beta=0.05)}
