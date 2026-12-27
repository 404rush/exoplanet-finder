"""Numbers shared by every step, kept in one place so training and scoring always agree."""

from pathlib import Path

DATA = Path("data")
FITS_DIR = DATA / "fits"
CATALOG = DATA / "koi.csv"
DATASET = DATA / "views.npz"
MODELS = Path("models")
RESULTS = Path("results")

GLOBAL_BINS = 201        # the whole orbit
LOCAL_BINS = 101         # a zoom on the dip
LOCAL_DURATIONS = 2.5    # the zoom reaches this many transit durations either side

KEPLER_90 = 11442793     # kept out of training so it can be used as a final test
SEED = 7

# ﹏𓊝﹏
