"""
All paths, seeds and parameters live here. Edit this file, nothing else, to change a run.
"""
import os
from pathlib import Path

# ----------------------------------------------------------------------------- paths
ROOT = Path(os.environ.get("CSI_ROOT", r"E:\Research Work\ARR October Submission"))
DATASET = ROOT / "Dataset"
VCTK_DIR = DATASET / "VCTK Corpus"
NOISE_DIR = DATASET / "Noises"                 # your 8 *_noise_5min.wav files
NOISE_CACHE = DATASET / "Noises_16k"           # auto-created 16 kHz .npy copies
SPLIT_DIR = DATASET / "splits"
MANIFEST = SPLIT_DIR / "manifest.csv"          # written by download_vctk_subset.py

RESULTS = ROOT / "Results"
PER_FILE_DIR = RESULTS / "raw" / "per_file"    # one CSV per utterance (crash-safe)
SENS_DIR = RESULTS / "raw" / "sensitivity"
RESULTS_ALL = RESULTS / "raw" / "results_all.csv"
SENS_ALL = RESULTS / "raw" / "sensitivity_all.csv"
RUN_INFO = RESULTS / "raw" / "run_info.json"
TABLE_DIR = RESULTS / "tables"

# ----------------------------------------------------------------------------- run settings
SEED = 1234
SR = 16000
SNRS = [-10, -5, 0, 5, 10]
NOISE_NAME_FIX = {"Exibition": "Exhibition"}
N_WORKERS = max(1, (os.cpu_count() or 2) - 2)  # i5-13420H: 12 threads -> 10 workers
MAX_FILES = None
#   ^ set e.g. MAX_FILES = 50 for a pilot; None = every file in manifest.csv

DEGRADATIONS = True        # codec / packet-loss / bandwidth conditions (Tables 21-22)
DEGR_MAX_FILES = 500       # apply them to the first N files only (keeps runtime down)

# ----------------------------------------------------------------------------- CSI parameters
# Defaults reproduce the original Colab compute_csi().
PARAMS = dict(
    SEG_LEN=3000,          # samples per analysis segment (~190 ms)
    N_SEGMENTS=3,          # FIX 1: several segments per utterance, results averaged (1 = original)
    SEG_MODE="energy",     # FIX 1: "energy" = highest-energy (voiced) non-overlapping windows; "middle" = original
    AMI_MAX_DELAY=50,
    AMI_BINS=32,
    FNN_MAX_DIM=8,
    FNN_RTOL=15.0,
    FNN_ATOL=2.0,
    FNN_THEILER=0,         # 0 = original behaviour; >0 excludes temporally close neighbours
    PERM_CAP=6,            # permutation order = min(m, PERM_CAP)
    SAMPEN_M=2,
    SAMPEN_R=0.2,          # tolerance = SAMPEN_R * std(segment)
    RR_THRESHOLD=0.8,
    RR_SUBSAMPLE=0,        # 0 = use all state pairs (deterministic); 600 = original random subsample
    D2_LOG_RMIN=-0.5, D2_LOG_RMAX=0.8, D2_N_R=25,
)

# ----------------------------------------------------------------------------- sensitivity (dev split only)
SENS_FILES = 60
SENS_GRID = {               # one-at-a-time variations around PARAMS
    "SEG_LEN": [2000, 4000],
    "AMI_BINS": [16, 64],
    "FNN_MAX_DIM": [6, 10],
    "FNN_THEILER": [10],
    "RR_THRESHOLD": [0.5, 1.2],
    "PERM_CAP": [5, 7],
    "SEG_MODE": ["middle"],
    "N_SEGMENTS": [1, 5],
}

# ----------------------------------------------------------------------------- statistics
BOOTSTRAP_B = 500           # utterance-level bootstrap resamples for confidence intervals


def make_dirs():
    for d in [NOISE_CACHE, SPLIT_DIR, PER_FILE_DIR, SENS_DIR, TABLE_DIR]:
        d.mkdir(parents=True, exist_ok=True)