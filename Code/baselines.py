"""Reference metrics: PESQ (wideband), STOI, ESTOI, SI-SDR."""
import numpy as np
from pesq import pesq
from pystoi import stoi


def si_sdr(ref, est):
    ref = ref - ref.mean(); est = est - est.mean()
    target = (est @ ref) / (ref @ ref + 1e-12) * ref
    noise = est - target
    return float(10 * np.log10((target @ target + 1e-12) / (noise @ noise + 1e-12)))


def all_baselines(ref, deg, sr, identical=False):
    out = {}
    try:
        out["PESQ"] = float(pesq(sr, ref.astype(np.float32), deg.astype(np.float32), "wb"))
    except Exception:
        out["PESQ"] = np.nan
    try:
        out["STOI"] = float(stoi(ref, deg, sr, extended=False))
    except Exception:
        out["STOI"] = np.nan
    try:
        out["ESTOI"] = float(stoi(ref, deg, sr, extended=True))
    except Exception:
        out["ESTOI"] = np.nan
    out["SI_SDR"] = np.nan if identical else si_sdr(ref, deg)    # infinite for identical signals
    return out
