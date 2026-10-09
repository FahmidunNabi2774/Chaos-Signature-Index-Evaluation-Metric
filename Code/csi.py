"""
CSI scoring.

CSI_abs  : your original absolute Chaos Signature Index (formula unchanged).
CSI_ref  : reference-aware version. The degraded segment is embedded with the CLEAN
           signal's (tau, m), its four CSI components are computed, and CSI_ref is the
           mean absolute difference to the clean components.  0 = same nonlinear
           structure as the clean speech; larger = more structural change.
           All four components are already bounded in [0, 1], so no rescaling is needed.
"""
import numpy as np
import pandas as pd

COMP_KEYS = ("struct", "attractor", "predict", "recur")


def _ok(v):
    return v is not None and not np.isnan(v)


def components(raw):
    p, d2, s, rr = raw.get("PermEn", np.nan), raw.get("D2", np.nan), raw.get("SampEn", np.nan), raw.get("RR", np.nan)
    c = {k: np.nan for k in COMP_KEYS}
    if _ok(p):
        c["struct"] = 1.0 - p
    if _ok(d2) and d2 != -1.0:
        c["attractor"] = 1.0 / (d2 + 1.0)
    if _ok(s):
        c["predict"] = 1.0 / (s + 1.0)            # SampEn = inf  ->  0, as in the original
    if _ok(rr):
        c["recur"] = rr * (1.0 - p) if (_ok(p) and p > 0.90) else rr   # original penalty rule
    return c


def csi_from_components(c):
    vals = [v for v in c.values() if _ok(v)]
    return float(np.mean(vals)) if vals else np.nan


def csi_abs(raw):
    return csi_from_components(components(raw))


def component_distances(c_deg, c_ref):
    return {f"d_{k}": (abs(c_deg[k] - c_ref[k]) if _ok(c_deg[k]) and _ok(c_ref[k]) else np.nan)
            for k in COMP_KEYS}


def csi_ref_from_distances(d, keys=COMP_KEYS):
    vals = [d[f"d_{k}"] for k in keys if _ok(d[f"d_{k}"])]
    return float(np.mean(vals)) if vals else np.nan


# ============================================================================= FIX 3: CSI_ref2
# Reference-aware score built from RELATIVE feature changes instead of raw component gaps.
#   * log-ratios for RR and SampEn (they change by orders of magnitude under noise),
#   * CRQA terms: drop in cross-recurrence (CRR) and loss of trajectory following (1 - LOI),
#   * every term divided by its standard deviation on the DEV split only, then averaged,
#     so no term dominates just because of its numeric scale.
NL_TERMS = ["q_PermEn", "q_D2", "q_SampEn", "q_RR"]        # nonlinear-feature terms
CRQA_TERMS = ["q_CRR", "q_LOI"]                             # cross-recurrence terms
ALL_TERMS = NL_TERMS + CRQA_TERMS


def add_ref2_terms(df):
    """Adds the q_* columns (one row per signal; clean rows get 0)."""
    cl = df[df.kind == "clean"].drop_duplicates("utt_id").set_index("utt_id")
    ref = lambda col: df["utt_id"].map(cl[col])
    se = lambda v: np.log(np.clip(v.astype(float), 0, 10) + 0.01)      # SampEn may be inf
    df["q_PermEn"] = (df["PermEn_fix"] - ref("PermEn")).abs()
    df["q_D2"] = (df["D2_fix"] - ref("D2")).abs()
    df["q_SampEn"] = (se(df["SampEn_fix"]) - se(ref("SampEn"))).abs()
    df["q_RR"] = (np.log(df["RR_fix"] + 1e-3) - np.log(ref("RR") + 1e-3)).abs()
    if "CRR" in df:
        df["q_CRR"] = (np.log(ref("CRR") + 1e-6) - np.log(df["CRR"] + 1e-6)).clip(lower=0)
        df["q_LOI"] = (1.0 - df["LOI"]).clip(lower=0)
    return df


def fit_scales(dev_df, terms=ALL_TERMS):
    d = dev_df[dev_df.kind != "clean"]
    return {t: float(d[t].std()) for t in terms if t in d and d[t].std() > 0}


def ref2_score(df, scales, terms=ALL_TERMS):
    cols = [t for t in terms if t in scales]
    if not cols:
        return pd.Series(np.nan, index=df.index)
    return pd.concat([df[t] / scales[t] for t in cols], axis=1).mean(axis=1, skipna=True)