"""Per-utterance evaluation: clean reference + every noisy / degraded version of it.

FIX 1: features are computed on N_SEGMENTS voiced segments (chosen on the clean signal,
       same time indices for every degraded version) and averaged.
FIX 2: CRQA terms (CRR, LOI) compare clean and degraded trajectories directly.
"""
import os, time
import numpy as np
import pandas as pd
import config as C
from audio_io import load_audio, load_noises, noise_crop, mix_snr, seed_for, DEGRADATIONS
from chaos_features import segment_starts, cut_segment, estimate_embedding, features, crqa_pair, warm_up
from csi import components, csi_from_components, component_distances, csi_ref_from_distances, COMP_KEYS

from baselines import all_baselines

_NOISES = None
RAW_KEYS = ("PermEn", "D2", "SampEn", "RR")


def init_worker():
    """Runs once inside every worker process."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    global _NOISES
    _NOISES = load_noises()
    warm_up(C.PARAMS)


def _mean(vals):
    a = np.asarray(vals, dtype=float)
    if np.all(np.isnan(a)):
        return np.nan
    return float(np.nanmean(a))


def _reference(clean, P, seed):
    scale = float(np.std(clean))
    segs = []
    for s in segment_starts(clean, P):
        seg = cut_segment(clean, s, P)
        tau, m = estimate_embedding(seg, P)
        raw = features(seg, tau, m, P, seed)
        comp = components(raw)
        seg_c = cut_segment(clean, s, P, scale=scale)            # clean-scaled copy for CRQA
        crr_self, _ = crqa_pair(seg_c, seg_c, m, tau, P["RR_THRESHOLD"])
        segs.append(dict(start=s, tau=tau, m=m, raw=raw, comp=comp, csi=csi_from_components(comp),
                         seg_c=seg_c, crr_self=crr_self))
    return dict(scale=scale, segs=segs)


def _ref_summary(ref):
    S = ref["segs"]
    return {"tau_ref": _mean([g["tau"] for g in S]), "m_ref": _mean([g["m"] for g in S]),
            "n_segments": len(S), "CRR_self": _mean([g["crr_self"] for g in S])}


def _evaluate(clean, deg, ref, P, seed, with_baselines):
    t0 = time.perf_counter()
    acc = {k: [] for k in ["tau", "m", "tau_chg", "m_chg", "CSI_abs", "CSI_fix", "CSI_ref", "CRR", "LOI", "seg_SNR"]}
    raw_abs_all, raw_fix_all, dist_all = [], [], []
    L, thr = P["SEG_LEN"], P["RR_THRESHOLD"]
    for g in ref["segs"]:
        s = g["start"]
        seg = cut_segment(deg, s, P)                               # same time indices as clean segment
        tau, m = estimate_embedding(seg, P)
        raw_abs = features(seg, tau, m, P, seed)                   # original absolute CSI (own embedding)
        raw_fix = raw_abs if (tau, m) == (g["tau"], g["m"]) else features(seg, g["tau"], g["m"], P, seed)
        comp_fix = components(raw_fix)
        dist = component_distances(comp_fix, g["comp"])
        seg_d = cut_segment(deg, s, P, scale=ref["scale"])        # degraded scaled like the clean reference
        crr, loi = crqa_pair(g["seg_c"], seg_d, g["m"], g["tau"], thr)
        cs = clean[s:s + L]; ns = deg[s:s + L] - cs
        for k, v in [("tau", tau), ("m", m), ("tau_chg", float(tau != g["tau"])), ("m_chg", float(m != g["m"])),
                     ("CSI_abs", csi_from_components(components(raw_abs))), ("CSI_fix", csi_from_components(comp_fix)),
                     ("CSI_ref", csi_ref_from_distances(dist)), ("CRR", crr), ("LOI", loi),
                     ("seg_SNR", 10 * np.log10((cs @ cs + 1e-12) / (ns @ ns + 1e-12)))]:
            acc[k].append(v)
        raw_abs_all.append(raw_abs); raw_fix_all.append(raw_fix); dist_all.append(dist)
    row = {k: _mean(v) for k, v in acc.items()}
    for k in RAW_KEYS:
        row[k] = _mean([r[k] for r in raw_abs_all])
        row[f"{k}_fix"] = _mean([r[k] for r in raw_fix_all])
    for k in COMP_KEYS:
        row[f"d_{k}"] = _mean([d[f"d_{k}"] for d in dist_all])
    if with_baselines:
        row.update(all_baselines(clean, deg, C.SR))
    row["t_sec"] = time.perf_counter() - t0
    return row


def evaluate_file(rec, P=None, with_baselines=True, do_degr=True):
    """Returns a list of result rows for one utterance (clean + all conditions)."""
    P = P or C.PARAMS
    noises = _NOISES if _NOISES is not None else load_noises()
    clean = load_audio(rec["local_path"])
    base = {k: rec.get(k) for k in ["utt_id", "speaker", "gender", "split"]}
    seed = seed_for(rec["utt_id"])
    ref = _reference(clean, P, seed)
    common = _ref_summary(ref)

    S = ref["segs"]
    r0 = {"tau": common["tau_ref"], "m": common["m_ref"], "tau_chg": 0.0, "m_chg": 0.0,
          **{k: _mean([g["raw"][k] for g in S]) for k in RAW_KEYS},
          **{f"{k}_fix": _mean([g["raw"][k] for g in S]) for k in RAW_KEYS},
          "CSI_abs": _mean([g["csi"] for g in S]), "CSI_fix": _mean([g["csi"] for g in S]),
          **{f"d_{k}": 0.0 for k in COMP_KEYS}, "CSI_ref": 0.0,
          "CRR": common["CRR_self"], "LOI": 1.0, "seg_SNR": np.nan}
    if with_baselines:
        r0.update(all_baselines(clean, clean, C.SR, identical=True))
    rows = [{**base, "kind": "clean", "noise": "", "snr": np.nan, "cond": "clean", **common, **r0}]

    for nz, arr in noises.items():
        seg_noise = noise_crop(arr, len(clean), seed_for(rec["utt_id"], nz))
        for snr in C.SNRS:
            deg = mix_snr(clean, seg_noise, snr)
            r = _evaluate(clean, deg, ref, P, seed, with_baselines)
            rows.append({**base, "kind": "noise", "noise": nz, "snr": snr, "cond": f"{nz} {snr} dB", **common, **r})

    if do_degr and C.DEGRADATIONS and rec.get("file_idx", 0) < C.DEGR_MAX_FILES:
        for name, (group, fn) in DEGRADATIONS.items():
            deg = fn(clean, seed_for(rec["utt_id"], name))
            r = _evaluate(clean, deg, ref, P, seed, with_baselines)
            rows.append({**base, "kind": "degr", "noise": group, "snr": np.nan, "cond": name, **common, **r})
    return rows


def merge_per_file(folder, out_csv):
    files = sorted(folder.glob("*.csv"))
    if not files:
        raise SystemExit(f"No per-file results in {folder}")
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    df.to_csv(out_csv, index=False)
    return df