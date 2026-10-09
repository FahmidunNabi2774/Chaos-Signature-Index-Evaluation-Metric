"""
Run this FIRST:   python quick_test.py
 1. checks that the dataset, manifest and noise files are found
 2. compares the fast functions against your original Colab implementations
 3. times a few utterances and estimates the total runtime of the full run
"""
import time
from math import factorial, log2
import numpy as np
import config as C
import pipeline
from audio_io import load_manifest, ensure_noise_cache, load_audio
from chaos_features import (segment_start, cut_segment, estimate_delay_ami, estimate_dimension_fnn,
                            perm_entropy_nb, sampen_nb, corr_dim, warm_up)
from scipy.spatial import cKDTree


# ---------------- original Colab implementations (copied, used only for checking) ----------------
def orig_ami(signal, max_delay=50, bins=32):
    ami = []
    for tau in range(1, max_delay + 1):
        x, y = signal[:-tau], signal[tau:]
        h, _, _ = np.histogram2d(x, y, bins=bins); p = h / h.sum()
        px, py = p.sum(1), p.sum(0); mk = p > 0
        ami.append(np.sum(p[mk] * np.log2(p[mk] / (px[:, None] * py[None, :])[mk])))
    for i in range(1, len(ami) - 1):
        if ami[i - 1] > ami[i] and ami[i] < ami[i + 1]:
            return i + 1
    return int(np.argmin(ami)) + 1


def orig_fnn(signal, delay, max_dim=8, r_tol=15, a_tol=2):
    r_a = np.std(signal)
    for m in range(1, max_dim + 1):
        n = len(signal) - m * delay
        if n < 100:
            break
        E = np.array([signal[i:i + m * delay:delay] for i in range(n)])
        d, ix = cKDTree(E).query(E, k=2, p=2)
        fn = 0
        for i in range(n):
            dn = abs(signal[i + m * delay] - signal[ix[i, 1] + m * delay])
            if dn / (d[i, 1] + 1e-10) > r_tol or np.sqrt(d[i, 1] ** 2 + dn ** 2) / r_a > a_tol:
                fn += 1
        if fn / n < 0.05 or m == max_dim:
            return m
    return max_dim


def orig_perm(x, order, delay):
    counts = {}
    for i in range(len(x) - delay * (order - 1)):
        pat = tuple(np.argsort(x[i:i + delay * order:delay]))
        counts[pat] = counts.get(pat, 0) + 1
    p = np.array(list(counts.values())) / sum(counts.values())
    return -np.sum(p * np.log2(p + 1e-12)) / log2(factorial(order))


def check_equivalence(segs):
    print("\n[2] Equivalence with the original Colab functions")
    try:
        import nolds
    except ImportError:
        nolds = None
        print("    (pip install nolds to also compare SampEn and D2)")
    P = C.PARAMS
    for k, s in enumerate(segs):
        t_o = orig_ami(s); t_n = estimate_delay_ami(s, P["AMI_MAX_DELAY"], P["AMI_BINS"])
        m_o = orig_fnn(s, t_o); m_n = estimate_dimension_fnn(s, t_n)
        order = min(m_n, P["PERM_CAP"])
        msg = f"    seg{k}: tau {t_o}/{t_n}  m {m_o}/{m_n}"
        if order >= 2:
            msg += f"  PermEn {orig_perm(s, order, t_n):.4f}/{perm_entropy_nb(s, order, t_n):.4f}"
        if nolds is not None:
            se_o = nolds.sampen(s, emb_dim=2, tolerance=0.2 * np.std(s))
            se_n = sampen_nb(s, 2, 0.2 * np.std(s))
            d2_o = nolds.corr_dim(s, emb_dim=m_n, lag=t_n, rvals=np.logspace(-0.5, 0.8, 25), fit="poly")
            d2_n = corr_dim(s, m_n, t_n, P)
            msg += f"  SampEn {se_o:.4f}/{se_n:.4f}  D2 {d2_o:.4f}/{d2_n:.4f}"
        print(msg + "   (original/new)")


def main():
    C.make_dirs()
    print("[1] Setup")
    man = load_manifest()
    noises = ensure_noise_cache()
    print(f"    manifest: {len(man)} files | dev {int((man.split == 'dev').sum())} / test {int((man.split == 'test').sum())}")
    print(f"    noises  : {list(noises)}")
    print(f"    workers : {C.N_WORKERS}")

    segs = []
    for p in man["local_path"].head(3):
        x = load_audio(p)
        segs.append(cut_segment(x, segment_start(x, C.PARAMS), C.PARAMS))
    warm_up(C.PARAMS)
    check_equivalence(segs)

    print("\n[3] Timing (single process)")
    pipeline.init_worker()
    recs = man.head(3).to_dict("records")
    ts, ns = [], []
    for r in recs:
        t = time.time(); rows = pipeline.evaluate_file(r); ts.append(time.time() - t); ns.append(len(rows))
        print(f"    {r['utt_id']}: {len(rows)} signals in {ts[-1]:.1f}s")
    per_signal = sum(ts) / sum(ns)
    n_degr = len(pipeline.DEGRADATIONS) if C.DEGRADATIONS else 0
    n_signals = len(man) * (1 + len(noises) * len(C.SNRS)) + min(len(man), C.DEGR_MAX_FILES) * n_degr
    eff = 0.65                      # laptop E-cores + thermals: assume ~65% parallel efficiency
    total_h = per_signal * n_signals / (C.N_WORKERS * eff) / 3600
    print(f"\n    ~{per_signal:.2f}s per signal x {n_signals} signals on {C.N_WORKERS} workers "
          f"≈ {total_h:.1f} h for the full run (rough estimate, could be ±50%)")
    print("    If that is too long: set DEGRADATIONS=False, or MAX_FILES, in config.py")


if __name__ == "__main__":
    main()
