"""
Builds every results table from Results/raw/results_all.csv (+ sensitivity_all.csv).
Run:  python make_tables.py      -> Results/tables/*.csv, *.tex and all_tables.xlsx
Main tables use the held-out TEST speakers; sensitivity uses DEV speakers only.
"""
import json, platform, time, warnings
import numpy as np
import pandas as pd
from scipy import stats
import config as C
from paper_export import export_paper_set
warnings.filterwarnings("ignore")

from csi import add_ref2_terms, fit_scales, ref2_score, NL_TERMS, CRQA_TERMS, ALL_TERMS

TABLES = {}
MAIN = "CSI_ref2"                       # headline metric (FIX 3)
OURS = ["CSI_abs", "CSI_ref", "CSI_ref2"]
FEATS = ["PermEn", "D2", "SampEn", "RR"]
BASE = ["PESQ", "STOI", "ESTOI", "SI_SDR"]
DCOMP = ["d_struct", "d_attractor", "d_predict", "d_recur"]
METRICS = OURS + FEATS + BASE


def add(tid, name, t):
    TABLES[f"{tid}_{name}"] = t
    print(f"\n=== {tid} {name} ===")
    print(t.head(30).to_string(index=False))


def msd(s, nd=3):
    s = pd.Series(s).dropna()
    if not len(s):
        return "–"
    return f"{s.mean():.{nd}f} ± {s.std(ddof=1) if len(s) > 1 else 0:.{nd}f}"


def rho(x, y):
    d = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 4 or d.x.nunique() < 2 or d.y.nunique() < 2:
        return np.nan, np.nan
    r, p = stats.spearmanr(d.x, d.y)
    return float(r), float(p)


def boot_rho(df, x, y, B, seed=C.SEED):
    """Spearman rho with an utterance-level (cluster) bootstrap 95% CI."""
    d = df[["utt_id", x, y]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 10:
        return np.nan, np.nan, np.nan
    xv, yv = d[x].to_numpy(), d[y].to_numpy()
    groups = list(d.groupby("utt_id").indices.values())
    r0 = stats.spearmanr(xv, yv)[0]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        vals.append(stats.spearmanr(xv[idx], yv[idx])[0])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return r0, lo, hi


def holm(p):
    p = np.asarray(p, float); m = len(p); out = np.full(m, np.nan)
    order = np.argsort(p); run = 0.0
    for k, i in enumerate(order):
        if np.isnan(p[i]):
            continue
        run = max(run, min(1.0, (m - k) * p[i])); out[i] = run
    return out


def mean_ci(x):
    x = pd.Series(x).dropna(); n = len(x)
    if n < 2:
        return n, x.mean() if n else np.nan, np.nan, np.nan, "–"
    sd = x.std(ddof=1); sem = sd / np.sqrt(n); t = stats.t.ppf(0.975, n - 1)
    return n, x.mean(), sd, sem, f"[{x.mean() - t * sem:.3f}, {x.mean() + t * sem:.3f}]"


def wilcoxon_row(a, b, label, metric):
    d = (pd.Series(a) - pd.Series(b)).dropna(); d = d[d != 0]
    if len(d) < 5:
        return {"Metric": metric, "Comparison": label, "N": len(d)}
    rk = stats.rankdata(np.abs(d)); wp, wm = rk[d > 0].sum(), rk[d < 0].sum()
    return {"Metric": metric, "Comparison": label, "N": len(d), "Mean d": round(d.mean(), 4),
            "Median d": round(d.median(), 4), "W+": round(wp, 1), "W−": round(wm, 1),
            "r_rb (effect)": round((wp - wm) / (wp + wm), 3), "p": stats.wilcoxon(d).pvalue}


def main():
    C.make_dirs()
    df = pd.read_csv(C.RESULTS_ALL)
    df = df.replace([np.inf, -np.inf], np.nan)
    clean_csi = df[df.kind == "clean"].set_index("utt_id")["CSI_abs"]
    df["dCSI"] = df["CSI_abs"] - df["utt_id"].map(clean_csi)
    df = add_ref2_terms(df)
    dev = df[df.split == "dev"]
    SCALES = fit_scales(dev if len(dev) else df)               # scales come from DEV speakers only
    (C.TABLE_DIR / "csi_ref2_dev_scales.json").write_text(json.dumps(SCALES, indent=2))
    df["CSI_ref2"] = ref2_score(df, SCALES, ALL_TERMS)
    df["CSI_ref2_nl"] = ref2_score(df, SCALES, NL_TERMS)
    T = df[df.split == "test"]
    if T.empty:
        print("WARNING: no test-split rows; using all rows"); T = df
    N, Cl, Dg = T[T.kind == "noise"], T[T.kind == "clean"], df[df.kind == "degr"]
    SN = sorted(N.snr.unique())
    info = json.loads(C.RUN_INFO.read_text()) if C.RUN_INFO.exists() else {}

    # T01 ---------------------------------------------------------------------------------------
    add("T01", "dataset_protocol", pd.DataFrame([
        ("Corpus", "CSTR VCTK 0.92, mic1, 48 kHz FLAC resampled to 16 kHz"),
        ("Utterances (all / dev / test)", f"{df.utt_id.nunique()} / {df[df.split == 'dev'].utt_id.nunique()} / {T.utt_id.nunique()}"),
        ("Speakers (dev / test)", f"{df[df.split == 'dev'].speaker.nunique()} / {T.speaker.nunique()} (speaker-disjoint)"),
        ("Noise types", ", ".join(sorted(N.noise.unique()))),
        ("SNR levels (dB)", ", ".join(f"{s:g}" for s in SN)),
        ("Mixing", "one random 5-min noise crop per utterance and noise type, scaled to each SNR"),
        ("Noisy signals (test)", str(len(N))),
        ("Channel / bandwidth conditions", f"{Dg.cond.nunique()} types on {Dg.utt_id.nunique()} utterances"),
        ("Analysis segment", f"{C.PARAMS['SEG_LEN']} samples ({C.PARAMS['SEG_LEN'] / C.SR * 1000:.0f} ms), {C.PARAMS['SEG_MODE']}"),
        ("Random seed", str(C.SEED)),
    ], columns=["Item", "Setting"]))

    # T02 ---------------------------------------------------------------------------------------
    P = C.PARAMS
    add("T02", "metric_definitions", pd.DataFrame([
        ("τ (delay)", "first local minimum of average mutual information", f"max {P['AMI_MAX_DELAY']}, {P['AMI_BINS']} bins"),
        ("m (dimension)", "false nearest neighbours < 5%", f"max {P['FNN_MAX_DIM']}, Rtol {P['FNN_RTOL']}, Atol {P['FNN_ATOL']}, Theiler {P['FNN_THEILER']}"),
        ("PermEn", "normalised permutation entropy", f"order min(m,{P['PERM_CAP']}), delay τ"),
        ("D2", "correlation dimension (least-squares slope)", f"embedding (m, τ), {P['D2_N_R']} radii 10^{P['D2_LOG_RMIN']}–10^{P['D2_LOG_RMAX']}"),
        ("SampEn", "sample entropy", f"m={P['SAMPEN_M']}, r={P['SAMPEN_R']}·σ"),
        ("RR", "recurrence rate", f"embedding (m, τ), threshold {P['RR_THRESHOLD']}"),
        ("CSI_abs", "mean of 1−PermEn, 1/(D2+1), 1/(SampEn+1), RR (penalised if PermEn>0.9)", "own (m, τ) per signal"),
        ("CSI_ref", "mean |Δ component| between degraded and clean, clean (m, τ) for both", "0 = identical structure"),
        ("PESQ / STOI / ESTOI / SI-SDR", "intrusive reference metrics", "full utterance, 16 kHz"),
    ], columns=["Symbol", "Definition", "Parameters"]))

    # T03 noise inventory ---------------------------------------------------------------------------
    from scipy import signal as sps
    rows = []
    for p in sorted(C.NOISE_CACHE.glob("*.npy")):
        x = np.asarray(np.load(p, mmap_mode="r")[: 60 * C.SR], dtype=np.float64)
        f, Pw = sps.welch(x, C.SR, nperseg=2048)
        lv = 10 * np.log10((x[: len(x) // C.SR * C.SR].reshape(-1, C.SR) ** 2).mean(1) + 1e-20)
        rows.append({"Noise": p.stem, "Spectral centroid (Hz)": round(float((f * Pw).sum() / Pw.sum())),
                     "Spectral flatness": round(float(np.exp(np.mean(np.log(Pw + 1e-20))) / Pw.mean()), 4),
                     "1-s level SD (dB)": round(float(lv.std()), 2),
                     "Stationarity": "stationary" if lv.std() < 1.0 else "non-stationary"})
    add("T03", "noise_inventory", pd.DataFrame(rows))

    # T04-T06 ------------------------------------------------------------------------------------------
    add("T04", "overall_summary", pd.DataFrame(
        [{"Condition": lab, "n": len(d), **{m: msd(d[m]) for m in METRICS}}
         for lab, d in [("Clean", Cl), ("Noisy (all)", N), ("Channel/bandwidth", Dg)] if len(d)]))
    cols = OURS + ["dCSI", "CRR", "LOI"] + FEATS + BASE + ["tau", "m"]
    t5 = [{"SNR (dB)": "clean", "n": len(Cl), **Cl[cols].mean().round(4).to_dict()}]
    t5 += [{"SNR (dB)": f"{s:g}", "n": int((N.snr == s).sum()), **N[N.snr == s][cols].mean().round(4).to_dict()} for s in SN]
    add("T05", "snr_wise", pd.DataFrame(t5))
    g = N.groupby("noise")
    t6 = g[cols].mean().round(4); t6.insert(0, "n", g.size())
    add("T06", "noise_type_wise", t6.reset_index().rename(columns={"noise": "Noise"}))

    # T07-T10 noise x SNR matrices -------------------------------------------------------------------------
    for tid, m in [("T07", "CSI_abs"), ("T08", MAIN), ("T09", "PESQ"), ("T10", "STOI")]:
        pv = N.pivot_table(index="noise", columns="snr", values=m, aggfunc="mean")
        pv["Mean"] = pv.mean(1); pv.loc["Mean"] = pv.mean(0)
        pv.columns = [f"{c:g} dB" if not isinstance(c, str) else c for c in pv.columns]
        add(tid, f"noise_x_snr_{m}", pv.round(4).reset_index().rename(columns={"noise": "Noise"}))

    # T11 correlations with bootstrap CIs ---------------------------------------------------------------------
    print("\n(bootstrapping correlation CIs - takes a few minutes)")
    rows = []
    for m in ["CSI_abs", "dCSI", "CSI_fix", "CSI_ref", "CSI_ref2_nl", "CSI_ref2"] + DCOMP + ALL_TERMS:
        if m not in N:
            continue
        r = {"Metric": m}
        for tgt, lab in [("snr", "SNR"), ("PESQ", "PESQ"), ("STOI", "STOI")]:
            if m in ["CSI_abs", "CSI_ref", "CSI_ref2_nl", "CSI_ref2"]:
                r0, lo, hi = boot_rho(N, m, tgt, C.BOOTSTRAP_B)
                r[f"ρ vs {lab} [95% CI]"] = f"{r0:.3f} [{lo:.3f}, {hi:.3f}]"
            else:
                r[f"ρ vs {lab} [95% CI]"] = f"{rho(N[m], N[tgt])[0]:.3f}"
        r["ρ vs ESTOI"] = round(rho(N[m], N.ESTOI)[0], 3)
        r["ρ vs SI-SDR"] = round(rho(N[m], N.SI_SDR)[0], 3)
        rows.append(r)
    add("T11", "correlation_overall", pd.DataFrame(rows))

    # T12 per noise -----------------------------------------------------------------------------------------------
    rows = []
    for nz, d in N.groupby("noise"):
        rows.append({"Noise": nz, "n": len(d),
                     "CSI_ref2~SNR": round(rho(d[MAIN], d.snr)[0], 3), "CSI_ref2~PESQ": round(rho(d[MAIN], d.PESQ)[0], 3),
                     "CSI_ref2~STOI": round(rho(d[MAIN], d.STOI)[0], 3), "CSI_ref~SNR": round(rho(d.CSI_ref, d.snr)[0], 3),
                     "CSI_abs~SNR": round(rho(d.CSI_abs, d.snr)[0], 3), "CSI_abs~PESQ": round(rho(d.CSI_abs, d.PESQ)[0], 3)})
    add("T12", "correlation_by_noise", pd.DataFrame(rows))

    # T13 ablation ---------------------------------------------------------------------------------------------------
    comp = ["struct", "attractor", "predict", "recur"]
    variants = [(f"{c} only", [c]) for c in comp] + [(f"without {c}", [k for k in comp if k != c]) for c in comp] \
               + [("full CSI_ref (4 components)", comp)]
    rows = []
    for lab, ks in variants:
        v = N[[f"d_{k}" for k in ks]].mean(1, skipna=True)
        rows.append({"Variant": lab, **{k: int(k in ks) for k in comp},
                     "ρ vs SNR": round(rho(v, N.snr)[0], 3), "ρ vs PESQ": round(rho(v, N.PESQ)[0], 3),
                     "ρ vs STOI": round(rho(v, N.STOI)[0], 3)})
    terms = [t for t in ALL_TERMS if t in SCALES]
    v2 = [(f"CSI_ref2: {t} only", [t]) for t in terms] + [(f"CSI_ref2: without {t}", [x for x in terms if x != t]) for t in terms] \
         + [("CSI_ref2: nonlinear terms only", [t for t in NL_TERMS if t in terms]),
            ("CSI_ref2: CRQA terms only", [t for t in CRQA_TERMS if t in terms]), ("CSI_ref2: full", terms)]
    for lab, ks in v2:
        v = ref2_score(N, SCALES, ks)
        rows.append({"Variant": lab, **{k: "" for k in comp}, "ρ vs SNR": round(rho(v, N.snr)[0], 3),
                     "ρ vs PESQ": round(rho(v, N.PESQ)[0], 3), "ρ vs STOI": round(rho(v, N.STOI)[0], 3)})
    for lab, col in [("absolute CSI (own m, τ)", "CSI_abs"), ("absolute CSI (clean m, τ)", "CSI_fix"), ("ΔCSI_abs vs clean", "dCSI")]:
        rows.append({"Variant": lab, **{k: "" for k in comp}, "ρ vs SNR": round(rho(N[col], N.snr)[0], 3),
                     "ρ vs PESQ": round(rho(N[col], N.PESQ)[0], 3), "ρ vs STOI": round(rho(N[col], N.STOI)[0], 3)})
    add("T13", "ablation", pd.DataFrame(rows))

    # T14 sensitivity (dev) -----------------------------------------------------------------------------------------------
    if C.SENS_ALL.exists():
        S = pd.read_csv(C.SENS_ALL).replace([np.inf, -np.inf], np.nan)
        parts = []
        for _, g in S.groupby(["param", "value"], sort=False):
            g = add_ref2_terms(g.copy()); g["CSI_ref2"] = ref2_score(g, fit_scales(g), ALL_TERMS); parts.append(g)
        S = pd.concat(parts, ignore_index=True)
        S = S[S.kind == "noise"].merge(df[df.kind == "noise"][["utt_id", "noise", "snr", "PESQ", "STOI"]],
                                       on=["utt_id", "noise", "snr"], how="left")
        rows = []
        for (p, v), d in S.groupby(["param", "value"], sort=False):
            rows.append({"Parameter": p, "Value": v, "n": len(d), "median τ": d.tau.median(), "median m": d.m.median(),
                         "CSI_ref2~SNR": round(rho(d.CSI_ref2, d.snr)[0], 3), "CSI_ref2~PESQ": round(rho(d.CSI_ref2, d.PESQ)[0], 3),
                         "CSI_ref~SNR": round(rho(d.CSI_ref, d.snr)[0], 3), "CSI_abs~SNR": round(rho(d.CSI_abs, d.snr)[0], 3)})
        t = pd.DataFrame(rows)
        t["_o"] = (t.Parameter != "reference").astype(int)
        add("T14", "sensitivity_dev", t.sort_values(["_o", "Parameter"]).drop(columns="_o"))
    else:
        print("\n(T14 skipped: run run_sensitivity.py first)")

    # T15 descriptive statistics -------------------------------------------------------------------------------------------
    rows = []
    for m in OURS:
        for lvl in ["utterance", "speaker"]:
            for lab, d in [("clean", Cl)] + [(f"{s:g} dB", N[N.snr == s]) for s in SN]:
                if m.startswith("CSI_ref") and lab == "clean":
                    continue
                x = d[m] if lvl == "utterance" else d.groupby("speaker")[m].mean()
                n, mu, sd, sem, ci = mean_ci(x)
                rows.append({"Metric": m, "Level": lvl, "Condition": lab, "N": n, "Mean": round(mu, 4),
                             "SD": round(sd, 4), "SEM": round(sem, 4), "95% CI": ci})
    add("T15", "descriptive_stats", pd.DataFrame(rows))

    # T16 paired Wilcoxon + Holm -------------------------------------------------------------------------------------------------
    rows = []
    for m in OURS:
        fm = N.groupby(["utt_id", "snr"])[m].mean().unstack()
        if m == "CSI_abs":
            cl = Cl.set_index("utt_id")[m]
            rows += [wilcoxon_row(fm[s], cl.reindex(fm.index), f"{s:g} dB − clean", m) for s in SN]
        rows += [wilcoxon_row(fm[SN[i]], fm[SN[i + 1]], f"{SN[i]:g} dB − {SN[i + 1]:g} dB", m) for i in range(len(SN) - 1)]
    t = pd.DataFrame(rows)
    if "p" in t:
        t["p (Holm)"] = holm(t["p"].to_numpy()); t["p"] = t["p"].map(lambda v: f"{v:.2e}"); t["p (Holm)"] = t["p (Holm)"].map(lambda v: f"{v:.2e}")
    add("T16", "paired_wilcoxon_holm", t)

    # T17 separability ----------------------------------------------------------------------------------------------------------
    rows = []
    for s in SN:
        d = N[N.snr == s]; r = {"SNR (dB)": f"{s:g}"}
        for m in ["CSI_abs"] + FEATS:
            a, b = d[m].dropna(), Cl[m].dropna()
            if len(a) and len(b):
                r[f"AUC {m}"] = round(stats.mannwhitneyu(a, b).statistic / (len(a) * len(b)), 3)
        a, b = d.CSI_abs.dropna(), Cl.CSI_abs.dropna()
        sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
        r["Cohen d (CSI_abs)"] = round((a.mean() - b.mean()) / (sp + 1e-12), 3)
        rows.append(r)
    add("T17", "separability_clean_vs_noisy", pd.DataFrame(rows))

    # T18 embedding stability --------------------------------------------------------------------------------------------------------
    rows = [{"Condition": "clean", "mean τ": round(Cl.tau.mean(), 2), "mean m": round(Cl.m.mean(), 2),
             "τ ≠ clean τ (%)": 0.0, "m ≠ clean m (%)": 0.0}]
    for s in SN:
        d = N[N.snr == s]
        rows.append({"Condition": f"{s:g} dB", "mean τ": round(d.tau.mean(), 2), "mean m": round(d.m.mean(), 2),
                     "τ ≠ clean τ (%)": round(100 * (d.tau_chg.mean() if "tau_chg" in d else (d.tau != d.tau_ref).mean()), 1),
                     "m ≠ clean m (%)": round(100 * (d.m_chg.mean() if "m_chg" in d else (d.m != d.m_ref).mean()), 1)})
    add("T18", "embedding_stability", pd.DataFrame(rows))

    # T19 gender, T20 speaker consistency ---------------------------------------------------------------------------------------------------
    rows = []
    for gnd, d in N.groupby("gender"):
        c = Cl[Cl.gender == gnd]
        rows.append({"Gender": gnd, "speakers": d.speaker.nunique(), "utterances": d.utt_id.nunique(),
                     "clean CSI_abs": round(c.CSI_abs.mean(), 4), "noisy CSI_abs": round(d.CSI_abs.mean(), 4),
                     "CSI_ref2": round(d[MAIN].mean(), 4), "PESQ": round(d.PESQ.mean(), 3),
                     "CSI_ref2~SNR": round(rho(d[MAIN], d.snr)[0], 3)})
    add("T19", "gender_level", pd.DataFrame(rows))
    rows = []
    for m in OURS:
        per = N.groupby("speaker").apply(lambda d: rho(d[m], d.snr)[0]).dropna()
        overall = np.sign(rho(N[m], N.snr)[0])
        rows.append({"Metric": m, "speakers": len(per), "mean ρ vs SNR": round(per.mean(), 3), "SD": round(per.std(), 3),
                     "min": round(per.min(), 3), "max": round(per.max(), 3),
                     "% speakers with same sign as overall": round(100 * (np.sign(per) == overall).mean(), 1)})
    add("T20", "speaker_consistency", pd.DataFrame(rows))

    # T21-T22 degradations ----------------------------------------------------------------------------------------------------------------------
    allclean = df[df.kind == "clean"].set_index("utt_id")
    for tid, grp, nm in [("T21", "codec", "channel_degradations"), ("T22", "bandwidth", "bandwidth_degradations")]:
        d = Dg[Dg.noise == grp]
        if d.empty:
            continue
        rows = [{"Condition": "clean", "n": int(allclean.loc[d.utt_id.unique()].shape[0]),
                 **{m: round(allclean.loc[d.utt_id.unique()][m].mean(), 4) for m in METRICS}}]
        for cond, x in d.groupby("cond", sort=False):
            rows.append({"Condition": cond, "n": len(x), **{m: round(x[m].mean(), 4) for m in METRICS}})
        add(tid, nm, pd.DataFrame(rows))

    # T23 complementarity matrix --------------------------------------------------------------------------------------------------------------------
    mm = [MAIN, "CSI_ref", "CSI_abs", "PESQ", "STOI", "ESTOI", "SI_SDR", "snr"]
    mat = N[mm].corr(method="spearman").round(3)
    add("T23", "metric_correlation_matrix", mat.reset_index().rename(columns={"index": "Spearman ρ"}))

    # T24 same perceived quality, different structure? ----------------------------------------------------------------------------------------------
    d = N.dropna(subset=["PESQ", MAIN]).copy()
    d["bin"] = pd.qcut(d.PESQ, 10, duplicates="drop")
    rows = []
    for b, x in d.groupby("bin", observed=True):
        grp = [g[MAIN].to_numpy() for _, g in x.groupby("noise") if len(g) >= 5]
        if len(grp) < 2:
            continue
        H, p = stats.kruskal(*grp)
        k, n = len(grp), sum(len(g) for g in grp)
        means = x.groupby("noise")[MAIN].mean()
        rows.append({"PESQ bin": f"{b.left:.2f}–{b.right:.2f}", "n": n, "noise types": k,
                     "PESQ SD in bin": round(x.PESQ.std(), 3),
                     "CSI_ref2 range of noise means": f"{means.min():.4f}–{means.max():.4f}",
                     "Kruskal H": round(H, 1), "ε²": round((H - k + 1) / (n - k), 3), "p": p})
    t = pd.DataFrame(rows)
    if len(t):
        t["p (Holm)"] = [f"{v:.2e}" for v in holm(t.p.to_numpy())]; t["p"] = t.p.map(lambda v: f"{v:.2e}")
    add("T24", "equal_PESQ_different_CSI", t)

    # T25 computational cost ------------------------------------------------------------------------------------------------------------------------------
    try:
        from audio_io import load_audio, load_noises, noise_crop, mix_snr
        from chaos_features import (segment_start, cut_segment, estimate_delay_ami, estimate_dimension_fnn,
                                    perm_entropy_nb, sampen_nb, features, warm_up, _d2_rr_fused, crqa_pair)
        from baselines import all_baselines
        warm_up(P); noises = load_noises(); nz = list(noises)[0]
        paths = T.drop_duplicates("utt_id").merge(pd.read_csv(C.MANIFEST)[["utt_id", "local_path"]], on="utt_id").local_path.head(3)
        tm = {k: [] for k in ["segment", "AMI τ", "FNN m", "PermEn", "D2 + RR (one fused pass)", "SampEn", "CRQA (CRR + LOI)", "PESQ+STOI+ESTOI+SI-SDR"]}
        for pth in paths:
            c = load_audio(pth); x = mix_snr(c, noise_crop(noises[nz], len(c), 1), 5)
            t0 = time.perf_counter(); s = cut_segment(x, segment_start(x, P), P); tm["segment"].append(time.perf_counter() - t0)
            t0 = time.perf_counter(); tau = estimate_delay_ami(s, P["AMI_MAX_DELAY"], P["AMI_BINS"]); tm["AMI τ"].append(time.perf_counter() - t0)
            t0 = time.perf_counter(); m = estimate_dimension_fnn(s, tau, P["FNN_MAX_DIM"]); tm["FNN m"].append(time.perf_counter() - t0)
            t0 = time.perf_counter(); perm_entropy_nb(s, min(m, P["PERM_CAP"]), tau); tm["PermEn"].append(time.perf_counter() - t0)
            rv = np.logspace(P["D2_LOG_RMIN"], P["D2_LOG_RMAX"], P["D2_N_R"]) ** 2
            t0 = time.perf_counter(); _d2_rr_fused(s, m, tau, rv, P["RR_THRESHOLD"]); tm["D2 + RR (one fused pass)"].append(time.perf_counter() - t0)
            t0 = time.perf_counter(); sampen_nb(s, 2, 0.2 * np.std(s)); tm["SampEn"].append(time.perf_counter() - t0)
            t0 = time.perf_counter(); crqa_pair(s, s, m, tau, P["RR_THRESHOLD"]); tm["CRQA (CRR + LOI)"].append(time.perf_counter() - t0)
            t0 = time.perf_counter(); all_baselines(c, x, C.SR); tm["PESQ+STOI+ESTOI+SI-SDR"].append(time.perf_counter() - t0)
        rows = [{"Component": k, "ms per signal": round(1000 * np.mean(v), 2)} for k, v in tm.items()]
        emb_t = sum(np.mean(tm[k]) for k in ["segment", "AMI τ", "FNN m"])
        feat_t = sum(np.mean(tm[k]) for k in ["PermEn", "D2 + RR (one fused pass)", "SampEn"])
        rows.append({"Component": "CSI_abs total (embedding + features)", "ms per signal": round(1000 * (emb_t + feat_t), 2)})
        crqa_t = np.mean(tm["CRQA (CRR + LOI)"]); K = P.get("N_SEGMENTS", 1)
        rows.append({"Component": "per segment, all CSI variants (worst case)", "ms per signal": round(1000 * (emb_t + 2 * feat_t + crqa_t), 2)})
        rows.append({"Component": f"per signal × {K} segments", "ms per signal": round(1000 * K * (emb_t + 2 * feat_t + crqa_t), 2)})
        seg_s = P["SEG_LEN"] / C.SR
        for r in rows:
            r["RTF (vs segment length)"] = round(r["ms per signal"] / 1000 / seg_s, 3)
        add("T25", "computational_cost", pd.DataFrame(rows))
    except Exception as ex:
        print(f"(T25 skipped: {ex})")

    # T26 dev vs test ------------------------------------------------------------------------------------------------------------------------------------------
    rows = []
    for sp in ["dev", "test"]:
        d = df[(df.split == sp) & (df.kind == "noise")]
        if len(d):
            rows.append({"Split": sp, "utterances": d.utt_id.nunique(), "speakers": d.speaker.nunique(),
                         "CSI_ref2~SNR": round(rho(d[MAIN], d.snr)[0], 3), "CSI_ref2~PESQ": round(rho(d[MAIN], d.PESQ)[0], 3),
                         "CSI_abs~SNR": round(rho(d.CSI_abs, d.snr)[0], 3), "PESQ~SNR": round(rho(d.PESQ, d.snr)[0], 3)})
    add("T26", "dev_vs_test", pd.DataFrame(rows))

    # T27 reproducibility --------------------------------------------------------------------------------------------------------------------------------------
    import numba, scipy, pystoi
    add("T27", "environment", pd.DataFrame([
        ("CPU", info.get("cpu", platform.processor())), ("Worker processes", str(info.get("workers", C.N_WORKERS))),
        ("OS", info.get("platform", platform.platform())), ("Python", platform.python_version()),
        ("NumPy / SciPy / Numba", f"{np.__version__} / {scipy.__version__} / {numba.__version__}"),
        ("pandas", pd.__version__), ("Seed", str(C.SEED)),
        ("Mean time per signal (s, incl. baselines)", f"{info.get('mean_sec_per_signal', float('nan')):.3f}"),
        ("Run finished", info.get("finished", "–")),
    ], columns=["Item", "Value"]))

    # T28 global SNR vs SNR inside the analysed segment ------------------------------------------------------------------------------------
    if "seg_SNR" in N:
        rows = []
        for m in [MAIN, "CSI_ref", "CSI_abs", "CRR", "LOI", "PESQ", "STOI"]:
            rows.append({"Metric": m, "ρ vs utterance SNR": round(rho(N[m], N.snr)[0], 3),
                         "ρ vs segment SNR": round(rho(N[m], N.seg_SNR)[0], 3)})
        rows.append({"Metric": "segment SNR − utterance SNR (dB)",
                     "ρ vs utterance SNR": f"mean {(N.seg_SNR - N.snr).mean():.2f}",
                     "ρ vs segment SNR": f"SD {(N.seg_SNR - N.snr).std():.2f}"})
        add("T28", "segment_vs_utterance_snr", pd.DataFrame(rows))

    # T29 within-utterance ranking: does each metric order the 5 SNRs of the SAME utterance correctly? ----------------
    def within_rho(d, m, keys=("utt_id", "noise")):
        d = d[list(keys) + [m, "snr"]].dropna().copy()
        k = list(keys)
        d["rm"] = d.groupby(k)[m].rank(); d["rs"] = d.groupby(k)["snr"].rank()
        d["rm"] -= d.groupby(k)["rm"].transform("mean"); d["rs"] -= d.groupby(k)["rs"].transform("mean")
        num = (d.rm * d.rs).groupby([d[x] for x in k]).sum()
        den = np.sqrt((d.rm ** 2).groupby([d[x] for x in k]).sum() * (d.rs ** 2).groupby([d[x] for x in k]).sum())
        return (num / den.replace(0, np.nan)).dropna()
    rows = []
    for m in [MAIN, "CSI_ref", "CSI_abs", "CRR", "LOI", "PESQ", "STOI", "ESTOI", "SI_SDR"]:
        if m not in N:
            continue
        r = within_rho(N, m)
        sgn = np.sign(rho(N[m], N.snr)[0])
        rows.append({"Metric": m, "utterance×noise groups": len(r), "mean ρ": round(r.mean(), 3),
                     "median ρ": round(r.median(), 3),
                     "% perfectly ordered": round(100 * (np.isclose(r, sgn)).mean(), 1)})
    add("T29", "within_utterance_ranking", pd.DataFrame(rows))

    # save ---------------------------------------------------------------------------------------------------------------------------------------------------------
    with pd.ExcelWriter(C.TABLE_DIR / "all_tables.xlsx") as xw:
        for name, t in TABLES.items():
            t.to_csv(C.TABLE_DIR / f"{name}.csv", index=False)
            t.to_excel(xw, sheet_name=name[:31], index=False)
            try:
                t.to_latex(C.TABLE_DIR / f"{name}.tex", index=False, escape=True, float_format="%.3f")
            except Exception:
                pass
    print(f"\nSaved {len(TABLES)} tables to {C.TABLE_DIR}")
    export_paper_set(TABLES)

if __name__ == "__main__":
    main()