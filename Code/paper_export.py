"""Curated paper set: main + appendix tables with captions -> Results/tables/paper/"""
import pandas as pd
import config as C

PAPER_SET = [
    ("T05_snr_wise", "Main", "Mean scores of the proposed CSI variants and reference metrics at each SNR level. A valid degradation measure should change monotonically with SNR."),
    ("T11_correlation_overall", "Main", "Spearman correlation of each CSI variant and its components with SNR and established metrics. Brackets: 95% confidence intervals from an utterance-level cluster bootstrap."),
    ("T29_within_utterance_ranking", "Main", "Within-utterance ranking: how well each metric orders the five SNR versions of the same utterance (Spearman, mean and share of perfectly ordered cases)."),
    ("T16_paired_wilcoxon_holm", "Main", "Paired Wilcoxon signed-rank tests between adjacent SNR levels (and clean vs. noisy for CSI_abs), with rank-biserial effect sizes and Holm correction."),
    ("T18_embedding_stability", "Main", "Stability of the phase-space embedding under noise: share of signals whose estimated delay or dimension differs from the clean reference. Motivates the shared clean embedding."),
    ("T23_metric_correlation_matrix", "Main", "Spearman correlation matrix between CSI variants, established metrics and SNR."),
    ("T32_equal_PESQ_with_controls", "Main", "Matched-quality analysis: within narrow PESQ bins, Kruskal-Wallis tests across noise types, before and after removing variance explained by SI-SDR, with STOI, ESTOI and SI-SDR as controls (Holm-corrected)."),
    ("T30b_equal_SISDR_summary", "Main", "Matched-fidelity analysis: within narrow SI-SDR bins, whether each metric differs across noise types (Kruskal-Wallis, Holm-corrected)."),
    ("T24b_equal_PESQ_summary", "Main", "Matched-quality analysis: within narrow PESQ bins, whether each CSI variant differs across noise types (Kruskal-Wallis, Holm-corrected)."),
    ("T24_equal_PESQ_different_CSI", "Main", "Matched-quality analysis: within narrow PESQ bins, whether CSI differs across noise types (Kruskal-Wallis, Holm-corrected)."),
    ("T13_ablation", "Main", "Ablation of CSI components and terms: each term alone, leave-one-out, nonlinear-only, CRQA-only and full score, plus absolute CSI variants."),
    ("T01_dataset_protocol", "Appendix", "Dataset and experimental protocol."),
    ("T02_metric_definitions", "Appendix", "Definitions and parameters of all features and metrics."),
    ("T03_noise_inventory", "Appendix", "Acoustic characteristics of the eight noise types."),
    ("T04_overall_summary", "Appendix", "Overall mean and SD of all metrics for clean, noisy and degraded speech."),
    ("T06_noise_type_wise", "Appendix", "Mean scores per noise type, averaged over SNR levels."),
    ("T07_noise_x_snr_CSI_abs", "Appendix", "Absolute CSI for every noise type and SNR level."),
    ("T08_noise_x_snr_CSI_ref2", "Appendix", "Reference-aware CSI for every noise type and SNR level."),
    ("T08_noise_x_snr_CSI_ref", "Appendix", "Reference-aware CSI for every noise type and SNR level."),
    ("T09_noise_x_snr_PESQ", "Appendix", "PESQ for every noise type and SNR level."),
    ("T10_noise_x_snr_STOI", "Appendix", "STOI for every noise type and SNR level."),
    ("T12_correlation_by_noise", "Appendix", "Spearman correlations computed separately for each noise type."),
    ("T15_descriptive_stats", "Appendix", "Descriptive statistics (mean, SD, SEM, 95% CI) at utterance and speaker level."),
    ("T17_separability_clean_vs_noisy", "Appendix", "Separability of clean and noisy speech per SNR (AUC, Cohen's d)."),
    ("T19_gender_level", "Appendix", "Results by speaker gender."),
    ("T20_speaker_consistency", "Appendix", "Consistency of the SNR relationship across individual speakers."),
    ("T21_channel_degradations", "Appendix", "Scores under codec, telephone-band and packet-loss degradations."),
    ("T22_bandwidth_degradations", "Appendix", "Scores under low-pass and narrowband degradations."),
    ("T28_segment_vs_utterance_snr", "Appendix", "Correlation with utterance-level vs. analysed-segment SNR."),
    ("T14_sensitivity_dev", "Appendix", "One-at-a-time parameter sensitivity on development speakers."),
    ("T31_dev_ablation_structure_terms", "Appendix", "Development-set ablation of the nonlinear structure terms."),
    ("T26_dev_vs_test", "Appendix", "Development vs. held-out test results."),
    ("T25_computational_cost", "Appendix", "Computational cost per signal and real-time factor."),
    ("T27_environment", "Appendix", "Software, hardware and random seed for reproducibility."),
]

_TEX_MAP = [("ε²", r"$\varepsilon^2$"), ("ε", r"$\varepsilon$"), ("ρ", r"$\rho$"), ("τ", r"$\tau$"),
            ("σ", r"$\sigma$"), ("Δ", r"$\Delta$"), ("±", r"$\pm$"), ("≠", r"$\neq$"), ("×", r"$\times$"),
            ("≤", r"$\leq$"), ("²", r"$^2$"), ("−", "-"), ("–", "--"), ("·", r"$\cdot$")]


def _esc(t):
    for a, b in [("%", r"\%"), ("_", r"\_"), ("&", r"\&"), ("#", r"\#")]:
        t = t.replace(a, b)
    return t


def _tex(df, caption, label):
    try:
        body = df.to_latex(index=False, escape=True, float_format="%.3f", na_rep="--")
    except Exception:
        return ""
    for a, b in _TEX_MAP:
        body = body.replace(a, b)
    env = "table*" if df.shape[1] > 5 else "table"
    width = r"\textwidth" if env == "table*" else r"\columnwidth"
    return (f"\\begin{{{env}}}[t]\n\\centering\\small\n\\resizebox{{{width}}}{{!}}{{%\n{body}}}\n"
            f"\\caption{{{_esc(caption)}}}\n\\label{{{label}}}\n\\end{{{env}}}\n")


def export_paper_set(tables):
    out = C.TABLE_DIR / "paper"
    out.mkdir(parents=True, exist_ok=True)
    index, tex = [], ["% Preamble needs: \\usepackage{booktabs} \\usepackage{graphicx}", ""]
    k = {"Main": 0, "Appendix": 0}
    with pd.ExcelWriter(out / "paper_tables.xlsx") as xw:
        pd.DataFrame().to_excel(xw, sheet_name="Index")
        for key, section, caption in PAPER_SET:
            t = tables.get(key)
            if t is None or t.empty:
                continue                      # tables your version doesn't produce are skipped
            k[section] += 1
            num = f"{k[section]}" if section == "Main" else f"A{k[section]}"
            t.to_excel(xw, sheet_name=f"Table {num}", index=False)
            index.append({"Table": num, "Section": section, "Source": key, "Caption": caption})
            tex.append(_tex(t, caption, f"tab:{key.lower()}"))
        pd.DataFrame(index).to_excel(xw, sheet_name="Index", index=False)
    (out / "paper_tables.tex").write_text("\n".join(tex), encoding="utf-8")
    print(f"Paper set: {k['Main']} main + {k['Appendix']} appendix tables -> {out}")