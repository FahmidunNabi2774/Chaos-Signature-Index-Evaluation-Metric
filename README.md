# Chaos-Aware Speech Quality Evaluation Metric
**CSI (Chaos Signature Index)** is a designed evaluation metric that captures nonlinear/chaotic dynamics in speech signals — dimensions that conventional metrics (PESQ, STOI, NISQA) do not capture. For this analysis, the phase space reconstruction of 1D speech signal was done with optimal manifold and time delay with False Nearest Neighbors (FNN) and (Average Mutual Information) AMI algorithms implementing Taken's Theorem. 
## Metric
CSI combines four nonlinear dynamics features:
- Permutation Entropy (PermEn)
- Correlation Dimension (D2)
- Sample Entropy (SampEn) &
- Recurrence Rate (RQA)
All features normalized so to understand the variation in deterministic chaos structure
## Dataset & Experiment
- **Base data:** 50 LibriSpeech `test-clean` utterances (longest files by duration)
- **Noise injection:** 10 chaotic noise systems — Logistic, Skew Tent, Hénon, Bernoulli, Ikeda, Lorenz, Rössler, Chen, Mackey-Glass, Duffing
- **SNR levels:** -10, -5, 0, 5, 10 dB
- Full grid: every utterance × noise type × SNR level processed and scored
### Absolute Topological Mapping
Evaluating metric behavior at maximum degradation (-10 dB SNR) exposes the limitations of linear acoustic scoring.

![PESQ vs CSI at -10 dB SNR](Results/final_result.png)

* **The PESQ Blind Spot:** The industry-standard metric grades heavily corrupted Bernoulli noise at 4.41, nearly identical to the 4.64 clean speech baseline. Linear algorithms cannot detect discrete binary jumps.
* **CSI Gradient Separation:** The Chaos Signature Index maps structural corruption accurately. It distributes the continuous chaotic systems along a distinct numerical gradient, ranging from 0.165 to 0.344.
* **Anomaly Rejection:** Natural speech established a stable baseline at 0.360. Enforcing a biological constraint penalty on extreme permutation entropy successfully suppressed false recurrence clusters. This forced the impossible phase-space geometry of the Bernoulli noise out to 0.461, preventing a false positive.

## Bandwidth Extension (BWE) Results
CSI was also used to score three 4 kHz to 16 kHz bandwidth extension systems, AP-BWE, CIS-BWE and UDSS-BWE, on VCTK and MLS French. `CSI_ref2` is the reference-aware score defined in [`Code/csi.py`](Code/csi.py): it averages six feature changes against the clean original, each divided by a fixed development-set scale. Values are mean ± 95% confidence interval.

| Dataset | System | N | CSI_abs | CSI_ref2 ↓ | PESQ ↑ | STOI ↑ | ESTOI ↑ | SI-SDR (dB) ↑ |
|---|---|---|---|---|---|---|---|---|
| VCTK | Original | 2937 | 0.2797 ± 0.0011 | – | – | – | – | – |
| VCTK | AP-BWE | 2937 | 0.2844 ± 0.0010 | **0.1812 ± 0.0061** | 2.70 | 0.947 | 0.895 | 13.35 |
| VCTK | CIS-BWE | 2937 | 0.2868 ± 0.0010 | 0.2182 ± 0.0077 | 2.69 | 0.949 | 0.899 | 13.14 |
| VCTK | UDSS-BWE | 2937 | 0.2866 ± 0.0010 | 0.2237 ± 0.0071 | 2.49 | 0.940 | 0.881 | 12.74 |
| VCTK | Unprocessed (4 kHz input) | 1471 | 0.3029 ± 0.0017 | 0.4432 ± 0.0236 | 3.09 | 0.901 | 0.769 | 14.59 |
| MLS French | Original | 2426 | 0.2664 ± 0.0009 | – | – | – | – | – |
| MLS French | AP-BWE | 2426 | 0.2770 ± 0.0008 | **0.3064 ± 0.0147** | 2.65 | 0.928 | 0.872 | 13.07 |
| MLS French | CIS-BWE | 2426 | 0.2679 ± 0.0008 | 0.4669 ± 0.0137 | 1.92 | 0.910 | 0.836 | 9.47 |

* **Unprocessed row:** it covers 1,471 utterances because 1,466 of the 2,937 input files contained a different sentence and were left out. On the 1,471 shared utterances, `CSI_ref2`, STOI and ESTOI favour all three systems over the input, whereas PESQ and SI-SDR favour the input.
* **UDSS-BWE on MLS French:** its files come from a different set of recordings with no matching originals, so only `CSI_abs` is available (0.2775 ± 0.0008, N = 2416). It is not comparable with the MLS French rows above.

To rerun the scoring, open [`Code/BWE_CSI_Scoring_Colab.ipynb`](Code/BWE_CSI_Scoring_Colab.ipynb) in Google Colab. It needs access to the system output audio, which is not in this repository.

Files in [`Results/BWE`](Results/BWE):
- `comparison_table_96cace56.csv` / `.xlsx`: summary tables; the workbook adds the comparison on shared utterances
- `scores_96cace56.csv.gz`: scores for every file (`pandas.read_csv` opens it directly)
- `failed_files_96cace56.csv`: the files left out, with the reason
- `csi_ref2_dev_scales.json`: the scales used for `CSI_ref2`
