# CSI evaluation on VCTK — run order

All commands run from this `Codes` folder with the `.venv` active.

| Step | Command | What it does | Rough time |
|---|---|---|---|
| 0 | `pip install -r requirements.txt` | libraries | minutes |
| 1 | `python download_vctk_subset.py` | 3000 VCTK mic1 files + dev/test split | depends on internet |
| 2 | copy your 8 `*_noise_5min.wav` into `Dataset\Noises` | | |
| 3 | `python quick_test.py` | checks setup, compares with original Colab code, estimates runtime | 2–3 min |
| 4 | `python run_experiment.py` | main run, all files (resumable) | hours (see step 3) |
| 5 | `python run_sensitivity.py` | parameter sensitivity, dev speakers only | ~30–60 min |
| 6 | `python make_tables.py` | 27 tables -> `Results\tables` (csv, tex, xlsx) | ~5–10 min |

Pilot first: set `MAX_FILES = 50` in `config.py`, run steps 4 and 6, show your senior,
then set it back to `None` and run step 4 again (finished files are skipped).

Files
- `config.py` — every path / parameter / seed (only file you should need to edit)
- `chaos_features.py` — fast AMI, FNN, PermEn, SampEn, D2, RR (numba)
- `csi.py` — original CSI formula (`CSI_abs`) and reference-aware `CSI_ref`
- `baselines.py` — PESQ, STOI, ESTOI, SI-SDR
- `audio_io.py` — loading, noise mixing, codec/bandwidth degradations
- `pipeline.py` — evaluates one utterance under every condition
- `BWE_CSI_Scoring_Colab.ipynb` — scores the bandwidth extension outputs from Google Drive (results in `Results/BWE`)
