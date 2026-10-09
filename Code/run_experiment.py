"""
Main experiment. Run from the Codes folder:   python run_experiment.py
Safe to stop (Ctrl+C) and restart: finished utterances are skipped.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, time, platform, traceback
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
import config as C
import pipeline
from audio_io import load_manifest, ensure_noise_cache
from chaos_features import warm_up


def main():
    C.make_dirs()
    man = load_manifest()
    noises = ensure_noise_cache()
    done = {p.stem for p in C.PER_FILE_DIR.glob("*.csv")}
    todo = [r for r in man.to_dict("records") if r["utt_id"] not in done]
    n_cond = 1 + len(noises) * len(C.SNRS)
    print(f"Files: {len(man)} total, {len(done)} done, {len(todo)} to run | noises: {list(noises)}")
    print(f"Conditions per file: {n_cond} (+{len(pipeline.DEGRADATIONS)} degradations for the first "
          f"{C.DEGR_MAX_FILES} files) | workers: {C.N_WORKERS}")
    if not todo:
        print("Nothing to do.")
    else:
        print("Compiling numba kernels (first time only)...")
        warm_up(C.PARAMS)
        t0, errors = time.time(), []
        with ProcessPoolExecutor(max_workers=C.N_WORKERS, initializer=pipeline.init_worker,
                                 mp_context=mp.get_context("spawn")) as ex:
            futs = {ex.submit(pipeline.evaluate_file, r): r for r in todo}
            for i, f in enumerate(as_completed(futs), 1):
                rec = futs[f]
                try:
                    pd.DataFrame(f.result()).to_csv(C.PER_FILE_DIR / f"{rec['utt_id']}.csv", index=False)
                except Exception:
                    errors.append({"utt_id": rec["utt_id"], "error": traceback.format_exc(limit=2)})
                el = time.time() - t0
                if i % 10 == 0 or i == len(todo):
                    eta = el / i * (len(todo) - i)
                    print(f"  {i}/{len(todo)} files | {el / 60:.1f} min elapsed | ETA {eta / 3600:.2f} h "
                          f"| {len(errors)} errors", flush=True)
        if errors:
            pd.DataFrame(errors).to_csv(C.RESULTS / "raw" / "errors.csv", index=False)
            print(f"{len(errors)} files failed -> Results/raw/errors.csv (re-run to retry)")
    df = pipeline.merge_per_file(C.PER_FILE_DIR, C.RESULTS_ALL)
    info = {"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": len(df), "files": int(df.utt_id.nunique()),
            "workers": C.N_WORKERS, "cpu": platform.processor(), "platform": platform.platform(),
            "python": platform.python_version(), "seed": C.SEED, "params": C.PARAMS,
            "mean_sec_per_signal": float(df["t_sec"].mean()) if "t_sec" in df else None}
    C.RUN_INFO.write_text(json.dumps(info, indent=2))
    print(f"Merged {len(df)} rows -> {C.RESULTS_ALL}")


if __name__ == "__main__":
    main()
