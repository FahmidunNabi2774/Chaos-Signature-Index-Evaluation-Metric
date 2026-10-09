"""
Parameter sensitivity on the DEV split only (held-out test speakers are never touched).
Run after run_experiment.py:   python run_sensitivity.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import time, traceback
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
import config as C
import pipeline
from audio_io import load_manifest, ensure_noise_cache
from chaos_features import warm_up


def configs():
    yield "reference", "-", dict(C.PARAMS)
    for p, vals in C.SENS_GRID.items():
        for v in vals:
            P = dict(C.PARAMS); P[p] = v
            yield p, str(v), P


def run_one(rec, P, param, value):
    rows = pipeline.evaluate_file(rec, P, with_baselines=False, do_degr=False)
    for r in rows:
        r["param"], r["value"] = param, value
    return rows


def main():
    C.make_dirs()
    ensure_noise_cache()
    man = load_manifest()
    dev = man[man["split"] == "dev"].head(C.SENS_FILES).to_dict("records")
    jobs = []
    for param, value, P in configs():
        out_dir = C.SENS_DIR / f"{param}={value}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for rec in dev:
            if not (out_dir / f"{rec['utt_id']}.csv").exists():
                jobs.append((rec, P, param, value, out_dir))
    print(f"Sensitivity: {len(dev)} dev files, {sum(1 for _ in configs())} configs, {len(jobs)} jobs to run")
    if jobs:
        warm_up(C.PARAMS)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=C.N_WORKERS, initializer=pipeline.init_worker,
                                 mp_context=mp.get_context("spawn")) as ex:
            futs = {ex.submit(run_one, j[0], j[1], j[2], j[3]): j for j in jobs}
            for i, f in enumerate(as_completed(futs), 1):
                rec, _, _, _, out_dir = futs[f]
                try:
                    pd.DataFrame(f.result()).to_csv(out_dir / f"{rec['utt_id']}.csv", index=False)
                except Exception:
                    print("ERROR", rec["utt_id"], traceback.format_exc(limit=1))
                if i % 20 == 0 or i == len(jobs):
                    el = time.time() - t0
                    print(f"  {i}/{len(jobs)} | ETA {el / i * (len(jobs) - i) / 60:.1f} min", flush=True)
    files = list(C.SENS_DIR.glob("*/*.csv"))
    pd.concat((pd.read_csv(f) for f in files), ignore_index=True).to_csv(C.SENS_ALL, index=False)
    print(f"Merged -> {C.SENS_ALL}")


if __name__ == "__main__":
    main()
