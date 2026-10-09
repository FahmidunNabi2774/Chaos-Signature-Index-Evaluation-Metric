"""
Download ONLY a speaker-balanced subset of VCTK 0.92 (mic1 FLACs) without
downloading the full ~11 GB zip, using HTTP range requests (remotezip).

Place in:  E:\\Research Work\\ARR October Submission\\Codes\\download_vctk_subset.py
Install:   pip install remotezip requests soundfile pandas
Run:       python download_vctk_subset.py

Re-running is safe: finished files are skipped, so an interrupted download resumes.
"""
import json, re, time, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
from remotezip import RemoteZip

# ----------------------------------------------------------------------------- CONFIG
URL = "https://datashare.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip"
ROOT = Path(r"E:\Research Work\ARR October Submission")
OUT_DIR = ROOT / "Dataset" / "VCTK Corpus"        # audio lands here (zip folder layout kept)
SPLIT_DIR = ROOT / "Dataset" / "splits"           # manifest.csv, listing cache
N_FILES = 3000
MIC = "mic1"
SEED = 1234
DEV_SPEAKER_FRAC = 0.25      # ~25% of speakers -> dev set, rest -> held-out test
MIN_BYTES = 60_000           # skip very short utterances (FLAC size as duration proxy)
N_THREADS = 6                # parallel downloads; lower to 2-3 if the server complains
RETRIES = 4
# -------------------------------------------------------------------------------------

AUDIO_RE = re.compile(rf"wav48_silence_trimmed/(p\d{{3}})/(p\d{{3}}_\d{{3}})_{MIC}\.flac$")
_local = threading.local()


def check_range_support(url):
    r = requests.get(url, headers={"Range": "bytes=0-1"}, stream=True, timeout=60, allow_redirects=True)
    r.close()
    ok = r.status_code == 206
    print(f"[check] server status {r.status_code} -> range requests {'SUPPORTED' if ok else 'NOT supported'}")
    return ok


def get_zip():
    if not hasattr(_local, "z"):
        _local.z = RemoteZip(URL, initial_buffer_size=1 << 20)
    return _local.z


def load_listing():
    cache = SPLIT_DIR / "zip_listing.json"
    if cache.exists():
        return json.loads(cache.read_text())
    print("[list] reading the zip's index (a few MB, one-time)...")
    t = time.time()
    with RemoteZip(URL, initial_buffer_size=1 << 20) as z:
        info = [{"name": i.filename, "size": i.file_size} for i in z.infolist()]
    cache.write_text(json.dumps(info))
    print(f"[list] {len(info)} entries in {time.time() - t:.0f}s (cached to {cache.name})")
    return info


def read_speaker_info():
    names = [n for n in load_listing() if n["name"].endswith("speaker-info.txt")]
    meta = {}
    if not names:
        return meta, None
    name = names[0]["name"]
    target = OUT_DIR / "speaker-info.txt"
    if not target.exists():
        target.write_bytes(get_zip().read(name))
    for line in target.read_text(errors="ignore").splitlines()[1:]:
        t = line.split()
        if len(t) >= 3:
            sid = t[0] if t[0].startswith("p") else "p" + t[0]
            meta[sid] = {"gender": t[2], "accent": t[3] if len(t) > 3 else ""}
    return meta, name


def select(listing, meta):
    rng = np.random.RandomState(SEED)
    by = {}
    for e in listing:
        m = AUDIO_RE.search(e["name"])
        if m and e["size"] >= MIN_BYTES:
            by.setdefault(m.group(1), []).append(e)
    spks = sorted(by)
    rng.shuffle(spks)
    for s in spks:
        by[s].sort(key=lambda e: e["name"])
        rng.shuffle(by[s])
    picked, k = [], 0                                   # round-robin -> balanced across speakers
    while len(picked) < N_FILES and any(k < len(by[s]) for s in spks):
        for s in spks:
            if k < len(by[s]) and len(picked) < N_FILES:
                picked.append(by[s][k])
        k += 1
    # speaker-disjoint dev / test split, stratified by gender where known
    split = {}
    for g in sorted({meta.get(s, {}).get("gender", "?") for s in spks}):
        grp = [s for s in sorted(spks) if meta.get(s, {}).get("gender", "?") == g]
        rng.shuffle(grp)
        n_dev = int(round(DEV_SPEAKER_FRAC * len(grp)))
        for i, s in enumerate(grp):
            split[s] = "dev" if i < n_dev else "test"
    rows = []
    for e in picked:
        m = AUDIO_RE.search(e["name"])
        spk, utt = m.group(1), m.group(2)
        rows.append({"utt_id": utt, "speaker": spk,
                     "gender": meta.get(spk, {}).get("gender", "?"),
                     "accent": meta.get(spk, {}).get("accent", ""),
                     "split": split[spk], "zip_name": e["name"], "bytes": e["size"],
                     "local_path": str(OUT_DIR / e["name"][e["name"].find("wav48_silence_trimmed"):])})
    return pd.DataFrame(rows), len(spks)


def fetch(row):
    dst = Path(row["local_path"])
    if dst.exists() and dst.stat().st_size == row["bytes"]:
        return "skip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    for attempt in range(1, RETRIES + 1):
        try:
            with get_zip().open(row["zip_name"]) as src, open(tmp, "wb") as out:
                while chunk := src.read(1 << 16):          # zipfile verifies the CRC here
                    out.write(chunk)
            tmp.replace(dst)
            return "ok"
        except Exception as ex:
            if hasattr(_local, "z"):
                del _local.z                                 # fresh connection on retry
            if attempt == RETRIES:
                return f"FAIL {ex}"
            time.sleep(2 ** attempt)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    if not check_range_support(URL):
        raise SystemExit("Server does not allow partial downloads. Fallback: download the full zip "
                         "once and extract the subset locally (ask for the extract-only script).")
    listing = load_listing()
    meta, _ = read_speaker_info()
    man, n_spk = select(listing, meta)
    man.to_csv(SPLIT_DIR / "manifest.csv", index=False)
    for s in ["dev", "test"]:
        man[man.split == s].to_csv(SPLIT_DIR / f"{s}.csv", index=False)
    print(f"[select] {len(man)} files from {man.speaker.nunique()} of {n_spk} speakers | "
          f"dev {int((man.split == 'dev').sum())} / test {int((man.split == 'test').sum())} | "
          f"~{man.bytes.sum() / 1e6:.0f} MB to fetch")

    t, done, fails = time.time(), 0, []
    with ThreadPoolExecutor(N_THREADS) as ex:
        futs = {ex.submit(fetch, r): r for r in man.to_dict("records")}
        for f in as_completed(futs):
            res = f.result(); done += 1
            if res.startswith("FAIL"):
                fails.append((futs[f]["utt_id"], res))
            if done % 100 == 0 or done == len(man):
                print(f"  {done}/{len(man)}  ({time.time() - t:.0f}s, {len(fails)} failed)")
    if fails:
        pd.DataFrame(fails, columns=["utt_id", "error"]).to_csv(SPLIT_DIR / "failed.csv", index=False)
        print(f"[warn] {len(fails)} files failed -> failed.csv. Just run the script again to retry them.")
    else:
        print(f"[done] all {len(man)} files in {OUT_DIR}")


if __name__ == "__main__":
    main()
