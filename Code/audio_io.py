"""Audio loading, noise preparation, SNR mixing and channel / bandwidth degradations."""
import math, zlib
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal as sps
import config as C


def load_audio(path, sr=C.SR):
    x, fs = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(1)
    if fs != sr:
        g = math.gcd(int(fs), sr)
        x = sps.resample_poly(x, sr // g, int(fs) // g)
    return x.astype(np.float64)


def load_manifest():
    if not C.MANIFEST.exists():
        raise SystemExit(f"Manifest not found: {C.MANIFEST}\nRun download_vctk_subset.py first.")
    man = pd.read_csv(C.MANIFEST)
    man = man[[Path(p).exists() for p in man["local_path"]]].reset_index(drop=True)
    man["file_idx"] = np.arange(len(man))
    if C.MAX_FILES:
        man = man.head(C.MAX_FILES)
    return man


# ----------------------------------------------------------------------------- noises
def noise_name(path):
    nm = Path(path).name.split("_")[0]
    return C.NOISE_NAME_FIX.get(nm, nm)


def ensure_noise_cache():
    """Convert every noise .wav to 16 kHz float32 .npy once (fast, memory-mapped later)."""
    C.NOISE_CACHE.mkdir(parents=True, exist_ok=True)
    wavs = sorted(C.NOISE_DIR.glob("*.wav"))
    if not wavs:
        raise SystemExit(f"No .wav noise files in {C.NOISE_DIR}")
    out = {}
    for w in wavs:
        npy = C.NOISE_CACHE / f"{noise_name(w)}.npy"
        if not npy.exists():
            np.save(npy, load_audio(w).astype(np.float32))
        out[noise_name(w)] = npy
    return dict(sorted(out.items()))


def load_noises():
    return {p.stem: np.load(p, mmap_mode="r") for p in sorted(C.NOISE_CACHE.glob("*.npy"))}


def seed_for(*parts):
    return (zlib.crc32("|".join(map(str, parts)).encode()) + C.SEED) % (2 ** 32)


def noise_crop(noise, n, seed):
    """One random crop per (utterance, noise type); reused across all SNRs."""
    rng = np.random.RandomState(seed)
    if len(noise) <= n + 1:
        reps = int(np.ceil((n + 2) / len(noise)))
        noise = np.tile(np.asarray(noise), reps)
    s = rng.randint(0, len(noise) - n)
    return np.array(noise[s:s + n], dtype=np.float64)


def mix_snr(clean, noise_seg, snr_db):
    ps = np.mean(clean ** 2); pn = np.mean(noise_seg ** 2) + 1e-20
    return clean + noise_seg * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))


# ----------------------------------------------------------------------------- degradations
_TEL = sps.butter(6, [300, 3400], "bandpass", fs=C.SR, output="sos")


def _pcm8(x, s):
    xm = np.max(np.abs(x)) + 1e-9
    return np.round(x / xm * 127) / 127 * xm


def _mulaw(x, s, mu=255.0):
    xm = np.max(np.abs(x)) + 1e-9; y = x / xm
    c = np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu)
    q = np.round(c * 127) / 127
    return np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu * xm


def _tel(x, s):
    return sps.sosfiltfilt(_TEL, x)


def _loss(x, s, p, pkt=320):            # 20 ms packets, repeat-previous concealment
    rng = np.random.RandomState(s); y = x.copy()
    for i in range(1, len(x) // pkt):
        if rng.rand() < p:
            y[i * pkt:(i + 1) * pkt] = y[(i - 1) * pkt:i * pkt]
    return y


def _lp(fc):
    sos = sps.butter(8, fc, "lowpass", fs=C.SR, output="sos")
    return lambda x, s: sps.sosfiltfilt(sos, x)


def _nb(x, s):
    return sps.resample_poly(sps.resample_poly(x, 1, 2), 2, 1)[:len(x)]


DEGRADATIONS = {   # name: (table group, function(x, seed))
    "PCM-8 quantisation": ("codec", _pcm8),
    "mu-law 8-bit": ("codec", _mulaw),
    "Telephone band 300-3400 Hz": ("codec", _tel),
    "Packet loss 3%": ("codec", lambda x, s: _loss(x, s, 0.03)),
    "Packet loss 5%": ("codec", lambda x, s: _loss(x, s, 0.05)),
    "Telephone + loss 3%": ("codec", lambda x, s: _loss(_tel(x, s), s, 0.03)),
    "Low-pass 1 kHz": ("bandwidth", _lp(1000)),
    "Low-pass 2 kHz": ("bandwidth", _lp(2000)),
    "Low-pass 4 kHz": ("bandwidth", _lp(4000)),
    "Low-pass 6 kHz": ("bandwidth", _lp(6000)),
    "Narrowband (8 kHz resample)": ("bandwidth", _nb),
}
