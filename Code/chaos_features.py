"""
Fast (numba) re-implementations of the original Colab helpers:
get_segment, estimate_delay_ami, estimate_dimension_fnn, perm_entropy,
nolds.corr_dim, nolds.sampen and recurrence_rate.

Behaviour matches the originals (quick_test.py checks this), with two deliberate changes:
  * D2 uses an ordinary least-squares fit (nolds defaults to RANSAC, which is random).
  * RR uses all state pairs by default instead of a random 600-point subsample
    (same quantity, no sampling noise, reproducible). Set RR_SUBSAMPLE=600 for the original.
"""
import numpy as np
from numba import njit
from scipy.spatial import cKDTree


# ----------------------------------------------------------------------------- segment
def segment_starts(x, P):
    """Start indices of the analysis segments (chosen on the CLEAN signal, reused for degraded ones)."""
    L, K, n = P["SEG_LEN"], max(1, P.get("N_SEGMENTS", 1)), len(x)
    if n <= L:
        return [0]
    if P["SEG_MODE"] == "energy":                  # greedy: K highest-energy, non-overlapping windows
        e = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
        w = e[L:] - e[:-L]
        starts = []
        for _ in range(K):
            s = int(np.argmax(w))
            if not np.isfinite(w[s]):
                break
            starts.append(s)
            w[max(0, s - L + 1):min(len(w), s + L)] = -np.inf
        return sorted(starts)
    if K == 1:
        return [min(max(0, n // 2 - L // 2), n - L)]
    return sorted({int(v) for v in np.linspace(0, n - L, K + 2)[1:-1]})


def segment_start(x, P):
    return segment_starts(x, P)[0]


def cut_segment(x, start, P, scale=None):
    """scale=None: divide by the signal's own std (original). scale=value: divide by that (used for CRQA)."""
    y = x / ((np.std(x) if scale is None else scale) + 1e-9)
    return np.ascontiguousarray(y[start:start + P["SEG_LEN"]], dtype=np.float64)


# ----------------------------------------------------------------------------- AMI delay
@njit(cache=True)
def _ami_curve(x, max_delay, bins):
    n = x.shape[0]
    out = np.full(max_delay, np.nan)
    for tau in range(1, max_delay + 1):
        L = n - tau
        if L < 2:
            break
        xmin = x[0]; xmax = x[0]; ymin = x[tau]; ymax = x[tau]
        for i in range(L):
            a = x[i]; b = x[i + tau]
            if a < xmin: xmin = a
            if a > xmax: xmax = a
            if b < ymin: ymin = b
            if b > ymax: ymax = b
        sx = bins / (xmax - xmin) if xmax > xmin else 0.0
        sy = bins / (ymax - ymin) if ymax > ymin else 0.0
        H = np.zeros((bins, bins))
        for i in range(L):
            ix = int((x[i] - xmin) * sx); iy = int((x[i + tau] - ymin) * sy)
            if ix >= bins: ix = bins - 1
            if iy >= bins: iy = bins - 1
            H[ix, iy] += 1.0
        px = np.zeros(bins); py = np.zeros(bins)
        for a in range(bins):
            for b in range(bins):
                px[a] += H[a, b]; py[b] += H[a, b]
        mi = 0.0
        for a in range(bins):
            for b in range(bins):
                if H[a, b] > 0:
                    p = H[a, b] / L
                    mi += p * np.log2(p / ((px[a] / L) * (py[b] / L)))
        out[tau - 1] = mi
    return out


def estimate_delay_ami(x, max_delay=50, bins=32):
    ami = _ami_curve(x, max_delay, bins)
    for i in range(1, len(ami) - 1):
        if ami[i - 1] > ami[i] and ami[i] < ami[i + 1]:
            return i + 1
    return int(np.nanargmin(ami)) + 1


# ----------------------------------------------------------------------------- FNN dimension
def estimate_dimension_fnn(x, delay, max_dim=8, r_tol=15.0, a_tol=2.0, theiler=0):
    r_a = np.std(x)
    n = len(x)
    for m in range(1, max_dim + 1):
        n_pts = n - m * delay
        if n_pts < 100:
            break
        idx = np.arange(n_pts)[:, None] + delay * np.arange(m)[None, :]
        E = x[idx]
        tree = cKDTree(E)
        rows = np.arange(n_pts)
        if theiler <= 0:
            d, nn = tree.query(E, k=2)
            d, nn = d[:, 1], nn[:, 1]
        else:
            k = min(n_pts, 2 * theiler + 2)
            d, nn = tree.query(E, k=k)
            ok = np.abs(nn - rows[:, None]) > theiler
            first = np.where(ok.any(1), ok.argmax(1), k - 1)
            d, nn = d[rows, first], nn[rows, first]
        nxt = np.abs(x[rows + m * delay] - x[nn + m * delay])
        false = (nxt / (d + 1e-10) > r_tol) | (np.sqrt(d ** 2 + nxt ** 2) / r_a > a_tol)
        if false.mean() < 0.05 or m == max_dim:
            return m
    return max_dim


def estimate_embedding(seg, P):
    tau = estimate_delay_ami(seg, P["AMI_MAX_DELAY"], P["AMI_BINS"])
    m = estimate_dimension_fnn(seg, tau, P["FNN_MAX_DIM"], P["FNN_RTOL"], P["FNN_ATOL"], P["FNN_THEILER"])
    return int(tau), int(m)


# ----------------------------------------------------------------------------- features
@njit(cache=True)
def perm_entropy_nb(x, order, delay):
    if order < 2:
        return np.nan
    n = x.shape[0] - delay * (order - 1)
    if n < 1:
        return np.nan
    nfact = 1
    for k in range(2, order + 1):
        nfact *= k
    cnt = np.zeros(nfact)
    for i in range(n):
        code = 0
        for a in range(order):
            rank = 0
            for b in range(a + 1, order):
                if x[i + b * delay] < x[i + a * delay]:
                    rank += 1
            code = code * (order - a) + rank
        cnt[code] += 1.0
    h = 0.0
    for k in range(nfact):
        if cnt[k] > 0:
            p = cnt[k] / n
            h -= p * np.log(p)
    return h / np.log(nfact)


@njit(cache=True)
def sampen_nb(x, m, r):
    nt = x.shape[0] - m                      # same template count as nolds
    B = 0.0; A = 0.0
    for i in range(nt - 1):
        for j in range(i + 1, nt):
            d = 0.0
            for k in range(m):
                t = abs(x[i + k] - x[j + k])
                if t > d:
                    d = t
            if d < r:
                B += 1.0
                if abs(x[i + m] - x[j + m]) < r:
                    A += 1.0
    if A > 0 and B > 0:
        return -np.log(A / B)
    return np.inf


@njit(cache=True)
def _corr_counts(x, m, lag, r2):
    n = x.shape[0] - (m - 1) * lag
    nr = r2.shape[0]
    first = np.zeros(nr + 1)
    for i in range(n):
        for j in range(i + 1, n):
            d2 = 0.0
            for k in range(m):
                t = x[i + k * lag] - x[j + k * lag]
                d2 += t * t
            first[np.searchsorted(r2, d2)] += 2.0     # first radius with r^2 >= d^2  (d <= r)
    first[0] += n                                     # self-pairs, as in nolds
    cnt = np.cumsum(first)[:nr]
    return cnt, n


def corr_dim(x, m, lag, P):
    rvals = np.logspace(P["D2_LOG_RMIN"], P["D2_LOG_RMAX"], P["D2_N_R"])
    cnt, n = _corr_counts(x, m, lag, rvals ** 2)
    if n < 3:
        return np.nan
    cs = cnt / (n * (n - 1))
    ok = cs > 0
    if ok.sum() < 2:
        return np.nan
    return float(np.polyfit(np.log(rvals[ok]), np.log(cs[ok]), 1)[0])


@njit(cache=True)
def _rr(x, m, lag, thr, idx):
    c = 0.0; tot = 0.0
    k = idx.shape[0]
    for a in range(k):
        i = idx[a]
        for b in range(a + 1, k):
            j = idx[b]
            d = 0.0
            for q in range(m):
                t = abs(x[i + q * lag] - x[j + q * lag])
                if t > d:
                    d = t
            tot += 1.0
            if d < thr:
                c += 1.0
    return c / tot if tot > 0 else 0.0


def recurrence_rate(x, m, lag, P, seed=0):
    M = len(x) - (m - 1) * lag
    if M < 2:
        return np.nan
    sub = P["RR_SUBSAMPLE"]
    if sub and M > sub:
        idx = np.random.default_rng(seed).choice(M, size=sub, replace=False).astype(np.int64)
    else:
        idx = np.arange(M, dtype=np.int64)
    return _rr(x, m, lag, P["RR_THRESHOLD"], idx)


@njit(cache=True)
def _d2_rr_fused(x, m, lag, r2, thr):
    """One pass over all point pairs: correlation-sum counts (Euclidean, <=) and RR (Chebyshev, <)."""
    n = x.shape[0] - (m - 1) * lag
    nr = r2.shape[0]
    first = np.zeros(nr + 1)
    rc = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            d2 = 0.0; dc = 0.0
            for k in range(m):
                t = x[i + k * lag] - x[j + k * lag]
                d2 += t * t
                if abs(t) > dc:
                    dc = abs(t)
            first[np.searchsorted(r2, d2)] += 2.0
            if dc < thr:
                rc += 1.0
    first[0] += n
    npairs = n * (n - 1) / 2.0
    return np.cumsum(first)[:nr], n, (rc / npairs if npairs > 0 else np.nan)


def _d2_from_counts(cnt, n, P):
    rvals = np.logspace(P["D2_LOG_RMIN"], P["D2_LOG_RMAX"], P["D2_N_R"])
    if n < 3:
        return np.nan
    cs = cnt / (n * (n - 1)); ok = cs > 0
    if ok.sum() < 2:
        return np.nan
    return float(np.polyfit(np.log(rvals[ok]), np.log(cs[ok]), 1)[0])


def features(seg, tau, m, P, seed=0):
    """The four raw CSI ingredients for one segment and one (tau, m) embedding."""
    out = {}
    try:
        out["PermEn"] = float(perm_entropy_nb(seg, min(m, P["PERM_CAP"]), tau))
    except Exception:
        out["PermEn"] = np.nan
    fused = not P["RR_SUBSAMPLE"]
    try:
        if fused:
            rv = np.logspace(P["D2_LOG_RMIN"], P["D2_LOG_RMAX"], P["D2_N_R"])
            cnt, n, rr = _d2_rr_fused(seg, m, tau, rv ** 2, P["RR_THRESHOLD"])
            out["D2"], out["RR"] = _d2_from_counts(cnt, n, P), float(rr)
        else:
            out["D2"] = corr_dim(seg, m, tau, P)
    except Exception:
        out["D2"] = np.nan; out["RR"] = np.nan
    try:
        out["SampEn"] = float(sampen_nb(seg, P["SAMPEN_M"], P["SAMPEN_R"] * np.std(seg)))
    except Exception:
        out["SampEn"] = np.nan
    if not fused:
        try:
            out["RR"] = float(recurrence_rate(seg, m, tau, P, seed))
        except Exception:
            out["RR"] = np.nan
    return out


@njit(cache=True)
def crqa_pair(xc, xd, m, lag, thr):
    """FIX 2 - cross-recurrence between clean and degraded trajectories (same embedding).
    CRR = share of all (i, j) state pairs closer than thr;
    LOI = share of time points where the degraded state stays within thr of the clean state
          (recurrences on the line of identity = how closely the trajectory is followed)."""
    n = min(xc.shape[0], xd.shape[0]) - (m - 1) * lag
    if n < 2:
        return np.nan, np.nan
    crr = 0.0; loi = 0.0
    for i in range(n):
        for j in range(n):
            d = 0.0
            for k in range(m):
                t = abs(xc[i + k * lag] - xd[j + k * lag])
                if t > d:
                    d = t
                if d >= thr:
                    break
            if d < thr:
                crr += 1.0
                if i == j:
                    loi += 1.0
    return crr / (n * n), loi / n


def warm_up(P):
    """Compile all numba kernels once (cached on disk afterwards)."""
    x = np.random.default_rng(0).standard_normal(600)
    tau, m = estimate_embedding(x, P)
    features(x, tau, m, P)
    crqa_pair(x, x, m, tau, P["RR_THRESHOLD"])