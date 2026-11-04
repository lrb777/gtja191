"""Time-series operators with a common finite-observation contract.

NaN and either infinity represent missing observations. Fixed windows need all
observations, and recover when missing values leave the window. Calculations
work on 2-D panels and bounded window temporaries, rather than materialising a
full time-by-stock-by-window array.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ._validation import as_float, condition, finish, panel, window


def _rolling_view(S, n):
    """Return the zero-copy (T - n + 1, N, n) window view."""
    return sliding_window_view(S, n, axis=0)


def _lag(d):
    if isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer)) or d < 0:
        raise ValueError("lag must be a nonnegative integer")
    return int(d)


def _complete(S, n):
    """Full-window finite mask, using only a 2-D cumulative count."""
    missing = np.empty((S.shape[0] + 1, S.shape[1]), dtype=np.int32)
    missing[0] = 0
    np.cumsum(~np.isfinite(S), axis=0, dtype=np.int32, out=missing[1:])
    return missing[n:] == missing[:-n]


def _rolling_reduce(S, n, reducer):
    S, n = panel(S), window(n)
    result = np.full_like(S, np.nan)
    if len(S) < n:
        return result
    # Per-date reductions avoid allocating a complete 3-D window copy.
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        for t in range(n - 1, len(S)):
            observations = S[t - n + 1:t + 1]
            valid = np.isfinite(observations).all(axis=0)
            row = reducer(observations)
            result[t, valid] = row[valid]
    return finish(result)


def DELTA(S, d):
    S, d = panel(S), _lag(d)
    result = np.full_like(S, np.nan)
    with np.errstate(invalid="ignore", over="ignore"):
        if d == 0:
            result = S - S
        elif d < len(S):
            result[d:] = S[d:] - S[:-d]
    return finish(result)


def DELAY(S, d):
    S, d = panel(S), _lag(d)
    result = np.full_like(S, np.nan)
    if d == 0:
        return S
    if d < len(S):
        result[d:] = S[:-d]
    return result


def SUM(S, n):
    S, n = panel(S), window(n)
    result = np.full_like(S, np.nan)
    if len(S) < n:
        return result
    if n == 1:
        return S
    cumulative = np.empty((len(S) + 1, S.shape[1]), dtype=np.float64)
    cumulative[0] = 0.0
    with np.errstate(invalid="ignore", over="ignore"):
        np.cumsum(np.where(np.isfinite(S), S, 0.0), axis=0, out=cumulative[1:])
        if np.isfinite(cumulative).all():
            result[n - 1:] = cumulative[n:] - cumulative[:-n]
            complete = _complete(S, n)
            result[n - 1:][~complete] = np.nan
            # A very large old prefix can round away a small, otherwise valid
            # current window. Recompute only ill-conditioned differences.
            tolerance = (32 * np.finfo(float).eps
                         * (np.abs(cumulative[n:]) + np.abs(cumulative[:-n])))
            unstable = complete & (np.abs(result[n - 1:]) <= tolerance)
            for start in np.flatnonzero(unstable.any(axis=1)):
                columns = unstable[start]
                result[start + n - 1, columns] = np.sum(S[start:start + n, columns], axis=0)
        else:
            # Overflow in a historical prefix must not poison later windows.
            for t in range(n - 1, len(S)):
                result[t] = np.sum(S[t - n + 1:t + 1], axis=0)
    return finish(result)


def MEAN(S, n):
    n = window(n)
    return finish(SUM(S, n) / n)


def STD(S, n, ddof=1):
    n = window(n)
    if isinstance(ddof, (bool, np.bool_)) or not isinstance(ddof, (int, np.integer)) or ddof < 0:
        raise ValueError("ddof must be a nonnegative integer")
    if ddof >= n:
        return np.full_like(panel(S), np.nan)

    def standard_deviation(observations):
        values = np.std(observations, axis=0, ddof=ddof)
        # Exact constants are real zero variance, including decimal constants.
        values[np.ptp(observations, axis=0) == 0] = 0.0
        return values

    return _rolling_reduce(S, n, standard_deviation)


def _paired(S1, S2, n):
    S1, S2, n = panel(S1), panel(S2), window(n)
    if S1.shape != S2.shape:
        raise ValueError("paired operators require panels with identical shapes")
    return S1, S2, n


def COVIANCE(S1, S2, n, ddof=1):
    S1, S2, n = _paired(S1, S2, n)
    if isinstance(ddof, (bool, np.bool_)) or not isinstance(ddof, (int, np.integer)) or ddof < 0:
        raise ValueError("ddof must be a nonnegative integer")
    result = np.full_like(S1, np.nan)
    if ddof >= n:
        return result
    with np.errstate(invalid="ignore", over="ignore"):
        for t in range(n - 1, len(S1)):
            x, y = S1[t - n + 1:t + 1], S2[t - n + 1:t + 1]
            valid = np.isfinite(x).all(axis=0) & np.isfinite(y).all(axis=0)
            xc, yc = x - np.mean(x, axis=0), y - np.mean(y, axis=0)
            cov = np.sum(xc * yc, axis=0) / (n - ddof)
            cov[(np.ptp(x, axis=0) == 0) | (np.ptp(y, axis=0) == 0)] = 0.0
            result[t, valid] = cov[valid]
    return finish(result)


def CORR(S1, S2, n):
    S1, S2, n = _paired(S1, S2, n)
    result = np.full_like(S1, np.nan)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        for t in range(n - 1, len(S1)):
            x, y = S1[t - n + 1:t + 1], S2[t - n + 1:t + 1]
            valid = (np.isfinite(x).all(axis=0) & np.isfinite(y).all(axis=0)
                     & (np.ptp(x, axis=0) > 0) & (np.ptp(y, axis=0) > 0))
            xc, yc = x - np.mean(x, axis=0), y - np.mean(y, axis=0)
            sx, sy = np.sqrt(np.sum(xc * xc, axis=0)), np.sqrt(np.sum(yc * yc, axis=0))
            corr = np.sum((xc / sx) * (yc / sy), axis=0)
            result[t, valid] = np.clip(corr[valid], -1.0, 1.0)
    return finish(result)


def TSMAX(S, n):
    return _rolling_reduce(S, n, lambda observations: np.max(observations, axis=0))


def TSMIN(S, n):
    return _rolling_reduce(S, n, lambda observations: np.min(observations, axis=0))


def MAX(S, n):
    return TSMAX(S, n)


def MIN(S, n):
    return TSMIN(S, n)


def TSRANK(S, n):
    n = window(n)
    # Preserve the existing count_le / n convention for ties and n == 1.
    return _rolling_reduce(S, n, lambda observations:
                           np.sum(observations <= observations[-1], axis=0) / n)


def _weighted(S, n, latest_largest):
    n = window(n)
    weights = np.arange(1, n + 1, dtype=np.float64)
    if not latest_largest:
        weights = weights[::-1]
    weights = weights / weights.sum()
    return _rolling_reduce(S, n, lambda observations:
                           np.sum(observations * weights[:, None], axis=0))


def WMA(S, n):
    """Preserve WMA's oldest-to-newest weights n, ..., 1."""
    return _weighted(S, n, latest_largest=False)


def DECAYLINEAR(S, n):
    """Linearly decay past values: newest observation has weight n."""
    return _weighted(S, n, latest_largest=True)


def SMA(S, n, m):
    S, n, m = panel(S), window(n), window(m)
    if m > n:
        raise ValueError("SMA requires 1 <= m <= n")
    result = np.full_like(S, np.nan)
    previous = np.full(S.shape[1], np.nan)
    ratio = m / n
    with np.errstate(invalid="ignore", over="ignore"):
        for t in range(len(S)):
            valid = np.isfinite(S[t])
            continuing = valid & np.isfinite(previous)
            result[t, valid] = S[t, valid]
            result[t, continuing] = ratio * S[t, continuing] + (1 - ratio) * previous[continuing]
            # Missing input resets this stock; the next valid input reseeds it.
            previous = result[t]
    return finish(result)


def COUNT(cond, n):
    return SUM(condition(cond), n)


def PROD(S, n):
    return _rolling_reduce(S, n, lambda observations: np.prod(observations, axis=0))


def HIGHDAY(S, n):
    n = window(n)
    return _rolling_reduce(S, n, lambda observations:
                           (n - 1 - np.argmax(observations, axis=0)).astype(float))


def LOWDAY(S, n):
    n = window(n)
    return _rolling_reduce(S, n, lambda observations:
                           (n - 1 - np.argmin(observations, axis=0)).astype(float))


def SUMIF(S, cond, n):
    return SUM(WHERE(cond, panel(S), 0.0), n)


def SUMAC(S, n):
    return SUM(S, n)


def FILTER(S, n):
    """Emit a signal per stock, then suppress its next n - 1 dates.

    Unknown inputs remain NaN, even during suppression. A suppressed signal
    does not restart the suppression interval.
    """
    cond, n = panel(condition(S)), window(n)
    result = np.full_like(cond, np.nan)
    next_allowed = np.zeros(cond.shape[1], dtype=np.int64)
    for t in range(len(cond)):
        valid = np.isfinite(cond[t])
        emit = valid & (cond[t] != 0) & (t >= next_allowed)
        result[t, valid] = emit[valid].astype(float)
        next_allowed[emit] = t + n
    return result


def ABS(S):
    return finish(np.abs(as_float(S)))


def LOG(S):
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return finish(np.log(as_float(S)))


def SIGN(S):
    return finish(np.sign(as_float(S)))


def POWER(S, p):
    base, exponent = np.broadcast_arrays(as_float(S), as_float(p))
    valid = np.isfinite(base) & np.isfinite(exponent)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return finish(np.where(valid, np.power(base, exponent), np.nan))


def SCALE(S):
    S = panel(S)
    result = np.full_like(S, np.nan)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        for t in range(len(S)):
            valid = np.isfinite(S[t])
            values = S[t, valid]
            if len(values) < 2 or np.ptp(values) == 0:
                continue
            std = np.std(values)
            if np.isfinite(std) and std > 0:
                result[t, valid] = (values - np.mean(values)) / std
    return finish(result)


def WHERE(cond, x, y):
    cond, x, y = np.broadcast_arrays(condition(cond), as_float(x), as_float(y))
    return finish(np.where(np.isfinite(cond), np.where(cond != 0, x, y), np.nan))
