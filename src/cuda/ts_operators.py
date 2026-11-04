"""Float64 CUDA time-series operators with the CPU missing-value contract.

Every fixed window is processed by one GPU thread, without allocating a
time-by-stock-by-window tensor or launching one kernel per date. Stateful
operators process each stock's history in a single GPU thread.
"""
import numpy as np

from .common import cp, as_float, condition, finish, panel, window


_CUDA_SOURCE = r'''
// NVRTC provides device math intrinsics without a host C header installation.
#define NAN __longlong_as_double(0x7ff8000000000000LL)
#define INFINITY __longlong_as_double(0x7ff0000000000000LL)

// NumPy fast-axis float64 reductions use eight accumulators in <=128-value
// leaves and an aligned binary addition tree for larger windows. Reproduce
// that order for the CPU SUM cancellation-repair branch's fancy-index copy.
// Algorithm reference: NumPy 2.4.3 numpy/_core/src/umath/loops_utils.h.src.
__device__ double pairwise_leaf(const double* x, long long first,
                                const long long stride, const int length) {
    if (length < 8) {
        double total = -0.0;
        for (int k = 0; k < length; ++k) total += x[first + k * stride];
        return total;
    }
    double accumulators[8];
    for (int lane = 0; lane < 8; ++lane)
        accumulators[lane] = x[first + lane * stride];
    const int aligned = length - length % 8;
    for (int k = 8; k < aligned; k += 8)
        for (int lane = 0; lane < 8; ++lane)
            accumulators[lane] += x[first + (k + lane) * stride];
    // The parentheses specify the rounding order, rather than a reassociated
    // left fold. --fmad=false also prevents contraction in the callers.
    const double left = (accumulators[0] + accumulators[1])
                      + (accumulators[2] + accumulators[3]);
    const double right = (accumulators[4] + accumulators[5])
                       + (accumulators[6] + accumulators[7]);
    double total = left + right;
    for (int k = aligned; k < length; ++k) total += x[first + k * stride];
    return total;
}

__device__ double pairwise_window(const double* x, const long long first,
                                  const long long stride, const int length) {
    // Explicit depth-first traversal avoids device recursion and uses at most
    // 25 levels for a positive int32 window length.
    long long starts[32];
    int lengths[32], states[32];
    double left_sums[32];
    starts[0] = first; lengths[0] = length; states[0] = 0;
    int level = 0;
    double completed = 0.0;
    while (true) {
        if (lengths[level] > 128 && states[level] == 0) {
            int half = lengths[level] / 2;
            half -= half % 8;
            states[level] = 1;
            starts[level + 1] = starts[level];
            lengths[level + 1] = half;
            states[level + 1] = 0;
            ++level;
            continue;
        }
        if (lengths[level] <= 128)
            completed = pairwise_leaf(x, starts[level], stride, lengths[level]);
        while (true) {
            if (level == 0) return 0.0 + completed;
            --level;
            if (states[level] == 1) {
                left_sums[level] = completed;
                states[level] = 2;
                int half = lengths[level] / 2;
                half -= half % 8;
                starts[level + 1] = starts[level] + (long long)half * stride;
                lengths[level + 1] = lengths[level] - half;
                states[level + 1] = 0;
                ++level;
                break;
            }
            completed = left_sums[level] + completed;
        }
    }
}

extern "C" __global__ void sum_prefix(
    const double* x, double* cumulative, int* missing, int* overflow,
    const long long T, const long long N) {
    const long long stock = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (stock >= N) return;
    double total = 0.0;
    int count = 0;
    cumulative[stock] = 0.0; missing[stock] = 0;
    for (long long t = 0; t < T; ++t) {
        const long long i = t * N + stock;
        const double input = x[i];
        const bool known = isfinite(input);
        const double value = known ? input : 0.0;
        total = t == 0 ? value : total + value;
        count += !known;
        cumulative[i + N] = total;
        missing[i + N] = count;
        if (!isfinite(total)) atomicExch(overflow, 1);
    }
}

extern "C" __global__ void sum_windows(
    const double* x, const double* cumulative, const int* missing,
    const int* overflow, double* out,
    const long long T, const long long N, const int n) {
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= T * N) return;
    const long long t = i / N;
    if (t < n - 1) { out[i] = NAN; return; }
    const long long first = i - (long long)(n - 1) * N;
    if (missing[i + N] != missing[first]) { out[i] = NAN; return; }
    double result;
    if (*overflow) {
        if (N == 1) result = pairwise_window(x, first, N, n);
        else {
            result = 0.0;
            for (int k = 0; k < n; ++k) result += x[first + (long long)k * N];
        }
    } else {
        const double right = cumulative[i + N], left = cumulative[first];
        result = right - left;
        const double tolerance = 7.1054273576010018587e-15 * (fabs(right) + fabs(left));
        if (fabs(result) <= tolerance)
            result = pairwise_window(x, first, N, n);
    }
    out[i] = isfinite(result) ? result : NAN;
}

extern "C" __global__ void rolling(
    const double* x, const double* y, double* out,
    const long long T, const long long N, const int n,
    const int op, const int ddof) {
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= T * N) return;
    const long long t = i / N;
    if (t < n - 1) { out[i] = NAN; return; }
    const long long first = i - (long long)(n - 1) * N;
    const bool paired = op == 2 || op == 3;
    double sx = 0.0, sy = 0.0;
    double xmin = INFINITY, xmax = -INFINITY;
    double ymin = INFINITY, ymax = -INFINITY;
    double product = 1.0, weighted = 0.0;
    int maximum_at = 0, minimum_at = 0, count_le = 0;
    const double latest = x[i];
    const double weight_total = (double)n * (n + 1.0) / 2.0;
    for (int k = 0; k < n; ++k) {
        const long long j = first + (long long)k * N;
        const double a = x[j];
        if (!isfinite(a)) { out[i] = NAN; return; }
        if (a < xmin) { xmin = a; minimum_at = k; }
        if (a > xmax) { xmax = a; maximum_at = k; }
        // Only the reduction needed by this operator is evaluated. In
        // particular a product overflow must not poison a min or rank.
        if (op <= 3) sx += a;
        if (paired) {
            const double b = y[j];
            if (!isfinite(b)) { out[i] = NAN; return; }
            sy += b;
            ymin = fmin(ymin, b); ymax = fmax(ymax, b);
        }
        if (op == 6 && a <= latest) ++count_le;
        if (op == 7 || op == 8) {
            const double w = (op == 7 ? n - k : k + 1) / weight_total;
            weighted += a * w;
        }
        if (op == 9) product *= a;
    }
    double result = NAN;
    if (op == 0) result = sx;
    else if (op >= 1 && op <= 3) {
        if (op == 1 && xmax == xmin) { out[i] = 0.0; return; }
        if (op == 2 && (xmax == xmin || ymax == ymin)) {
            out[i] = 0.0; return;
        }
        if (op == 3 && (xmax == xmin || ymax == ymin)) {
            out[i] = NAN; return;
        }
        const double mx = sx / n, my = sy / n;
        double xx = 0.0, yy = 0.0, xy = 0.0;
        for (int k = 0; k < n; ++k) {
            const long long j = first + (long long)k * N;
            const double dx = x[j] - mx;
            if (op == 1 || op == 3) xx += dx * dx;
            if (paired) {
                const double dy = y[j] - my;
                if (op == 2) xy += dx * dy;
                else yy += dy * dy;
            }
        }
        if (op == 1) result = sqrt(xx / (n - ddof));
        else if (op == 2) result = xy / (n - ddof);
        else {
            // Match CPU's normalized-product formulation, which avoids
            // multiplying the two sums of squares together.
            const double normx = sqrt(xx), normy = sqrt(yy);
            double corr = 0.0;
            for (int k = 0; k < n; ++k) {
                const long long j = first + (long long)k * N;
                corr += ((x[j] - mx) / normx) * ((y[j] - my) / normy);
            }
            if (!isnan(corr)) result = fmin(1.0, fmax(-1.0, corr));
        }
    }
    else if (op == 4) result = xmax;
    else if (op == 5) result = xmin;
    else if (op == 6) result = (double)count_le / n;
    else if (op == 7 || op == 8) result = weighted;
    else if (op == 9) result = product;
    else if (op == 10) result = n - 1 - maximum_at;
    else if (op == 11) result = n - 1 - minimum_at;
    out[i] = isfinite(result) ? result : NAN;
}

extern "C" __global__ void stateful(
    const double* x, double* out, const long long T, const long long N,
    const long long n, const double ratio, const int op) {
    const long long stock = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (stock >= N) return;
    double previous = NAN;
    long long next_allowed = 0;
    for (long long t = 0; t < T; ++t) {
        const long long i = t * N + stock;
        const double value = x[i];
        double result = NAN;
        if (op == 0) {
            if (isfinite(value)) {
                result = isfinite(previous)
                    ? ratio * value + (1.0 - ratio) * previous : value;
            }
            // Invalid inputs/results reset only this stock's state.
            previous = result;
        } else if (isfinite(value)) {
            const bool emit = value != 0.0 && t >= next_allowed;
            result = emit ? 1.0 : 0.0;
            if (emit) next_allowed = t + n;
        }
        out[i] = isfinite(result) ? result : NAN;
    }
}

extern "C" __global__ void scale_rows(
    const double* x, double* out, const long long T, const long long N) {
    const long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= T) return;
    long long count = 0;
    double total = 0.0, minimum = INFINITY, maximum = -INFINITY;
    for (long long s = 0; s < N; ++s) {
        const double value = x[t * N + s];
        if (isfinite(value)) {
            ++count; total += value;
            minimum = fmin(minimum, value); maximum = fmax(maximum, value);
        }
    }
    const double mean = total / count;
    double ss = 0.0;
    for (long long s = 0; s < N; ++s) {
        const double value = x[t * N + s];
        if (isfinite(value)) { const double d = value - mean; ss += d * d; }
    }
    const double std = sqrt(ss / count);
    const bool valid = count >= 2 && maximum > minimum && isfinite(std) && std > 0.0;
    for (long long s = 0; s < N; ++s) {
        const long long i = t * N + s;
        const double result = valid && isfinite(x[i]) ? (x[i] - mean) / std : NAN;
        out[i] = isfinite(result) ? result : NAN;
    }
}
'''

_MODULE = cp.RawModule(code=_CUDA_SOURCE, options=('--fmad=false',),
                       name_expressions=('rolling', 'stateful', 'scale_rows',
                                         'sum_prefix', 'sum_windows'))


def _lag(value):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer)) or value < 0):
        raise ValueError("lag must be a nonnegative integer")
    return int(value)


def _ddof(value):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer)) or value < 0):
        raise ValueError("ddof must be a nonnegative integer")
    return int(value)


def _input(values):
    return cp.ascontiguousarray(panel(values))


def _launch(name, count, args):
    if count:
        _MODULE.get_function(name)(((count + 255) // 256,), (256,), args)


def _rolling(S, n, op, S2=None, ddof=0):
    values, n = _input(S), window(n)
    other = values if S2 is None else _input(S2)
    if other.shape != values.shape:
        raise ValueError("paired operators require panels with identical shapes")
    result = cp.full_like(values, cp.nan)
    if len(values) < n:
        return result
    times, stocks = values.shape
    _launch('rolling', values.size, (values, other, result, np.int64(times),
            np.int64(stocks), np.int32(n), np.int32(op), np.int32(ddof)))
    return result


def DELTA(S, d):
    S, d = panel(S), _lag(d)
    result = cp.full_like(S, cp.nan)
    if d == 0:
        result = S - S
    elif d < len(S):
        result[d:] = S[d:] - S[:-d]
    return finish(result)


def DELAY(S, d):
    S, d = panel(S), _lag(d)
    result = cp.full_like(S, cp.nan)
    if d == 0:
        return S
    if d < len(S):
        result[d:] = S[:-d]
    return result


def SUM(S, n):
    S, n = _input(S), window(n)
    result = cp.full_like(S, cp.nan)
    if len(S) < n or S.size == 0:
        return result
    if n == 1:
        return S
    times, stocks = S.shape
    cumulative = cp.empty((times + 1, stocks), dtype=cp.float64)
    missing = cp.empty((times + 1, stocks), dtype=cp.int32)
    overflow = cp.zeros(1, dtype=cp.int32)
    _launch('sum_prefix', stocks, (S, cumulative, missing, overflow,
            np.int64(times), np.int64(stocks)))
    _launch('sum_windows', S.size, (S, cumulative, missing, overflow, result,
            np.int64(times), np.int64(stocks), np.int32(n)))
    return result


def MEAN(S, n):
    n = window(n)
    return finish(SUM(S, n) / n)


def STD(S, n, ddof=1):
    n, ddof = window(n), _ddof(ddof)
    if ddof >= n:
        return cp.full_like(panel(S), cp.nan)
    return _rolling(S, n, 1, ddof=ddof)


def COVIANCE(S1, S2, n, ddof=1):
    S1, S2, n = panel(S1), panel(S2), window(n)
    if S1.shape != S2.shape:
        raise ValueError("paired operators require panels with identical shapes")
    ddof = _ddof(ddof)
    if ddof >= n:
        return cp.full_like(S1, cp.nan)
    return _rolling(S1, n, 2, S2, ddof)


def CORR(S1, S2, n):
    return _rolling(S1, n, 3, S2)


def TSMAX(S, n):
    return _rolling(S, n, 4)


def TSMIN(S, n):
    return _rolling(S, n, 5)


def MAX(S, n):
    return TSMAX(S, n)


def MIN(S, n):
    return TSMIN(S, n)


def TSRANK(S, n):
    return _rolling(S, n, 6)


def WMA(S, n):
    """Preserve WMA's oldest-to-newest weights n, ..., 1."""
    return _rolling(S, n, 7)


def DECAYLINEAR(S, n):
    """Linearly decay past values: newest observation has weight n."""
    return _rolling(S, n, 8)


def SMA(S, n, m):
    S, n, m = _input(S), window(n), window(m)
    if m > n:
        raise ValueError("SMA requires 1 <= m <= n")
    result = cp.full_like(S, cp.nan)
    times, stocks = S.shape
    _launch('stateful', stocks, (S, result, np.int64(times), np.int64(stocks),
            np.int64(min(n, times + 1)), np.float64(m / n), np.int32(0)))
    return result


def COUNT(cond, n):
    return SUM(condition(cond), n)


def PROD(S, n):
    return _rolling(S, n, 9)


def HIGHDAY(S, n):
    return _rolling(S, n, 10)


def LOWDAY(S, n):
    return _rolling(S, n, 11)


def SUMIF(S, cond, n):
    return SUM(WHERE(cond, panel(S), 0.0), n)


def SUMAC(S, n):
    return SUM(S, n)


def FILTER(S, n):
    S, n = _input(condition(S)), window(n)
    result = cp.full_like(S, cp.nan)
    times, stocks = S.shape
    _launch('stateful', stocks, (S, result, np.int64(times), np.int64(stocks),
            np.int64(min(n, times + 1)), np.float64(0.0), np.int32(1)))
    return result


def ABS(S):
    return finish(cp.abs(as_float(S)))


def LOG(S):
    return finish(cp.log(as_float(S)))


def SIGN(S):
    return finish(cp.sign(as_float(S)))


def POWER(S, p):
    from .power import numpy_power
    base, exponent = cp.broadcast_arrays(as_float(S), as_float(p))
    valid = cp.isfinite(base) & cp.isfinite(exponent)
    return finish(cp.where(valid, numpy_power(base, exponent), cp.nan))


def SCALE(S):
    S = _input(S)
    result = cp.full_like(S, cp.nan)
    times, stocks = S.shape
    _launch('scale_rows', times, (S, result, np.int64(times), np.int64(stocks)))
    return result


def WHERE(cond, x, y):
    cond, x, y = cp.broadcast_arrays(condition(cond), as_float(x), as_float(y))
    return finish(cp.where(cp.isfinite(cond), cp.where(cond != 0, x, y), cp.nan))
