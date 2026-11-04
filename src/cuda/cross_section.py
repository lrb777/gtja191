"""CUDA cross-sectional ranks, complete-window regression, and daily IC.

All calculations use float64 and follow the CPU operator missing-value rules.
Sorting is batched by date so the sort workspace is bounded independently of T.
"""
import numpy as np

from .common import as_float, condition, cp, panel, window


_RANK_BATCH_DAYS = 32
_RANK_SOURCE = r'''
extern "C" __global__
void tied_ranks(const double* ordered, const long long* order,
                const long long* counts, double* result,
                long long rows, long long stocks, int normalized) {
    long long index = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= rows * stocks) return;
    long long row = index / stocks;
    long long position = index % stocks;
    long long count = counts[row];
    long long output_index = row * stocks + order[index];
    result[output_index] = nan("");
    if (position >= count) return;
    if (count == 1) { result[output_index] = normalized ? 0.5 : 1.0; return; }
    const double* values = ordered + row * stocks;
    double value = values[position];
    long long low = 0, high = count;
    while (low < high) {
        long long middle = low + (high - low) / 2;
        if (values[middle] < value) low = middle + 1;
        else high = middle;
    }
    long long left = low;
    low = left;
    high = count;
    while (low < high) {
        long long middle = low + (high - low) / 2;
        if (values[middle] <= value) low = middle + 1;
        else high = middle;
    }
    result[output_index] = normalized
        ? ((double)left + (double)low - 1.0) / (2.0 * (count - 1))
        : ((double)left + (double)low + 1.0) * 0.5;
}
'''
_rank_kernel = None


def _rank_rows(values, normalized=True):
    """Rank one small 2-D batch without a host/device synchronization."""
    rows, stocks = values.shape
    if stocks == 0:
        return cp.empty_like(values)
    valid = cp.isfinite(values)
    counts = valid.sum(axis=1, dtype=cp.int64)
    order = cp.argsort(cp.where(valid, values, cp.inf), axis=1)
    ordered = cp.take_along_axis(values, order, axis=1)
    result = cp.empty_like(values)
    if values.size:
        global _rank_kernel
        if _rank_kernel is None:
            _rank_kernel = cp.RawKernel(_RANK_SOURCE, "tied_ranks", options=("--fmad=false",))
        threads = 128
        _rank_kernel(((values.size + threads - 1) // threads,), (threads,),
                     (ordered, order, counts, result, np.int64(rows), np.int64(stocks),
                      np.int32(normalized)))
    return result


def RANK(S):
    """Average tied ranks in [0, 1]; a single valid stock has rank 0.5."""
    values = panel(S)
    result = cp.empty_like(values)
    for first in range(0, len(values), _RANK_BATCH_DAYS):
        last = first + _RANK_BATCH_DAYS
        result[first:last] = _rank_rows(values[first:last])
    return result


_REGRESSION_SOURCE = r'''
#define INFINITY __longlong_as_double(0x7ff0000000000000LL)
extern "C" __global__
void rolling_regression(const double* y, const double* x, const double* selected,
                        double* result, long long times, long long stocks,
                        long long n, int x_mode, long long selected_width,
                        int residual) {
    long long index = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= times * stocks) return;
    result[index] = nan("");
    long long t = index / stocks;
    long long stock = index % stocks;
    if (t < n - 1) return;
    long long start = t - n + 1;
    long long count = 0;
    double sum_x = 0.0, sum_y = 0.0;
    double min_x = INFINITY, max_x = -INFINITY;
    for (long long j = 0; j < n; ++j) {
        long long row = start + j;
        if (selected_width) {
            double choose = selected[row * selected_width
                                     + (selected_width == 1 ? 0 : stock)];
            if (!isfinite(choose)) return;
            if (choose == 0.0) continue;
        }
        double xv = x_mode == 0 ? x[row * stocks + stock]
                   : (x_mode == 1 ? x[row] : x[j]);
        double yv = y[row * stocks + stock];
        if (!isfinite(xv) || !isfinite(yv)) return;
        ++count;
        sum_x += xv;
        sum_y += yv;
        min_x = fmin(min_x, xv);
        max_x = fmax(max_x, xv);
    }
    if (count < 2 || !(max_x > min_x)) return;
    double mean_x = sum_x / count;
    double mean_y = sum_y / count;
    double ss_xx = 0.0, ss_xy = 0.0;
    for (long long j = 0; j < n; ++j) {
        long long row = start + j;
        if (selected_width && selected[row * selected_width
                               + (selected_width == 1 ? 0 : stock)] == 0.0)
            continue;
        double xv = x_mode == 0 ? x[row * stocks + stock]
                   : (x_mode == 1 ? x[row] : x[j]);
        double dx = xv - mean_x;
        double dy = y[row * stocks + stock] - mean_y;
        ss_xx += dx * dx;
        ss_xy += dx * dy;
    }
    if (!(ss_xx > 0.0) || !isfinite(ss_xx)) return;
    double beta = ss_xy / ss_xx;
    double output = beta;
    if (residual) {
        if (selected_width && selected[t * selected_width
                               + (selected_width == 1 ? 0 : stock)] == 0.0)
            return;
        double latest_x = x_mode == 0 ? x[index]
                          : (x_mode == 1 ? x[t] : x[n - 1]);
        output = y[index] - (mean_y + beta * (latest_x - mean_x));
    }
    if (isfinite(output)) result[index] = output;
}
'''
_regression_kernel = None


def _regression(S, X, n, residual, selection):
    values = cp.ascontiguousarray(panel(S))
    n = window(n)
    if n < 2:
        raise ValueError("回归窗口 n 必须至少为 2")
    times, stocks = values.shape
    x = as_float(X)
    if x.ndim == 1:
        if len(x) == times:
            x_mode = 1
        elif len(x) == n:
            x_mode = 2
        else:
            raise ValueError("一维 X 的长度必须等于总交易日数或回归窗口 n")
    elif x.ndim == 2 and x.shape == values.shape:
        x_mode = 0
    else:
        raise ValueError("二维 X 必须与 S 形状一致")
    x = cp.ascontiguousarray(x)
    selected_width = 0
    selected = cp.empty(1, dtype=cp.float64)
    if selection is not None:
        selected = condition(selection)
        if selected.ndim == 1 and len(selected) == times:
            selected = selected[:, None]
        if selected.shape not in (values.shape, (times, 1)):
            raise ValueError("selection 必须与 S 形状一致，或为共同的 (T,) / (T, 1) 条件")
        selected_width = selected.shape[1]
        selected = cp.ascontiguousarray(selected)
    result = cp.full_like(values, cp.nan)
    if values.size:
        global _regression_kernel
        if _regression_kernel is None:
            _regression_kernel = cp.RawKernel(_REGRESSION_SOURCE, "rolling_regression",
                                              options=("--fmad=false",))
        threads = 128
        _regression_kernel(
            ((values.size + threads - 1) // threads,), (threads,),
            (values, x, selected, result, np.int64(times), np.int64(stocks),
             np.int64(n), np.int32(x_mode), np.int64(selected_width), np.int32(residual)),
        )
    return result


def REGBETA(S, X, n, *, selection=None):
    """Intercept OLS slope with complete fixed windows and explicit selection."""
    return _regression(S, X, n, residual=False, selection=selection)


def REGRESI(S, X, n, *, selection=None):
    """Latest intercept OLS residual; an unselected latest point stays missing."""
    return _regression(S, X, n, residual=True, selection=selection)


def SEQUENCE(n):
    return cp.arange(1, window(n) + 1, dtype=cp.float64)


def daily_rank_ic_cuda(factor, returns, min_stocks=20):
    """Daily Spearman on jointly finite stocks, matching the CPU evaluator.

    This returns a one-dimensional device array. Only the caller decides when
    the small final IC vector is transferred to the host.
    """
    min_stocks = window(min_stocks)
    if min_stocks < 2:
        raise ValueError("min_stocks 必须至少为 2")
    factor = cp.asarray(factor, dtype=cp.float64)
    returns = cp.asarray(returns, dtype=cp.float64)
    if factor.ndim != 2 or returns.shape != factor.shape:
        raise ValueError("factor 与 returns 必须为形状相同的二维面板")
    result = cp.full(factor.shape[0], cp.nan, dtype=cp.float64)
    for first in range(0, len(factor), _RANK_BATCH_DAYS):
        last = first + _RANK_BATCH_DAYS
        f, r = factor[first:last], returns[first:last]
        joint = cp.isfinite(f) & cp.isfinite(r)
        count = joint.sum(axis=1)
        # Keep the same exact half-integer ranks as pandas. Normalized ranks
        # introduce roundoff around an exactly zero IC and change win counts.
        ranked_f = _rank_rows(cp.where(joint, f, cp.nan), normalized=False)
        ranked_r = _rank_rows(cp.where(joint, r, cp.nan), normalized=False)
        mean_rank = (count + 1) * 0.5
        centered_f = cp.where(joint, ranked_f - mean_rank[:, None], 0.0)
        centered_r = cp.where(joint, ranked_r - mean_rank[:, None], 0.0)
        variance_f = (centered_f * centered_f).sum(axis=1)
        variance_r = (centered_r * centered_r).sum(axis=1)
        denominator = cp.sqrt(variance_f * variance_r)
        numerator = (centered_f * centered_r).sum(axis=1)
        valid = ((count >= min_stocks) & (variance_f > 0) & (variance_r > 0)
                 & cp.isfinite(denominator))
        correlation = numerator / cp.where(valid, denominator, cp.nan)
        result[first:last] = cp.where(valid, cp.clip(correlation, -1.0, 1.0), cp.nan)
    return result
