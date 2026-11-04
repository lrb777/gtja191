"""Observed-price return labels and a shared evaluation calendar.

Factor OHLC may be carried forward for a short calculation window. Return
endpoints must always come from positive-volume, genuinely observed quotes.
"""
import numpy as np
import pandas as pd

from config.settings import BACKTEST_START, BACKTEST_END


PANEL_SCHEMA_VERSION = 2
_REBUILD = '请先运行 scripts/step1_preprocess.py 重建真实报价面板，再重新计算。'


def _quote_arrays(panel):
    required = {'panel_schema_version', 'quote_open', 'quote_close',
                'quote_valid', 'ipo_eligible'}
    missing = required.difference(panel.keys())
    if missing:
        raise ValueError(f'旧面板缺少真实报价字段 {sorted(missing)}。{_REBUILD}')
    version = np.asarray(panel['panel_schema_version'])
    if version.ndim != 0 or version.dtype.kind not in 'iu' or int(version) != PANEL_SCHEMA_VERSION:
        raise ValueError(f'不支持的面板版本。{_REBUILD}')
    open_ = np.asarray(panel['quote_open'])
    close = np.asarray(panel['quote_close'])
    valid = np.asarray(panel['quote_valid'])
    eligible = np.asarray(panel['ipo_eligible'])
    if open_.ndim != 2 or any(a.shape != open_.shape for a in (close, valid, eligible)):
        raise ValueError(f'真实报价数组形状不一致。{_REBUILD}')
    if valid.dtype != np.bool_ or eligible.dtype != np.bool_:
        raise ValueError(f'报价有效性及入池标记必须为布尔数组。{_REBUILD}')
    if open_.dtype.kind not in 'fiu' or close.dtype.kind not in 'fiu':
        raise ValueError(f'真实报价必须为数值数组。{_REBUILD}')
    return open_, close, valid, eligible


def signal_eligibility(panel):
    """Use only information observed on the signal date, never future coverage."""
    open_, close, valid, eligible = _quote_arrays(panel)
    return (valid & eligible & np.isfinite(open_) & (open_ > 0)
            & np.isfinite(close) & (close > 0))


def _dates(dates, length=None):
    result = pd.DatetimeIndex(pd.to_datetime(dates))
    if result.hasnans or not result.is_monotonic_increasing or not result.is_unique:
        raise ValueError('面板日期必须有效、升序且不重复。')
    if length is not None and len(result) != length:
        raise ValueError('日期轴与面板行数不一致。')
    return result


def evaluation_masks(dates):
    """Descriptive segments by signal date, bounded by configured dates."""
    date_index = _dates(dates)
    start, end = pd.Timestamp(BACKTEST_START), pd.Timestamp(BACKTEST_END)
    if start > end:
        raise ValueError('BACKTEST_START 不能晚于 BACKTEST_END。')
    full = np.asarray((date_index >= start) & (date_index <= end))
    split = pd.Timestamp('2021-01-01')
    return {'2015-2020': full & (date_index < split),
            '2021-2026': full & (date_index >= split), 'full': full}


def build_forward_returns(panel, horizon, dates=None):
    """C[t+h]/O[t+1]-1 on the market calendar, using unfilled endpoints.

    These are observed-price research labels. Quote availability is not proof
    that an order could execute at the opening price or at a price limit.
    Missing entry/exit quotes produce NaN, rather than a synthetic price.
    """
    if isinstance(horizon, (bool, np.bool_)) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError('收益周期必须为正整数。')
    open_, close, valid, _ = _quote_arrays(panel)
    t_count = len(open_)
    date_index = _dates(dates, t_count) if dates is not None else None
    result = np.full(open_.shape, np.nan, dtype=np.float64)
    if t_count <= horizon:
        return result
    stop = t_count - horizon
    entry = open_[1:stop + 1]
    exit_ = close[horizon:]
    ok = (signal_eligibility(panel)[:stop] & valid[1:stop + 1] & valid[horizon:]
          & np.isfinite(entry) & (entry > 0) & np.isfinite(exit_) & (exit_ > 0))
    if date_index is not None:
        start, end = pd.Timestamp(BACKTEST_START), pd.Timestamp(BACKTEST_END)
        date_ok = ((date_index[:stop] >= start) & (date_index[:stop] <= end)
                   & (date_index[horizon:] <= end))
        ok &= np.asarray(date_ok)[:, None]
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        values = exit_ / entry - 1
    result[:stop] = np.where(ok & np.isfinite(values), values, np.nan)
    return result


def daily_rank_ic(factor, returns, min_stocks=20):
    """Daily Spearman, ranking both sides only on joint finite stock samples."""
    factor = np.asarray(factor)
    returns = np.asarray(returns)
    if factor.ndim != 2 or returns.shape != factor.shape:
        raise ValueError('因子与收益必须为形状一致的二维数组。')
    if not isinstance(min_stocks, (int, np.integer)) or min_stocks < 2:
        raise ValueError('min_stocks 必须至少为2。')
    joint = np.isfinite(factor) & np.isfinite(returns)
    f_rank = pd.DataFrame(np.where(joint, factor, np.nan)).rank(axis=1, method='average').to_numpy()
    r_rank = pd.DataFrame(np.where(joint, returns, np.nan)).rank(axis=1, method='average').to_numpy()
    counts = joint.sum(axis=1)
    mean_rank = (counts + 1) / 2
    f_center = np.where(joint, f_rank - mean_rank[:, None], 0.0)
    r_center = np.where(joint, r_rank - mean_rank[:, None], 0.0)
    numerator = np.einsum('ij,ij->i', f_center, r_center)
    denominator = np.sqrt(np.einsum('ij,ij->i', f_center, f_center)
                          * np.einsum('ij,ij->i', r_center, r_center))
    result = np.full(len(factor), np.nan)
    good = (counts >= min_stocks) & np.isfinite(denominator) & (denominator > 0)
    result[good] = numerator[good] / denominator[good]
    result[good] = np.clip(result[good], -1, 1)
    return result
