"""Research-only period settlement, independent of the observed-price IC labels."""
import numpy as np
import pandas as pd

from config.settings import BACKTEST_START, BACKTEST_END
from src.data.panel_utils import _dates, _quote_arrays, signal_eligibility


SETTLEMENT_POLICY = 'period_end_last_valid_close_v1'
SETTLEMENT_ASSUMPTIONS = {
    'policy': SETTLEMENT_POLICY,
    'entry': 't+1真实有效开盘价；无有效买入报价时该槽资金留现金，收益为0，不补位、不追买。',
    'exit': 't+h收盘估值；期间停止更新时使用持有期内截至期末最后有效收盘价，期末假设结算。',
    'selection': '只用信号日资格与因子；停止更新期间不入选，有效报价恢复后可重新入选。',
    'quote_update': 'quote_valid且开收盘价有效；价格数值不必较上一日发生变化。',
    'valuation_source': '仅使用未填充的真实quote_close，不使用因子OHLC或期末之后的报价。',
    'missing_reason': '以报价停止更新识别；不根据末条日期断言停牌或退市原因。',
    'capital': '各期独立结算；本研究假设不模拟停牌资金跨期冻结；现金收益为0。',
    'ic': '五日和十日IC标签仍使用原有真实端点，不采用本估值结算函数。',
}


def build_settlement_returns(panel, horizon, dates=None):
    """Return ``(returns, details)`` for the explicitly assumed research policy.

    Signal t requires an observed, eligible quote. Entry remains O[t+1]. A
    missing entry leaves that stock's original allocation in zero-return cash;
    it never causes another stock to be selected. With an observed entry, use
    the last observed C in [t+1, t+h] and assume settlement at the period end.
    Selection on subsequent signal dates still requires a fresh valid quote.

    All arrays are new; neither the genuine quote fields nor IC labels change.
    Invalid/out-of-calendar signal rows remain NaN, not synthetic cash periods.
    """
    if (isinstance(horizon, (bool, np.bool_))
            or not isinstance(horizon, (int, np.integer)) or horizon < 1):
        raise ValueError('收益周期必须为正整数。')
    open_, close, valid, _ = _quote_arrays(panel)
    shape = open_.shape
    t_count, n_stocks = shape
    date_index = _dates(dates, t_count) if dates is not None else None
    returns = np.full(shape, np.nan, dtype=np.float64)
    details = {
        'entry_unavailable': np.zeros(shape, dtype=bool),
        'stale_exit': np.zeros(shape, dtype=bool),
        'settlement_price': np.full(shape, np.nan, dtype=np.float64),
        'last_quote_index': np.full(shape, -1, dtype=np.int32),
    }
    if t_count <= horizon:
        return returns, details

    eligible = signal_eligibility(panel)
    latest_close = np.full(n_stocks, np.nan, dtype=np.float64)
    latest_index = np.full(n_stocks, -1, dtype=np.int32)
    start, end = pd.Timestamp(BACKTEST_START), pd.Timestamp(BACKTEST_END)
    for exit_index in range(t_count):
        observed = (valid[exit_index] & np.isfinite(close[exit_index])
                    & (close[exit_index] > 0) & np.isfinite(open_[exit_index])
                    & (open_[exit_index] > 0))
        latest_close[observed] = close[exit_index, observed]
        latest_index[observed] = exit_index
        t = exit_index - horizon
        if t < 0:
            continue
        if date_index is not None and not (
                start <= date_index[t] <= end and date_index[exit_index] <= end):
            continue

        entry_index = t + 1
        entry_ok = (valid[entry_index] & np.isfinite(open_[entry_index])
                    & (open_[entry_index] > 0) & np.isfinite(close[entry_index])
                    & (close[entry_index] > 0))
        cash = eligible[t] & ~entry_ok
        returns[t, cash] = 0.0
        details['entry_unavailable'][t] = cash

        held = eligible[t] & entry_ok & (latest_index >= entry_index)
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            values = latest_close[held] / open_[entry_index, held] - 1
        finite = np.isfinite(values)
        indices = np.flatnonzero(held)[finite]
        returns[t, indices] = values[finite]
        details['settlement_price'][t, indices] = latest_close[indices]
        details['last_quote_index'][t, indices] = latest_index[indices]
        details['stale_exit'][t, indices] = latest_index[indices] < exit_index

    return returns, details
