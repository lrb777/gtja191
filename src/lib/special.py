"""Alpha191 专用函数；非有限输入统一视为缺失。"""
import numpy as np

from ._validation import as_float, finish, panel, window
from .ts_operators import DELAY


def _opening_inputs(OPEN, relevant_price, n):
    window(n)  # n 保留兼容签名，但仍按统一规则检查参数。
    opening, relevant = panel(OPEN), panel(relevant_price)
    if opening.shape != relevant.shape:
        raise ValueError("OPEN 与所需 HIGH / LOW 必须形状一致")
    return opening, relevant, DELAY(opening, 1)


def DTM(OPEN, HIGH, LOW, CLOSE, n):
    """上涨开盘缺口，恢复此前确认的研报字面公式。

    OPEN(t) > OPEN(t-1) 时，返回
    MAX(HIGH(t)-OPEN(t), OPEN(t)-OPEN(t-1))；否则返回 0。
    条件未知时返回 NaN；仅激活分支要求 HIGH(t) 有效。
    LOW、CLOSE 不参与公式。
    """
    opening, high, previous_open = _opening_inputs(OPEN, HIGH, n)
    condition_valid = np.isfinite(opening) & np.isfinite(previous_open)
    active = condition_valid & (opening > previous_open)
    result = np.full_like(opening, np.nan)
    result[condition_valid & ~active] = 0.0
    valid_active = active & np.isfinite(high)
    with np.errstate(over="ignore", invalid="ignore"):
        result[valid_active] = np.maximum(high[valid_active] - opening[valid_active],
                                         opening[valid_active] - previous_open[valid_active])
    return finish(result)


def DBM(OPEN, HIGH, LOW, CLOSE, n):
    """下跌开盘缺口，恢复此前确认的研报字面公式。

    OPEN(t) < OPEN(t-1) 时，返回
    MAX(OPEN(t)-LOW(t), OPEN(t)-OPEN(t-1))；否则返回 0。
    按研报字面保留第二项的负开盘缺口方向。条件未知时返回 NaN，
    仅激活分支要求 LOW(t) 有效；HIGH、CLOSE 不参与公式。
    """
    opening, low, previous_open = _opening_inputs(OPEN, LOW, n)
    condition_valid = np.isfinite(opening) & np.isfinite(previous_open)
    active = condition_valid & (opening < previous_open)
    result = np.full_like(opening, np.nan)
    result[condition_valid & ~active] = 0.0
    valid_active = active & np.isfinite(low)
    with np.errstate(over="ignore", invalid="ignore"):
        result[valid_active] = np.maximum(opening[valid_active] - low[valid_active],
                                         opening[valid_active] - previous_open[valid_active])
    return finish(result)


def SELF(prev_factor, date_idx, init_value=None):
    """返回真实前一日值；缺失不补零，非有限初值同样保持缺失。

    date_idx 保留兼容签名。init_value 可为标量或每只股票一个初值。
    """
    values = panel(prev_factor)
    result = np.full_like(values, np.nan)
    if len(values) == 0:
        return result
    if init_value is not None:
        result[0] = np.broadcast_to(as_float(init_value), (values.shape[1],))
    result[1:] = values[:-1]
    return result
