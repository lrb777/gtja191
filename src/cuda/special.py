"""CUDA Alpha191 special operators, with CPU-compatible missing branches."""
from .common import as_float, cp, finish, panel, window
from .ts_operators import DELAY


def _opening_inputs(OPEN, relevant_price, n):
    window(n)
    opening, relevant = panel(OPEN), panel(relevant_price)
    if opening.shape != relevant.shape:
        raise ValueError("OPEN 与所需 HIGH / LOW 必须形状一致")
    return opening, relevant, DELAY(opening, 1)


def DTM(OPEN, HIGH, LOW, CLOSE, n):
    opening, high, previous_open = _opening_inputs(OPEN, HIGH, n)
    known = cp.isfinite(opening) & cp.isfinite(previous_open)
    active = opening > previous_open
    result = cp.where(known, cp.where(active,
                      cp.maximum(high - opening, opening - previous_open), 0.0), cp.nan)
    return finish(result)


def DBM(OPEN, HIGH, LOW, CLOSE, n):
    opening, low, previous_open = _opening_inputs(OPEN, LOW, n)
    known = cp.isfinite(opening) & cp.isfinite(previous_open)
    active = opening < previous_open
    result = cp.where(known, cp.where(active,
                      cp.maximum(opening - low, opening - previous_open), 0.0), cp.nan)
    return finish(result)


def SELF(prev_factor, date_idx, init_value=None):
    values = panel(prev_factor)
    result = cp.full_like(values, cp.nan)
    if len(values):
        if init_value is not None:
            result[0] = cp.broadcast_to(as_float(init_value), (values.shape[1],))
        result[1:] = values[:-1]
    return result
