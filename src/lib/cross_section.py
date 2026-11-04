"""每日截面排名及完整固定窗口回归。

所有非有限值均按缺失处理；缺失不参与排名，也不会被回归补成零。
"""
import numpy as np

from ._validation import as_float, condition, finish, panel, window


def RANK(S):
    """对每行有限值取平均并列排名，并归一化到 [0, 1]。

    单个有效值保留既有的 0.5 约定；缺失位置及全缺失行保持 NaN。
    """
    values = panel(S)
    result = np.full_like(values, np.nan)
    for t, row in enumerate(values):
        valid = np.flatnonzero(np.isfinite(row))
        count = len(valid)
        if count == 0:
            continue
        if count == 1:
            result[t, valid] = 0.5
            continue
        order = np.argsort(row[valid], kind="stable")
        ordered = row[valid[order]]
        starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
        ends = np.r_[starts[1:], count]
        ranks = np.repeat((starts + ends - 1) / 2.0, ends - starts)
        result[t, valid[order]] = ranks / (count - 1)
    return result


def _regression(S, X, n, residual, selection):
    values = panel(S)
    n = window(n)
    if n < 2:
        raise ValueError("回归窗口 n 必须至少为 2")
    times, stocks = values.shape
    x = as_float(X)
    template = False
    if x.ndim == 1:
        if len(x) == times:
            x = np.broadcast_to(x[:, None], values.shape)
        elif len(x) == n:
            # SEQUENCE(n) 是每个回归窗口重复使用的局部坐标，不是短历史。
            x = np.broadcast_to(x[:, None], (n, stocks))
            template = True
        else:
            raise ValueError("一维 X 的长度必须等于总交易日数或回归窗口 n")
    elif x.ndim != 2 or x.shape != values.shape:
        raise ValueError("二维 X 必须与 S 形状一致")

    selected = None
    if selection is not None:
        selected = condition(selection)
        if selected.ndim == 1 and len(selected) == times:
            selected = selected[:, None]
        if selected.shape not in (values.shape, (times, 1)):
            raise ValueError("selection 必须与 S 形状一致，或为共同的 (T,) / (T, 1) 条件")
        selected = np.broadcast_to(selected, values.shape)

    result = np.full_like(values, np.nan)
    for t in range(n - 1, times):
        ys = values[t - n + 1:t + 1]
        xs = x if template else x[t - n + 1:t + 1]
        if selected is None:
            include = np.ones_like(ys, dtype=bool)
            valid = np.isfinite(ys).all(axis=0) & np.isfinite(xs).all(axis=0)
        else:
            selected_window = selected[t - n + 1:t + 1]
            include = selected_window == 1
            valid = (np.isfinite(selected_window).all(axis=0)
                     & (include.sum(axis=0) >= 2)
                     & (~include | (np.isfinite(ys) & np.isfinite(xs))).all(axis=0))
        if not valid.any():
            continue
        included = include[:, valid]
        xv = np.where(included, xs[:, valid], 0.0)
        yv = np.where(included, ys[:, valid], 0.0)
        count = included.sum(axis=0)
        # 常量十进制数的 mean 可能存在舍入误差，不能仅依靠 ss_xx > 0。
        # 显式筛选时只检查真正参与拟合的 X，未选值不影响判断。
        x_max = np.where(included, xv, -np.inf).max(axis=0)
        x_min = np.where(included, xv, np.inf).min(axis=0)
        has_variation = x_max > x_min
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            x_mean = xv.sum(axis=0) / count
            y_mean = yv.sum(axis=0) / count
            centered_x = np.where(included, xv - x_mean, 0.0)
            centered_y = np.where(included, yv - y_mean, 0.0)
            ss_xx = (centered_x * centered_x).sum(axis=0)
            ss_xy = (centered_x * centered_y).sum(axis=0)
            beta = np.divide(ss_xy, ss_xx, out=np.full_like(ss_xx, np.nan),
                             where=has_variation & (ss_xx > 0) & np.isfinite(ss_xx))
            if residual:
                fitted_latest = y_mean + beta * (xv[-1] - x_mean)
                result[t, valid] = np.where(included[-1], yv[-1] - fitted_latest, np.nan)
            else:
                result[t, valid] = beta
    return finish(result)


def REGBETA(S, X, n, *, selection=None):
    """含截距 OLS 斜率，要求完整 n 对有限值且 n >= 2。

    X 支持 (T, N)、长度 T 的共同历史或长度 n 的窗口模板。
    未满窗口、含缺失或 X 为常量时返回 NaN。显式 selection 可筛选窗口内
    的观测：完整 n 日条件均须已知，选中值须全部有限且至少 2 对。
    未选中的数据不参与，不能用数据本身的 NaN 自动代替筛选条件。
    """
    return _regression(S, X, n, residual=False, selection=selection)


def REGRESI(S, X, n, *, selection=None):
    """含截距 OLS 最近一期残差，窗口与缺失规则同 REGBETA。

    显式 selection 未选中最近一期时，该期残差为 NaN。
    """
    return _regression(S, X, n, residual=True, selection=selection)


def SEQUENCE(n):
    """生成 1, 2, ..., n；n 须为正整数。"""
    return np.arange(1, window(n) + 1, dtype=np.float64)
