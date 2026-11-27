"""Shared IC summaries; independent of factor neutralization."""
import numpy as np
import pandas as pd


def compute_ic_stats(values):
    if len(values) < 10:
        return dict(ic_mean=0, ic_std=0, ic_ir=0, t_value=0, win_rate=0, n=0)
    mean, std = values.mean(), values.std()
    return dict(ic_mean=float(mean), ic_std=float(std),
                ic_ir=float(mean / std) if std > 0 else 0,
                t_value=float(mean / (std / np.sqrt(len(values)))) if std > 0 else 0,
                win_rate=float((values > 0).mean() if mean > 0 else (values < 0).mean()),
                n=int(len(values)))


def summarize_ic(ic, horizons, masks):
    result = {}
    for column, horizon in enumerate(horizons):
        for segment, mask in masks.items():
            values = ic[mask, column]
            result[f'{segment}_h{horizon}'] = compute_ic_stats(values[np.isfinite(values)])
    return result


def summary_frame(results, horizons, masks, representation):
    rows = []
    for name, segments in results.items():
        row = dict(factor=name, factor_representation=representation)
        for segment in masks:
            for horizon in horizons:
                stats = segments.get(f'{segment}_h{horizon}', {})
                for suffix, field in [('ic', 'ic_mean'), ('ir', 'ic_ir'), ('t', 't_value'),
                                      ('win', 'win_rate'), ('n', 'n')]:
                    row[f'{segment}_h{horizon}_{suffix}'] = stats.get(field, 0)
        rows.append(row)
    return pd.DataFrame(rows)
