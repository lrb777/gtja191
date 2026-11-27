"""Step5 is the raw-cache entry; both IC paths share tie-aware ranks."""
import warnings

import numpy as np
import pytest
from scipy.stats import spearmanr

from scripts import step3_neutralize_ic as step3
from scripts import step2_compute_and_evaluate as step2
from scripts import step5_precompute_factors as step5
from src.data.panel_utils import daily_rank_ic


DISTINCT = np.arange(25, dtype=float)
TIED = np.repeat(np.arange(5, dtype=float), 5)


def test_step5_is_raw_entry_and_neutralization_is_a_separate_stage():
    assert step5.main is step2.main
    assert step3.main is not step2.main


@pytest.mark.parametrize("factor_row,return_row", [
    (TIED, np.roll(DISTINCT, 7)),
    (np.roll(DISTINCT, 7), TIED),
    (TIED, np.roll(TIED, 7)),
    (TIED, -TIED),
    (np.ones(25), DISTINCT),
    (DISTINCT, np.ones(25)),
    (np.ones(25), np.ones(25)),
    (DISTINCT, np.roll(DISTINCT, 7)),
], ids=["factor-ties", "return-ties", "both-ties", "negative",
        "constant-factor", "constant-return", "both-constant", "no-ties"])
def test_shared_ic_matches_independent_spearman(factor_row, return_row):
    factor, returns = factor_row.copy(), return_row.copy()
    factor[1] = np.nan
    returns[2] = np.nan
    factor[3] = np.inf
    paired = np.isfinite(factor) & np.isfinite(returns)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = spearmanr(factor[paired], returns[paired]).statistic
    actual = daily_rank_ic(factor[None, :], returns[None, :])[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13, equal_nan=True)
