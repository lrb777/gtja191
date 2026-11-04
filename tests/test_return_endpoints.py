"""Counterexamples for stale prices, missing quotes and paired Spearman."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import panel_utils as util


def panel(open_, close, valid=None, eligible=None):
    open_ = np.asarray(open_, dtype=float); close = np.asarray(close, dtype=float)
    return {'panel_schema_version': np.array(2,dtype=np.int16),
            'quote_open':open_, 'quote_close':close,
            'quote_valid':np.ones(open_.shape,dtype=bool) if valid is None else valid,
            'ipo_eligible':np.ones(open_.shape,dtype=bool) if eligible is None else eligible}


def test_stale_factor_candle_never_becomes_future_return():
    p=panel([[90],[np.nan],[np.nan]],[[100],[np.nan],[np.nan]],
            valid=np.array([[True],[False],[False]]))
    p['open']=np.full((3,1),90.); p['close']=np.full((3,1),100.)
    assert np.isnan(util.build_forward_returns(p,2)).all()


def test_deleted_normal_quote_example_uses_true_entry():
    p=panel([[55],[56.798456],[55]],[[55],[58.896552],[54.513030]])
    p['open']=np.array([[41.118935],[41.118935],[55.]])
    p['close']=np.array([[50],[50],[54.513030]])
    result=util.build_forward_returns(p,2)
    assert result[0,0]==pytest.approx(-0.04023746673677131)
    assert result[0,0] < 0


@pytest.mark.parametrize('h',[1,5,10])
def test_market_calendar_alignment_and_trailing_rows(h):
    open_=np.arange(1,31,dtype=float).reshape(15,2)+100
    close=open_+3
    p=panel(open_,close)
    actual=util.build_forward_returns(p,h)
    expected=np.full_like(open_,np.nan)
    for t in range(len(open_)-h):
        expected[t]=close[t+h]/open_[t+1]-1
    np.testing.assert_allclose(actual,expected,equal_nan=True)


def test_positive_prices_do_not_override_no_volume_mask():
    valid=np.ones((12,2),dtype=bool); valid[1,0]=False; valid[5,1]=False
    p=panel(np.full((12,2),100),np.full((12,2),110),valid=valid)
    assert np.isnan(util.build_forward_returns(p,5)[0]).all()


def test_signal_eligibility_does_not_inspect_future_quotes():
    valid=np.ones((12,2),dtype=bool); valid[1,1]=False
    p=panel(np.full((12,2),100),np.full((12,2),110),valid=valid)
    assert util.signal_eligibility(p)[0].all()
    assert np.isnan(util.build_forward_returns(p,5)[0,1])


def test_ineligible_ipo_signal_cannot_get_label():
    eligible=np.ones((12,1),dtype=bool); eligible[0]=False
    p=panel(np.full((12,1),100),np.full((12,1),110),eligible=eligible)
    assert np.isnan(util.build_forward_returns(p,5)[0,0])
    assert np.isfinite(util.build_forward_returns(p,5)[1,0])


def test_old_panel_is_rejected_instead_of_falling_back_to_filled_prices():
    with pytest.raises(ValueError,match='step1_preprocess'):
        util.build_forward_returns({'open':np.ones((12,1)), 'close':np.ones((12,1))},5)


def test_invalid_schema_and_shapes_fail_clearly():
    p=panel(np.ones((12,1)),np.ones((12,1)))
    p['panel_schema_version']=np.array(1)
    with pytest.raises(ValueError,match='版本'):
        util.build_forward_returns(p,5)
    p['panel_schema_version']=np.array(2); p['quote_valid']=np.ones((12,2),dtype=bool)
    with pytest.raises(ValueError,match='形状'):
        util.build_forward_returns(p,5)


def test_warmup_and_backtest_end_are_excluded(monkeypatch):
    monkeypatch.setattr(util,'BACKTEST_START','2021-01-05')
    monkeypatch.setattr(util,'BACKTEST_END','2021-01-13')
    dates=pd.date_range('2021-01-01',periods=12,freq='B')
    p=panel(np.full((12,1),100),np.full((12,1),110))
    actual=util.build_forward_returns(p,5,dates=dates)
    expected=[t for t in range(7) if dates[t]>=pd.Timestamp('2021-01-05') and dates[t+5]<=pd.Timestamp('2021-01-13')]
    assert np.flatnonzero(np.isfinite(actual[:,0])).tolist()==expected
    masks=util.evaluation_masks(dates)
    assert not masks['full'][0] and not masks['full'][-1]
    assert not masks['2015-2020'].any()


def test_average_ties_joint_mask_and_infinite_values():
    f=np.array([[1,1,2,4,np.inf,8],[2,1,1,np.nan,4,5],[1,1,1,1,1,1]],dtype=float)
    r=np.array([[3,3,2,1,100,np.nan],[9,8,8,100,5,4],[1,2,3,4,5,6]],dtype=float)
    result=util.daily_rank_ic(f,r,min_stocks=3)
    for t in [0,1]:
        joint=np.isfinite(f[t])&np.isfinite(r[t])
        assert result[t]==pytest.approx(spearmanr(f[t,joint],r[t,joint]).statistic)
    assert np.isnan(result[2])


def test_small_joint_sample_is_not_reported():
    f=np.arange(40,dtype=float)[None,:]; r=f.copy(); r[:,3:]=np.nan
    assert np.isnan(util.daily_rank_ic(f,r)[0])


def test_absent_factor_stocks_cannot_change_ic():
    f=np.arange(40,dtype=float)[None,:]; f[:,20:]=np.nan
    a=np.arange(40,dtype=float)[None,:]
    b=a.copy(); b[:,20:]=-1000-np.arange(20)
    np.testing.assert_allclose(util.daily_rank_ic(f,a),util.daily_rank_ic(f,b))


def test_duplicate_or_unsorted_calendar_is_rejected():
    p=panel(np.ones((12,1)),np.ones((12,1)))
    with pytest.raises(ValueError,match='日期'):
        util.build_forward_returns(p,5,dates=['2021-01-01']*12)
