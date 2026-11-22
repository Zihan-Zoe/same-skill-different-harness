import numpy as np

from paper_router.code.h5_cost_aware_v2 import (
    make_reward, safe_observed_oracle, sequential_cost, train_best_reference,
)


def test_sequential_cost_counts_probe_once():
    direct = np.asarray([[10., 20., 30., 40.]])
    assert sequential_cost(direct).tolist() == [[10., 30., 40., 50.]]


def test_reference_uses_frozen_tie_order():
    quality = np.asarray([[.5, .5, .1, .2], [.5, .5, .3, .4]])
    assert train_best_reference(quality) == 0


def test_reward_is_bounded_and_cost_aware():
    quality = np.asarray([[.5, .5]])
    reward, _ = make_reward(quality, np.asarray([[10., 20.]]), beta=1.)
    assert 0 <= reward.min() <= reward.max() <= 1
    assert reward[0, 0] > reward[0, 1]


def test_safe_oracle_respects_row_quality_tolerance():
    quality = np.asarray([[.90, .89, .95, .2], [.5, .6, .5, .4]])
    cost = np.asarray([[30., 10., 50., 2.], [30., 10., 50., 2.]])
    choice = safe_observed_oracle(quality, cost, cost, reference=0,
                                  epsilon_pp=1.)
    assert choice.tolist() == [1, 1]
    assert np.all(quality[np.arange(2), choice] >= quality[:, 0] - .01 - 1e-12)
