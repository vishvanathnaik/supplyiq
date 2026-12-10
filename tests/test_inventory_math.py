"""Inventory optimisation formulas: EOQ, safety stock, ROP, inventory position, risk, rounding."""
import math

import numpy as np
import pytest

from supplyiq.inventory import optimisation as opt


def test_z_score_known_values():
    assert opt.z_score(0.95) == pytest.approx(1.6449, abs=1e-4)
    assert opt.z_score(0.5) == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError):
        opt.z_score(1.0)
    with pytest.raises(ValueError):
        opt.z_score(0.3)


def test_eoq_textbook_example():
    # D=1000/yr, S=100, H=5  -> sqrt(2*1000*100/5) = 200
    assert opt.eoq(1000, 100, 5) == pytest.approx(200.0)


def test_eoq_zero_demand_and_invalid_inputs():
    assert opt.eoq(0, 100, 5) == 0.0
    with pytest.raises(ValueError):
        opt.eoq(100, 50, 0)


def test_eoq_minimises_total_cost():
    d, s, h = 5000, 85, 3.3
    q = opt.eoq(d, s, h)
    c = opt.total_annual_cost(q, d, s, h)
    assert c <= opt.total_annual_cost(q * 0.8, d, s, h)
    assert c <= opt.total_annual_cost(q * 1.25, d, s, h)
    # at the optimum ordering cost == holding cost
    assert d / q * s == pytest.approx(q / 2 * h)


def test_safety_stock_demand_only():
    # z * sigma * sqrt(L) when lead time is certain
    ss = opt.safety_stock(0.95, sigma_daily=10, lead_time=16)
    assert ss == pytest.approx(1.6449 * 10 * 4, rel=1e-4)


def test_safety_stock_lead_time_only():
    # no demand noise: z * d * sigma_L
    ss = opt.safety_stock(0.95, sigma_daily=0, lead_time=10, lead_time_std=3, mean_daily=20)
    assert ss == pytest.approx(1.6449 * 20 * 3, rel=1e-4)


def test_safety_stock_combined_is_root_sum_of_squares_not_double_counted():
    a = opt.safety_stock(0.95, 10, 16)
    b = opt.safety_stock(0.95, 0, 16, 3, 20)
    both = opt.safety_stock(0.95, 10, 16, 3, 20)
    assert both == pytest.approx(math.sqrt(a ** 2 + b ** 2))
    assert both < a + b  # adding the two separately would double count


def test_safety_stock_grows_with_service_level_and_review_period():
    base = opt.safety_stock(0.90, 5, 10, 2, 8)
    assert opt.safety_stock(0.98, 5, 10, 2, 8) > base
    assert opt.safety_stock(0.90, 5, 10, 2, 8, review_period=7) > base


def test_safety_stock_rejects_negative_inputs():
    with pytest.raises(ValueError):
        opt.safety_stock(0.95, -1, 10)


def test_vectorised_matches_scalar():
    z = opt.z_score(0.97)
    v = opt.safety_stock_vec(np.array([z]), np.array([4.0]), np.array([20.0]), np.array([5.0]), np.array([12.0]),
                             np.array([7.0]))
    assert v[0] == pytest.approx(opt.safety_stock(0.97, 4, 20, 5, 12, 7))
    assert opt.eoq_vec(np.array([1000.0]), 100, 5)[0] == pytest.approx(200.0)


def test_reorder_point_and_inventory_position():
    assert opt.reorder_point(300, 50) == 350
    assert opt.inventory_position(available=100, incoming=40, backorders=15) == 125
    # negative inventory position is possible when backorders exceed stock
    assert opt.inventory_position(0, 0, 10) == -10


def test_stockout_probability_behaviour():
    assert opt.stockout_probability(100, 100, 10) == pytest.approx(0.5)
    assert opt.stockout_probability(200, 100, 10) < 0.001
    assert opt.stockout_probability(-20, 100, 10) > 0.999
    assert opt.stockout_probability(50, 100, 0) == 1.0  # deterministic shortage
    assert opt.stockout_probability(150, 100, 0) == 0.0


def test_normal_loss_and_fill_rate():
    assert opt.standard_normal_loss(0) == pytest.approx(0.398942, abs=1e-5)
    assert opt.standard_normal_loss(3) < 0.001
    fr = opt.fill_rate(order_qty=500, sigma_p=50, service_level=0.95)
    assert 0.99 < fr < 1.0
    assert opt.fill_rate(0, 0, 0.95) == 1.0


@pytest.mark.parametrize("qty,moq,pack,expected", [
    (0, 50, 10, 0), (-5, 50, 10, 0), (12, 50, 10, 50), (51, 50, 10, 60), (60, 1, 12, 60), (61, 1, 12, 72),
    (7, 1, 1, 7)])
def test_round_order_quantity(qty, moq, pack, expected):
    assert opt.round_order_quantity(qty, moq, pack) == expected


def test_shelf_life_cap():
    assert opt.shelf_life_cap(1000, mean_daily=10, shelf_life_days=60) == 300
    assert opt.shelf_life_cap(1000, mean_daily=10, shelf_life_days=None) == 1000
    assert opt.shelf_life_cap(1000, mean_daily=0, shelf_life_days=60) == 1000
