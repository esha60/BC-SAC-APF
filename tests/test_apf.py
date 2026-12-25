"""APF reward (Eqs. 18-24) and deployment filter (Eqs. 26-29): values worked out by hand."""
import math

import numpy as np
import pytest

from wirin.apf import (Box, apf_reward, box_gap, deployment_filter, longitudinal_reach,
                       normalized_gap, obstacle_forward_speed, offroad_reward, potential,
                       projected_gaps, speed_reward, step_reward)
from wirin.config import FilterConfig, RewardConfig, eq25_bound

R = RewardConfig()
HL, HW = 2.4, 1.0          # ego / obstacle half length and half width


def ego(v=0.0):
    return Box(0.0, 0.0, 0.0, HL, HW, vx=v)


def ahead(gap, v=0.0, lateral=0.0, yaw=0.0):
    return Box(2 * HL + gap, lateral, yaw, HL, HW, vx=v * math.cos(yaw), vy=v * math.sin(yaw))


@pytest.mark.parametrize("v,vi,expected", [(0.0, 0.0, 2.0), (6.3, 0.0, 8.4575), (11.1, 0.0, 17.8175),
                                           (11.1, 11.1, 7.55), (6.3, 6.3, 5.15)])
def test_longitudinal_reach_eq18(v, vi, expected):
    assert longitudinal_reach(v, vi, R) == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("v,gap,vi,expected", [
    (6.3, 8.0, 0.0, -0.0033), (6.3, 6.0, 0.0, -0.166), (6.3, 4.0, 0.0, -0.846),
    (11.1, 10.0, 0.0, -0.545), (6.3, 4.0, 6.3, -0.0825), (6.3, 3.0, 6.3, -0.473)])
def test_apf_reward_values(v, gap, vi, expected):
    out = apf_reward(ego(v), [ahead(gap, vi)], R)
    assert out["R_APF"] == pytest.approx(expected, abs=2e-3)


def test_projected_gaps_and_outside_field():
    g_lon, g_lat = projected_gaps(ego(), ahead(3.0))
    assert g_lon == pytest.approx(3.0) and g_lat == pytest.approx(0.0)
    # gap beyond d_lon -> eta >= 1 -> no penalty
    assert apf_reward(ego(6.3), [ahead(9.0)], R)["R_APF"] == 0.0


def test_oncoming_lateral_and_queue_no_penalty():
    # oncoming vehicle in the other lane, 2 m lateral gap: eta = 2 / 1.5
    onc = Box(0.0, 2 * HW + 2.0, math.pi, HL, HW, vx=-11.1)
    assert obstacle_forward_speed(ego(11.1), onc, R) == 0.0
    g_lon, g_lat = projected_gaps(ego(11.1), onc)
    assert g_lat == pytest.approx(2.0)
    eta = normalized_gap(g_lon, g_lat, longitudinal_reach(11.1, 0.0, R), R)
    assert eta == pytest.approx(4 / 3, abs=1e-6)
    assert apf_reward(ego(11.1), [onc], R)["R_APF"] == 0.0
    # standing queue, 2.5 m gap at standstill: eta = 2.5 / 2 = 1.25
    assert normalized_gap(2.5, 0.0, longitudinal_reach(0.0, 0.0, R), R) == pytest.approx(1.25)
    assert apf_reward(ego(0.0), [ahead(2.5)], R)["R_APF"] == 0.0


def test_potential_and_floor():
    assert potential(1.0) == 0.0 and potential(1.5) == 0.0
    assert potential(0.5) == pytest.approx(0.5)
    assert normalized_gap(0.0, 0.0, 5.0, R) == R.eta_floor
    # tanh saturation keeps R_APF in [-w, 0]
    many = apf_reward(ego(11.1), [ahead(0.1), ahead(0.2, lateral=0.1)], R)
    assert -R.w <= many["R_APF"] < -0.99


def test_crossing_user_has_zero_vi():
    crossing = ahead(5.0, v=1.4, yaw=math.pi / 2)
    assert obstacle_forward_speed(ego(6.3), crossing, R) == 0.0
    same = ahead(5.0, v=6.3, yaw=math.radians(30))
    assert obstacle_forward_speed(ego(6.3), same, R) == pytest.approx(6.3 * math.cos(math.radians(30)))


def test_speed_and_offroad_terms():
    assert speed_reward(11.1, 0.0, R) == pytest.approx(0.5)
    assert speed_reward(20.0, 0.0, R) == pytest.approx(0.5)          # clipped at 1
    assert speed_reward(5.55, math.pi / 3, R) == pytest.approx(0.5 * 0.25)
    assert speed_reward(5.0, math.pi, R) == 0.0                       # driving backwards
    assert offroad_reward(0.0, 3.5, R) == 0.0                          # lane centre
    assert offroad_reward(1.75 - 1.0, 3.5, R) == pytest.approx(0.0)   # 1 m inside the edge
    assert offroad_reward(1.75, 3.5, R) == pytest.approx(-1.0)        # on the edge
    assert offroad_reward(5.0, 3.5, R) == pytest.approx(-2.0)         # floor


def test_step_reward_composition_and_ablation():
    e, obs = ego(6.3), [ahead(4.0)]
    full = step_reward(e, 0.0, 0.0, 3.5, obs, terminal=True, cfg=R)
    assert full["reward"] == pytest.approx(full["r_v"] + full["r_off"] + full["R_APF"] - 40.0)
    no_apf = RewardConfig(use_apf_reward=False)
    r2 = step_reward(e, 0.0, 0.0, 3.5, obs, terminal=True, cfg=no_apf)
    assert r2["R_APF"] == 0.0 and r2["r_terminal"] == -40.0


def test_eq25_bound():
    assert eq25_bound(0.05, R, 0.92, -2.0) == pytest.approx(38.75)
    assert eq25_bound(0.7, R, 0.92, -2.0) == pytest.approx(55.0)


# ------------------------------------------------------------------ deployment filter
F = FilterConfig()


def test_f_thr():
    assert F.f_thr == pytest.approx(4 * (1 / 1.5 - 1 / 4) / 1.5 ** 2)
    assert F.f_thr == pytest.approx(0.7407, abs=1e-4)


def test_box_gap():
    rho, rhat = box_gap(ego().corners(), ahead(3.0).corners())
    assert rho == pytest.approx(3.0)
    assert np.allclose(rhat, [-1.0, 0.0])          # obstacle -> ego points backwards
    assert box_gap(ego().corners(), ahead(-1.0).corners())[0] == 0.0


@pytest.mark.parametrize("gap,fires", [(1.4, True), (1.6, False), (5.0, False)])
def test_filter_fires_below_d_min(gap, fires):
    a, fired, f_lon = deployment_filter(np.array([0.2, 0.8]), ego(5.0), [ahead(gap)], F)
    assert fired == fires
    if fires:
        assert a[1] == 0.0 and a[0] == pytest.approx(0.2)       # throttle removed, steer kept
    else:
        assert a[1] == pytest.approx(0.8)


def test_filter_never_brakes_itself_and_keeps_braking():
    a, fired, _ = deployment_filter(np.array([0.0, -0.6]), ego(5.0), [ahead(0.5)], F)
    assert fired and a[1] == pytest.approx(-0.6)
    a, fired, _ = deployment_filter(np.array([0.0, 0.0]), ego(5.0), [ahead(0.5)], F)
    assert fired and a[1] == 0.0


def test_filter_ignores_obstacle_behind():
    behind = Box(-(2 * HL + 0.5), 0.0, 0.0, HL, HW)
    _, fired, f_lon = deployment_filter(np.array([0.0, 1.0]), ego(5.0), [behind], F)
    assert not fired and f_lon == 0.0
