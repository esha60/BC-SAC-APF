import math

import pytest

from wirin.metrics import EpisodeRecorder, aggregate, steps_to_fraction


def episode(outcome, speeds, fired=None, gaps=None):
    rec = EpisodeRecorder()
    for i, v in enumerate(speeds):
        rec.add({"speed": v, "v_lon": v, "e_lat": 0.2, "min_gap": (gaps or [5.0] * len(speeds))[i],
                 "filter_fired": (fired or [False] * len(speeds))[i], "route_fraction": i / len(speeds)}, 0.1)
    return rec.finish(outcome)


def test_aggregate_rates_and_kinematics():
    eps = [episode("success", [5.0] * 10), episode("collision", [5.0] * 10),
           episode("timeout", [5.0] * 10), episode("lane_departure", [5.0] * 10)]
    m = aggregate(eps)
    assert (m["SR"], m["CR"], m["TOR"], m["LDR"]) == (25.0, 25.0, 25.0, 25.0)
    assert m["speed"] == pytest.approx(5.0) and m["lane_dev_rms"] == pytest.approx(0.2)
    assert m["jerk"] == pytest.approx(0.0)


def test_override_count_and_near_miss():
    e = episode("success", [10.0] * 10, fired=[0, 1, 1, 0, 1, 0, 0, 0, 0, 0], gaps=[5, 1.0, 1.2] + [5] * 7)
    assert e["filter_activations"] == 2 and e["near_miss_steps"] == 2
    m = aggregate([e])
    assert m["overrides_per_km"] == pytest.approx(2 / (10 * 10 * 0.1 / 1000))
    assert m["near_miss_pct"] == pytest.approx(20.0) and m["min_gap"] == pytest.approx(1.0)


def test_steps_to_90():
    assert steps_to_fraction([0, 10, 20, 30], [0.0, 50.0, 90.0, 100.0]) == pytest.approx(20.0)
    assert steps_to_fraction([0, 10], [0.0, 100.0]) == pytest.approx(9.0)
    assert math.isnan(steps_to_fraction([0, 10], [0.0, -5.0]))
