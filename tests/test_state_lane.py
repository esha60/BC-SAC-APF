"""State vector (Table 2), panorama, action mapping, route geometry and lane features."""
import math

import cv2
import numpy as np
import pytest

from wirin.apf import Box
from wirin.config import LaneDetectionConfig
from wirin.lane import detect_lane
from wirin.state import (STATE_LAYOUT, RoutePoint, action_to_control, build_state, carla_image_to_rgb,
                         control_to_action, next_route_waypoints, route_lane_geometry, stitch_panorama)


def test_panorama_layout():
    l = np.full((224, 400, 3), 10, np.uint8)
    c = np.full((224, 400, 3), 120, np.uint8)
    r = np.full((224, 400, 3), 250, np.uint8)
    p = stitch_panorama(l, c, r)
    assert p.shape == (3, 112, 336) and p.dtype == np.uint8
    assert np.all(p[:, :, 5:107] == 10) and np.all(p[:, :, 117:219] == 120) and np.all(p[:, :, 229:331] == 250)


def test_bgra_to_rgb():
    raw = np.zeros((2, 2, 4), np.uint8)
    raw[..., 0], raw[..., 1], raw[..., 2] = 1, 2, 3       # B, G, R
    rgb = carla_image_to_rgb(raw.tobytes(), 2, 2)
    assert rgb[0, 0].tolist() == [3, 2, 1]


def test_action_mapping_eq4_eq5():
    assert action_to_control([0.3, 0.6]) == (0.3, 0.6, 0.0)
    assert action_to_control([-0.3, -0.4]) == (-0.3, 0.0, 0.4)
    assert control_to_action(0.1, 0.5, 0.0).tolist() == pytest.approx([0.1, 0.5])
    assert control_to_action(0.0, 0.0, 0.7).tolist() == pytest.approx([0.0, -0.7])
    a = np.array([0.2, -0.35], np.float32)
    assert control_to_action(*action_to_control(a)) == pytest.approx(a)


def straight_route(n=30, y=0.0):
    return [RoutePoint(2.0 * (i + 1), y, 0.0, 3.5) for i in range(n)]


def test_route_geometry():
    route = straight_route()
    e = Box(3.0, 0.5, math.radians(10), 2.4, 1.0)
    e_lat, psi, w, idx = route_lane_geometry(route, e)
    assert e_lat == pytest.approx(0.5) and psi == pytest.approx(math.radians(10)) and w == 3.5
    wps = next_route_waypoints(route, Box(59.0, 0.0, 0.0, 2.4, 1.0), idx=29)
    assert len(wps) == 5 and all(d == pytest.approx(1.0) for d, _ in wps)    # padded with goal


def test_build_state_order_and_frames():
    e = Box(0.0, 0.0, math.pi / 2, 2.4, 1.0, vx=0.0, vy=5.0)                # heading +y
    obs = [Box(0.0, 10.0, math.pi / 2, 2.4, 1.0, vx=0.0, vy=3.0),
           Box(30.0, 0.0, 0.0, 0.3, 0.3, kind="pedestrian"),
           Box(0.0, 50.0, 0.0, 2.4, 1.0)]                                     # outside 40 m
    wps = [(2.0 * k, 0.0) for k in range(1, 6)]
    s = build_state(e, 0.1, wps, 0.2, -0.05, True, False, obs, [0.1, -0.2])
    d = dict(zip(STATE_LAYOUT, s))
    assert s.shape == (40,) and s.dtype == np.float32
    assert d["speed"] == pytest.approx(5.0) and d["sin_yaw"] == pytest.approx(1.0)
    assert d["delta_lane"] == pytest.approx(0.2) and d["left_detected"] == 1 and d["right_detected"] == 0
    # nearest obstacle 10 m straight ahead in the ego frame, ego-frame velocity along +x
    assert (d["obs0_x"], d["obs0_y"], d["obs0_vx"], d["obs0_range"]) == pytest.approx((10.0, 0.0, 3.0, 10.0))
    # pedestrian 30 m to the right (ego frame y negative)
    assert d["obs1_y"] == pytest.approx(-30.0) and d["obs1_range"] == pytest.approx(30.0)
    assert d["obs2_range"] == 0.0 and d["obs3_x"] == 0.0
    assert (d["prev_steer"], d["prev_accel"]) == pytest.approx((0.1, -0.2))


def lane_image(shift=0):
    img = np.zeros((224, 400, 3), np.uint8)
    cv2.line(img, (60 + shift, 223), (170 + shift, 130), (255, 255, 255), 4)
    cv2.line(img, (340 + shift, 223), (230 + shift, 130), (255, 255, 255), 4)
    return img


def test_lane_detection_centred_and_offset():
    d0, l0, r0 = detect_lane(lane_image(0))
    assert l0 and r0 and abs(d0) < 0.05
    d1, _, _ = detect_lane(lane_image(40))        # lane shifted right -> ego left of centre
    assert d1 < -0.15
    d2, l2, r2 = detect_lane(np.zeros((224, 400, 3), np.uint8))
    assert (d2, l2, r2) == (0.0, False, False)
