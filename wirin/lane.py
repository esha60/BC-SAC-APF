"""Camera-based lane features of Section IV-A and Eq. (6).

Centre frame -> grey -> 5x5 Gaussian -> Canny(50, 150) -> trapezoidal ROI -> probabilistic
Hough. The sign of a segment's slope assigns it to the left (negative slope in image
coordinates) or right boundary. The offset is taken at the bottom row of the ROI:

    delta_lane = (x_ego - x_c) / (w_px / 2)                                      (6)

0 at the lane centre, +-1 on a boundary. A missing boundary sets its flag to 0.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import LaneDetectionConfig


def trapezoid_roi(h: int, w: int, cfg: LaneDetectionConfig) -> np.ndarray:
    top = int(h * cfg.roi_top_frac)
    tw, bw = cfg.roi_top_width_frac * w, cfg.roi_bottom_width_frac * w
    cx = w / 2.0
    return np.array([[cx - bw / 2, h - 1], [cx - tw / 2, top], [cx + tw / 2, top],
                     [cx + bw / 2, h - 1]], dtype=np.int32)


def _x_at(lines: List[Tuple[float, float]], y: float) -> Optional[float]:
    """Average x of the given (slope, intercept) lines at row y."""
    if not lines:
        return None
    m = np.mean([l[0] for l in lines])
    b = np.mean([l[1] for l in lines])
    return float((y - b) / m)


def detect_lane(centre_rgb: np.ndarray, cfg: LaneDetectionConfig = LaneDetectionConfig(),
                return_debug: bool = False):
    """Returns (delta_lane, left_detected, right_detected) [, debug dict]."""
    h, w = centre_rgb.shape[:2]
    gray = cv2.cvtColor(centre_rgb, cv2.COLOR_RGB2GRAY)
    k = cfg.gaussian_kernel
    blur = cv2.GaussianBlur(gray, (k, k), 0)
    edges = cv2.Canny(blur, cfg.canny_low, cfg.canny_high)
    mask = np.zeros_like(edges)
    roi = trapezoid_roi(h, w, cfg)
    cv2.fillPoly(mask, [roi], 255)
    edges = cv2.bitwise_and(edges, mask)
    segs = cv2.HoughLinesP(edges, cfg.hough_rho, np.deg2rad(cfg.hough_theta_deg), cfg.hough_threshold,
                           minLineLength=cfg.hough_min_line_length, maxLineGap=cfg.hough_max_line_gap)
    left, right = [], []
    if segs is not None:
        for x1, y1, x2, y2 in segs[:, 0, :]:
            if x1 == x2:
                continue
            m = (y2 - y1) / float(x2 - x1)
            if not (cfg.min_abs_slope <= abs(m) <= cfg.max_abs_slope):
                continue
            b = y1 - m * x1
            (left if m < 0 else right).append((m, b))

    y_bot = float(h - 1)
    x_ego = (w - 1) / 2.0
    xl, xr = _x_at(left, y_bot), _x_at(right, y_bot)
    left_det, right_det = xl is not None, xr is not None
    if left_det and right_det and (xr - xl) < cfg.min_lane_width_px:
        # crossing or degenerate fit: not a usable lane
        left_det = right_det = False
    if left_det and right_det:
        x_c, w_px = (xl + xr) / 2.0, xr - xl
    elif left_det:
        x_c, w_px = xl + cfg.nominal_lane_width_px / 2.0, cfg.nominal_lane_width_px
    elif right_det:
        x_c, w_px = xr - cfg.nominal_lane_width_px / 2.0, cfg.nominal_lane_width_px
    else:
        x_c, w_px = x_ego, cfg.nominal_lane_width_px
    delta = float((x_ego - x_c) / (w_px / 2.0))
    if not np.isfinite(delta):
        delta = 0.0
    if return_debug:
        return delta, left_det, right_det, {"x_left": xl, "x_right": xr, "roi": roi,
                                            "n_left": len(left), "n_right": len(right)}
    return delta, left_det, right_det
