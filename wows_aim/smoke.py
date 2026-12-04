"""Measure the horizontal length of the locked target's funnel smoke.

Approach (classical CV, no training data needed):
1. The locked target is found first: a green ring with the red enemy HP bar
   right below it. Without a locked enemy nothing is measured (this is what
   stops false detections on empty sea, islands and clouds).
2. Per-row background = median brightness of that row (sea / sky change
   mostly with height, ships cover a small fraction of a row).
3. Relative darkness = (background - V) / background, blurred. Funnel smoke
   is a large soft dark blob, hull camouflage only yields small bits.
4. Hysteresis: dark cores (> core_rel) seed the smoke, which grows into
   fainter smoke (> dark_rel) but never below the core's bottom, so it does
   not leak down into the hull.
5. The funnel end of the plume is the end that reaches lowest (the plume
   comes down into the funnel). The ship moves away from the trail.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Smoke:
    x0: int
    y0: int
    x1: int
    y1: int
    length_px: float
    clipped: bool
    marker: tuple[int, int] | None
    start: tuple[int, int] = (0, 0)     # funnel end of the plume (frame px)
    direction: int = 0                  # ship heading on screen: -1 left, +1 right
    contour: np.ndarray | None = None   # Nx2 outline in frame px
    mask: np.ndarray | None = None      # grown mask in region coords (debug)
    region: tuple[int, int, int, int] | None = None


def region_rect(shape, cx, cy, s, roi):
    h, w = shape[:2]
    x0, y0, x1, y1 = roi
    a, b = int(max(0, cx + x0 * s)), int(min(w, cx + x1 * s))
    c, d = int(max(0, cy + y0 * s)), int(min(h, cy + y1 * s))
    return a, c, b, d


def _red_bar_px(hsv_full: np.ndarray, mx: int, my: int, s: float) -> int:
    """Red pixels of the enemy HP bar just below a marker ring."""
    H, W = hsv_full.shape[:2]
    y0, y1 = int(max(0, my + 20 * s)), int(min(H, my + 72 * s))
    x0, x1 = int(max(0, mx - 85 * s)), int(min(W, mx + 85 * s))
    if y1 <= y0 or x1 <= x0:
        return 0
    reg = hsv_full[y0:y1, x0:x1]
    h, sat, v = reg[..., 0], reg[..., 1], reg[..., 2]
    return int((((h <= 10) | (h >= 170)) & (sat >= 70) & (v >= 60)).sum())


def find_marker(frame: np.ndarray, cx, cy, s, roi) -> tuple[int, int] | None:
    """Locate the locked enemy's marker: a green ring with a red HP bar
    directly below it. Returns the ring centre in frame px."""
    a, c, b, d = region_rect(frame.shape, cx, cy, s, roi)
    if b - a < 50 or d - c < 50:
        return None
    # Extra rows below the box so the HP bar under a low ring is included.
    d2 = int(min(frame.shape[0], d + 80 * s))
    hsv = cv2.cvtColor(frame[c:d2, a:b], cv2.COLOR_BGR2HSV)
    h, sat, v = hsv[:d - c, :, 0], hsv[:d - c, :, 1], hsv[:d - c, :, 2]
    m = ((h >= 35) & (h <= 95) & (sat >= 50) & (v >= 60)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    best = None
    for i in range(1, n):
        x, y, w, hh, area = st[i]
        if not (30 * s <= w <= 100 * s and 25 * s <= hh <= 100 * s):
            continue
        if abs(w - hh) > 0.4 * max(w, hh):
            continue
        fill = area / float(w * hh)
        if fill > 0.45:          # a ring, not a filled badge
            continue
        mx, my = a + x + w / 2.0, c + y + hh / 2.0
        if abs(mx - cx) < 70 * s and abs(my - cy) < 70 * s:
            continue             # our own crosshair widget
        if my > cy + 60 * s:
            continue             # angle indicator below the crosshair
        red = _red_bar_px(hsv, int(mx - a), int(my - c), s)
        if red < 400 * s * s:
            continue             # not an enemy (or not the locked one)
        cand = (red, int(mx), int(my))
        if best is None or cand > best:
            best = cand
    return (best[1], best[2]) if best else None


def _funnel_end(sm: np.ndarray, s: float, marker_x: float | None, a: int) -> int:
    """-1 if the funnel is at the left end of the plume, +1 if at the right."""
    cols = np.nonzero(sm.any(axis=0))[0]
    x0, x1 = int(cols[0]), int(cols[-1])
    w = x1 - x0 + 1
    k = max(2, int(0.2 * w))
    H = sm.shape[0]
    bottom = H - 1 - np.argmax(sm[::-1, :], axis=0)       # lowest mask row per column
    left = bottom[x0:x0 + k][sm[:, x0:x0 + k].any(axis=0)]
    right = bottom[x1 - k + 1:x1 + 1][sm[:, x1 - k + 1:x1 + 1].any(axis=0)]
    lb = float(np.percentile(left, 80)) if left.size else 0.0
    rb = float(np.percentile(right, 80)) if right.size else 0.0
    if abs(lb - rb) >= 4 * s:
        return -1 if lb > rb else +1
    if marker_x is not None:
        return -1 if abs(marker_x - (a + x0)) <= abs(marker_x - (a + x1)) else +1
    return -1 if lb >= rb else +1


def measure(frame: np.ndarray, cx: float, cy: float, s: float, cfg: dict,
            debug: bool = False, marker: tuple[int, int] | None = None,
            marker_known: bool = False) -> Smoke | None:
    scfg = cfg["smoke"]
    if not marker_known:
        marker = find_marker(frame, cx, cy, s, cfg.get("marker_roi", [-960, -620, 960, 60]))
    if marker is None and scfg.get("require_marker", True):
        return None
    a, c, b, d = region_rect(frame.shape, cx, cy, s, cfg["search_roi"])
    if b - a < 100 or d - c < 50:
        return None
    reg = frame[c:d, a:b]
    hsv = cv2.cvtColor(reg, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32)
    sat = hsv[:, :, 1]

    bg = np.median(v, axis=1, keepdims=True)
    bg = cv2.GaussianBlur(bg, (1, 0), sigmaX=0.1, sigmaY=8 * s)
    rel = (bg - v) / np.maximum(bg, 1.0)
    rel[sat > scfg["max_sat"]] = 0.0
    D = cv2.GaussianBlur(rel, (0, 0), scfg["blur"] * s)

    lo = float(scfg["dark_rel"])
    hi = float(scfg.get("core_rel", lo + 0.07))
    core = (D > hi).astype(np.uint8)
    grow = (D > lo).astype(np.uint8)

    n, lab, st, _ = cv2.connectedComponentsWithStats(core, 8)
    min_area = float(scfg.get("min_core_area", 120)) * s * s
    max_dx = float(scfg.get("max_marker_dx", 300)) * s
    H, W = core.shape

    cands = []
    for i in range(1, n):
        x, y, w, hh, area = st[i]
        if area < min_area or w < 15 * s:
            continue
        gx0, gx1 = a + x, a + x + w
        gyc = c + y + hh / 2.0
        if marker is not None:
            mx, my = marker
            # Smoke sits below the ring, within a few hundred px.
            if gyc < my + 20 * s or gyc > my + 330 * s:
                continue
            dx = 0 if gx0 <= mx <= gx1 else min(abs(mx - gx0), abs(mx - gx1))
            if dx > max_dx:
                continue
            dist = dx
        else:
            dist = 0 if gx0 <= cx <= gx1 else min(abs(cx - gx0), abs(cx - gx1))
            if dist > 450 * s:
                continue
        cands.append((dist, -area, i))
    if not cands:
        return None
    cands.sort()
    seed = cands[0][2]
    x, y, w, hh, _ = st[seed]

    # Grow into faint smoke, but not below the core's bottom (hull) and not
    # far above it.
    y_lo = max(0, int(y - 0.6 * hh - 6 * s))
    y_hi = min(H, int(y + hh + 2 * s))
    band = np.zeros_like(grow)
    band[y_lo:y_hi] = grow[y_lo:y_hi]
    n2, lab2 = cv2.connectedComponents(band, connectivity=8)
    seed_px = lab == seed
    ids = np.unique(lab2[seed_px & (band > 0)])
    ids = ids[ids > 0]
    if ids.size == 0:
        return None
    sm = np.isin(lab2, ids)
    ys, xs = np.nonzero(sm)
    sx0, sx1 = int(xs.min()), int(xs.max())
    sy0, sy1 = int(ys.min()), int(ys.max())
    clipped = sx0 <= 1 or sx1 >= W - 2

    end = _funnel_end(sm, s, None if marker is None else marker[0], a)
    fx = sx0 if end < 0 else sx1
    col = sm[:, fx]
    fy = int(np.nonzero(col)[0].max()) if col.any() else sy1
    # Trail goes away from the funnel, so the ship heads the other way:
    # funnel at the left end  -> trail to the right -> ship moves left.
    direction = -1 if end < 0 else +1

    cnts, _ = cv2.findContours(sm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = None
    if cnts:
        big = max(cnts, key=cv2.contourArea)
        big = cv2.approxPolyDP(big, max(1.0, 1.5 * s), True).reshape(-1, 2)
        contour = big + np.array([a, c])

    return Smoke(
        x0=a + sx0, y0=c + sy0, x1=a + sx1, y1=c + sy1,
        length_px=float(sx1 - sx0 + 1),
        clipped=bool(clipped), marker=marker,
        start=(a + fx, c + fy), direction=direction, contour=contour,
        mask=sm if debug else None, region=(a, c, b, d),
    )
