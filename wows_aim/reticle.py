"""Detect the scope reticle's horizontal tick ruler and its tick spacing."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Reticle:
    line_y: int          # row of the ruler line (frame coords)
    tick_px: float       # spacing between ticks in px
    score: float         # tick comb contrast (diagnostic)


def detect(gray: np.ndarray, cx: float, cy: float, s: float) -> Reticle | None:
    """Find the ruler line near the crosshair row and fit its tick spacing.

    ``gray`` is a full frame (or crop) and (cx, cy) the crosshair in it.
    Returns None when no reticle ruler is visible (scope closed)."""
    h, w = gray.shape
    x0 = int(max(0, cx - 940 * s))
    x1 = int(min(w, cx + 940 * s))
    if x1 - x0 < 200 * s:
        return None
    ya = int(max(4, cy - 12 * s))
    yb = int(min(h - 4, cy + 8 * s))
    g = gray.astype(np.float32)

    # 1) Ruler line: a thin bright row with darker outline above and below.
    best_y, best_sc = -1, 0.0
    d = max(2, int(round(3 * s)))
    for y in range(ya, yb):
        row = g[y, x0:x1]
        nb = 0.5 * (g[y - d, x0:x1] + g[y + d, x0:x1])
        sc = float(np.median(row - nb))
        if sc > best_sc:
            best_y, best_sc = y, sc
    if best_y < 0 or best_sc < 10:
        return None
    # The line can be 2 px thick; take the top-most row of it.
    if best_y - 1 >= ya:
        row = g[best_y - 1, x0:x1]
        nb = 0.5 * (g[best_y - 1 - d, x0:x1] + g[best_y - 1 + d, x0:x1])
        if float(np.median(row - nb)) > 0.6 * best_sc:
            best_y -= 1

    # 2) Ticks rise above the line: column profile of a band just above it.
    t0 = int(best_y - 9 * s)
    t1 = int(best_y - 2 * s)
    if t0 < 0 or t1 <= t0:
        return None
    band = g[t0:t1, x0:x1]
    col = band.mean(axis=0).astype(np.float32)
    k = max(5, int(round(9 * s)) | 1)
    base = cv2.blur(cv2.medianBlur(np.ascontiguousarray(col.reshape(1, -1)), 5), (k, 1)).ravel()
    base = np.minimum(base, cv2.medianBlur(np.ascontiguousarray(col.reshape(1, -1)), 5).ravel())
    prof = np.clip(col - base, 0, None)
    # Widen peaks by 1 px each side to tolerate sub-pixel tick positions.
    prof = np.maximum(prof, np.maximum(np.roll(prof, 1), np.roll(prof, -1)))

    xc = cx - x0
    n = prof.size
    best = []
    for sp in np.arange(35 * s, 200 * s, 0.1 * max(s, 0.5)):
        ks = np.arange(1, int((n) / sp) + 1)
        pos = np.concatenate([xc + ks * sp, xc - ks * sp])
        pos = np.round(pos).astype(int)
        pos = pos[(pos >= 0) & (pos < n)]
        if pos.size < 4:
            continue
        best.append((float(prof[pos].mean()), float(sp)))
    if not best:
        return None
    top = max(b[0] for b in best)
    bg = float(np.median(prof)) + 1e-3
    if top < 8 or top < 3 * bg:
        return None
    # Smallest spacing that is (almost) as good as the best one: rejects the
    # 2x / 3x harmonics, which score the same as the true spacing.
    for sc, sp in sorted(best, key=lambda b: b[1]):
        if sc >= 0.85 * top:
            # Local refine around sp.
            cand = [(c, p) for c, p in best if abs(p - sp) < 1.0 * s]
            sc2, sp2 = max(cand)
            return Reticle(line_y=int(best_y), tick_px=sp2, score=sc2)
    return None
