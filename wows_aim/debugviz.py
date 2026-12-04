"""Draw what the analyser saw, for debugging and calibration. Uses the same
marks as the live overlay (marks.build) plus the raw ROI boxes."""
from __future__ import annotations

import cv2
import numpy as np

from . import marks as marks_mod
from .pipeline import Result, round_half


def _bgr(hex_color: str):
    h = hex_color.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


def draw_marks(vis: np.ndarray, mk: list) -> None:
    overlay = vis.copy()
    for m in mk:
        col = _bgr(m.color)
        p = [int(round(v)) for v in m.pts]
        if m.kind == "rect":
            cv2.rectangle(vis, (p[0], p[1]), (p[2], p[3]), col, m.width)
        elif m.kind == "poly":
            pts = np.array(p, np.int32).reshape(-1, 1, 2)
            if m.fill:
                cv2.fillPoly(overlay, [pts], _bgr(m.fill))
            cv2.polylines(vis, [pts], True, col, m.width)
        elif m.kind == "line":
            pts = np.array(p, np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts], False, col, m.width)
        elif m.kind == "oval":
            c = ((p[0] + p[2]) // 2, (p[1] + p[3]) // 2)
            ax = (max(1, (p[2] - p[0]) // 2), max(1, (p[3] - p[1]) // 2))
            cv2.ellipse(vis, c, ax, 0, 0, 360, col, -1 if m.fill else m.width)
        elif m.kind == "text" and m.text.isascii():
            cv2.putText(vis, m.text, (p[0] - 8 * len(m.text) // 2, p[1]), cv2.FONT_HERSHEY_SIMPLEX,
                        m.size / 22.0, (0, 0, 0), 4)
            cv2.putText(vis, m.text, (p[0] - 8 * len(m.text) // 2, p[1]), cv2.FONT_HERSHEY_SIMPLEX,
                        m.size / 22.0, col, 2)
    cv2.addWeighted(overlay, 0.35, vis, 0.65, 0, dst=vis)


def annotate(frame: np.ndarray, r: Result, cx: float, cy: float, s: float, cfg: dict) -> np.ndarray:
    vis = cv2.convertScaleAbs(frame, alpha=1.2, beta=5)
    for key, col in (("flight_time_roi", (0, 255, 255)), ("angle_roi_top", (255, 0, 255)),
                     ("angle_roi_bottom", (255, 0, 255))):
        x0, y0, x1, y1 = cfg[key]
        cv2.rectangle(vis, (int(cx + x0 * s), int(cy + y0 * s)), (int(cx + x1 * s), int(cy + y1 * s)), col, 1)
    if r.reticle_found and r.tick_px:
        for k in range(-12, 13):
            x = int(round(cx + k * r.tick_px))
            cv2.line(vis, (x, int(cy - 30 * s)), (x, int(cy - 14 * s)), (0, 255, 0), 1)
    sm = r.smoke
    if sm is not None and sm.contour is not None:      # auto smoke mode only
        cv2.polylines(vis, [sm.contour.reshape(-1, 1, 2).astype(np.int32)], True, (80, 255, 60), 1)
    if r.ring is not None:
        cv2.circle(vis, tuple(int(v) for v in r.ring), int(38 * s), (80, 255, 60), 2)
    draw_marks(vis, marks_mod.build(r, s, cfg))

    def fmt(v, f):
        return "--" if v is None else f.format(v)

    lines = [
        f"ft {fmt(r.flight_time, '{:.1f} sec')}   angle {fmt(r.enemy_angle, '{}deg')}"
        f"   dir {({-1: 'left', 1: 'right'}).get(r.direction, '--')}",
        f"smoke {fmt(r.smoke_ticks, 'x{:.2f}')}   true {fmt(r.smoke_true, 'x{:.2f}')}",
        f"lead {fmt(None if r.lead is None else round_half(r.lead), '{:.1f}')} (raw {fmt(r.lead, '{:.2f}')})"
        f"   along heading {fmt(r.lead_true, '{:.2f}')}",
        f"tick {fmt(r.tick_px, '{:.1f}')}px  badges {r.angle_top}/{r.angle_bottom}  {r.ms:.0f}ms",
    ]
    x0 = int(max(10, cx - 900 * s))
    y0 = int(max(40, cy - 300 * s))
    for i, t in enumerate(lines):
        cv2.putText(vis, t, (x0, y0 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 4)
        cv2.putText(vis, t, (x0, y0 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
    return vis
