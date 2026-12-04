"""Grab only the central part of the game screen with mss."""
from __future__ import annotations

import ctypes

import numpy as np


def make_dpi_aware() -> None:
    """Use physical pixels on scaled Windows displays (125%, 150% ...)."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


class CenterGrabber:
    """Captures a box around the crosshair. Returns (bgr, cx, cy, scale)
    where (cx, cy) is the crosshair in the returned image's coordinates."""

    def __init__(self, cfg: dict, rois: list | None = None):
        """rois: boxes (reference px around the crosshair) to cover; by
        default everything the analyser reads."""
        import mss
        self.cfg = cfg
        self.rois = rois
        self.sct = mss.mss()
        self.update_geometry()

    def update_geometry(self) -> None:
        cfg = self.cfg
        mons = self.sct.monitors
        idx = int(cfg.get("monitor", 1))
        mon = mons[idx] if 0 < idx < len(mons) else mons[1]
        self.scale = mon["height"] / float(cfg.get("ref_height", 1440))
        s = self.scale
        ox, oy = cfg.get("center_offset", [0, 0])
        ccx = mon["width"] / 2.0 + ox * s
        ccy = mon["height"] / 2.0 + oy * s
        # Union of everything we read, in reference px around the crosshair.
        boxes = self.rois or [cfg["search_roi"], cfg.get("marker_roi", [-960, -620, 960, 60]),
                              cfg["flight_time_roi"], cfg["angle_roi_top"], cfg["angle_roi_bottom"]]
        x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
        x1 = max(b[2] for b in boxes); y1 = max(b[3] for b in boxes)
        L = int(max(0, ccx + x0 * s)); T = int(max(0, ccy + y0 * s))
        R = int(min(mon["width"], ccx + x1 * s)); B = int(min(mon["height"], ccy + y1 * s))
        self.box = {"left": mon["left"] + L, "top": mon["top"] + T, "width": R - L, "height": B - T}
        self.cx = ccx - L
        self.cy = ccy - T

    def grab(self):
        shot = self.sct.grab(self.box)
        img = np.asarray(shot)[:, :, :3]          # BGRA -> BGR (view)
        return np.ascontiguousarray(img), self.cx, self.cy, self.scale

    def close(self) -> None:
        try:
            self.sct.close()
        except Exception:
            pass
