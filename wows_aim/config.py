"""Configuration: all pixel geometry is expressed in *reference* pixels for a
2560x1440 screen and relative to the crosshair centre. At runtime everything is
multiplied by ``scale = screen_height / ref_height``."""
from __future__ import annotations

import copy
import json
import os
import sys

DEFAULTS: dict = {
    "ref_height": 1440,
    # Monitor index for mss (1 = primary monitor).
    "monitor": 1,
    # Crosshair offset from the monitor centre, in reference px.
    "center_offset": [0, 0],
    # Number refreshes per second (OCR of flight time / angle, tick size).
    "fps": 3,
    # Locked-target tracking per second (keeps the aim line on the ship).
    "track_fps": 20,
    # "manual": smoke length entered with Numpad +/-; "auto": image detection.
    "smoke_mode": "manual",
    # Manual smoke length step (ticks) and upper limit.
    "manual_step": 0.5,
    "manual_max": 10.0,
    # Ship centre below the locked marker ring (reference px, max zoom), and
    # the vertical span of the lead bar below the ring.
    "ship_center_dy": 185,
    "ship_bar": [115, 235],
    # [x0, y0, x1, y1] relative to the crosshair centre, reference px.
    "flight_time_roi": [-102, 14, -46, 42],
    # Angle badges below the crosshair (not displayed yet, reserved for later).
    "angle_roi_top": [-13, 138, 13, 154],
    "angle_roi_bottom": [-16, 250, 16, 266],
    # Region searched for the reticle and for smoke.
    "search_roi": [-960, -360, 960, 140],
    # Region searched for the locked-target marker (green ring).
    "marker_roi": [-960, -620, 960, 60],
    # Reticle tick spacing fallback (px at 1440p, max scope zoom). Used when
    # auto detection fails. Detected spacing is used whenever available.
    "tick_px": 94.4,
    "auto_tick": True,
    "smoke": {
        # Minimum relative darkness (fraction of the row background) for smoke.
        "dark_rel": 0.10,
        # Darkness of the smoke core that seeds the detection.
        "core_rel": 0.17,
        # Gaussian blur sigma (reference px) before thresholding.
        "blur": 2.5,
        # Ignore pixels more saturated than this (HUD colours, fire, markers).
        "max_sat": 110,
        # Minimum smoke length to report (ticks).
        "min_ticks": 0.3,
        # Multiply the measured length by this factor (personal calibration).
        "scale": 1.0,
        # Only measure smoke under a locked enemy (green ring + red HP bar).
        "require_marker": True,
        # Max horizontal gap between the ring and the smoke (reference px).
        "max_marker_dx": 300,
        # Minimum area of the dark smoke core (reference px^2).
        "min_core_area": 120,
    },
    # Seconds the smoke reaches before fading (game constant).
    "smoke_seconds": 3.6,
    # Median filter over the last N smoke readings.
    "smooth_n": 3,
    # Which angle badge under the crosshair is the enemy's aspect angle
    # ("bottom" = grey ship silhouette, "top" = coloured sector).
    "enemy_angle_badge": "bottom",
    # sin(angle) is clamped to this to avoid blowing up near bow/stern-on.
    "min_sin": 0.2,
    "overlay": {
        "x": 80,
        "y": 200,
        "font_size": 20,
        "alpha": 0.85,
        "exclude_from_capture": True,
        # Drawing layer over the game (click-through, hidden from capture):
        # ship centre, extension line and lead mark (yellow).
        "show_aim": True,
        "draw_alpha": 0.8,
        # Hide drawings when the ring has not been seen for this long (s).
        "draw_max_age": 0.4,
    },
}


def app_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


CONFIG_PATH = os.path.join(app_dir(), "config.json")


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load(path: str = CONFIG_PATH) -> dict:
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return _merge(DEFAULTS, json.load(f))
        except (OSError, ValueError):
            pass
    return copy.deepcopy(DEFAULTS)


def save(cfg: dict, path: str = CONFIG_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
