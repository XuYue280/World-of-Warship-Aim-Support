"""Frame -> numbers. Independent from screen capture so it can run on
recorded video for testing."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from . import ocr, reticle, smoke


def lead_ticks(flight_time: float, smoke_ticks: float, smoke_seconds: float = 3.6) -> float:
    """Aim lead in reticle ticks: the ship covers one smoke length per
    ``smoke_seconds``, so it moves flight_time / smoke_seconds smoke lengths
    while the shell is in the air."""
    return flight_time / smoke_seconds * smoke_ticks


def round_half(x: float) -> float:
    """Round to the nearest 0.5 (half away from zero)."""
    return float(np.floor(x * 2.0 + 0.5) / 2.0)


def heading_geometry(smoke_ticks: float, flight_time: float, angle_deg: float | None,
                     smoke_seconds: float = 3.6, min_sin: float = 0.2):
    """Trigonometry of the lead.

    angle_deg is the enemy's aspect: 0 = bow pointing at us, 90 = broadside,
    180 = stern towards us. The smoke trail lies along the enemy's heading,
    so on screen we only see its cross component:

        smoke_screen = smoke_true * sin(angle)

    The ship moves (flight_time / smoke_seconds) smoke lengths along its
    heading while the shell flies:

        lead_true   = flight_time / smoke_seconds * smoke_true      (along heading)
        lead_screen = lead_true * sin(angle)                         (along the
                      on-screen extension line, what the crosshair must cover)

    Returns (smoke_true, lead_true, lead_screen); the first two are None
    when the angle is unknown. sin is clamped to ``min_sin`` because near
    bow/stern-on the visible smoke is too short to scale up reliably."""
    lead_screen = flight_time / smoke_seconds * smoke_ticks
    if angle_deg is None:
        return None, None, lead_screen
    sn = max(min_sin, abs(np.sin(np.radians(angle_deg))))
    smoke_true = smoke_ticks / sn
    lead_true = flight_time / smoke_seconds * smoke_true
    # lead_true * sn == lead_screen: projecting back cancels the 1/sin.
    return smoke_true, lead_true, lead_true * sn


@dataclass
class Result:
    flight_time: float | None = None
    smoke_ticks: float | None = None      # on-screen smoke length (ticks)
    smoke_true: float | None = None       # along the enemy heading (ticks)
    lead: float | None = None             # on-screen lead along the extension line (ticks)
    lead_true: float | None = None        # lead along the enemy heading (ticks)
    enemy_angle: int | None = None
    angle_top: int | None = None
    angle_bottom: int | None = None
    tick_px: float | None = None
    reticle_found: bool = False
    smoke: smoke.Smoke | None = None
    ring: tuple[int, int] | None = None   # locked target marker (frame px)
    center: tuple[int, int] | None = None # enemy ship centre (frame px)
    direction: int = 0                    # enemy heading on screen: -1 left, +1 right
    manual_smoke: bool = False
    aim: tuple[int, int] | None = None    # where to put the crosshair (frame px)
    ms: float = 0.0
    extra: dict = field(default_factory=dict)


class Analyzer:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._smoke_hist: deque = deque(maxlen=max(1, int(cfg.get("smooth_n", 3))))
        self._ft_hist: deque = deque(maxlen=3)
        self._angle_hist: deque = deque(maxlen=3)

    def reset(self):
        self._smoke_hist.clear()
        self._ft_hist.clear()
        self._ft_acc = None
        self._angle_hist.clear()

    def _stable_angle(self, a: int | None, now: float) -> int | None:
        if a is not None:
            self._angle_hist.append((now, a))
            return a
        recent = [v for t, v in self._angle_hist if now - t < 1.0]
        return recent[-1] if recent else None

    def _stable_ft(self, ft: float | None, now: float) -> float | None:
        """Drop one-off OCR glitches: a reading that jumps far from the
        previous one must be seen twice in a row before it is accepted."""
        acc = getattr(self, "_ft_acc", None)          # (time, accepted value)
        if acc is not None and now - acc[0] > 2.0:
            acc = None
        if ft is None:
            # Hold the last value briefly: OCR misses single frames when a
            # ship or splash passes behind the text.
            return acc[1] if acc is not None and now - acc[0] < 1.0 else None
        raw_prev = [v for t, v in self._ft_hist if now - t <= 1.1]
        self._ft_hist.append((now, ft))
        if acc is None or abs(ft - acc[1]) <= 1.5 or (raw_prev and abs(ft - raw_prev[-1]) <= 0.3):
            # Small change, or a jump (new target) read twice in a row.
            self._ft_acc = (now, ft)
            return ft
        return acc[1]

    def process(self, frame: np.ndarray, cx: float, cy: float, s: float,
                now: float | None = None, debug: bool = False,
                read_angles: bool = True) -> Result:
        cfg = self.cfg
        t0 = time.perf_counter()
        now = time.monotonic() if now is None else now
        r = Result()

        ft = ocr.read_flight_time(frame, cx, cy, s, cfg["flight_time_roi"])
        r.flight_time = self._stable_ft(ft, now)
        if read_angles:
            r.angle_top = ocr.read_int(frame, cx, cy, s, cfg["angle_roi_top"])
            r.angle_bottom = ocr.read_int(frame, cx, cy, s, cfg["angle_roi_bottom"])

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ret = reticle.detect(gray, cx, cy, s) if cfg.get("auto_tick", True) else None
        r.reticle_found = ret is not None
        tick = ret.tick_px if ret is not None else float(cfg["tick_px"]) * s
        r.tick_px = tick

        sm = None
        auto = cfg.get("smoke_mode", "manual") == "auto"
        if auto and (r.reticle_found or not cfg.get("auto_tick", True)):
            sm = smoke.measure(frame, cx, cy, s, cfg, debug=debug)
        r.smoke = sm
        val = None
        if sm is not None and not sm.clipped and tick > 0:
            val = sm.length_px / tick * float(cfg["smoke"].get("scale", 1.0))
            if val < float(cfg["smoke"].get("min_ticks", 0.3)):
                val = None
        if val is not None:
            self._smoke_hist.append((now, val))
        recent = [v for t, v in self._smoke_hist if now - t < 1.5]
        if val is None and not recent:
            r.smoke_ticks = None
        else:
            r.smoke_ticks = float(np.median(recent)) if recent else val

        badge = r.angle_bottom if cfg.get("enemy_angle_badge", "bottom") == "bottom" else r.angle_top
        r.enemy_angle = self._stable_angle(badge, now)

        if r.flight_time is not None and r.smoke_ticks is not None:
            r.smoke_true, r.lead_true, r.lead = heading_geometry(
                r.smoke_ticks, r.flight_time, r.enemy_angle,
                float(cfg.get("smoke_seconds", 3.6)), float(cfg.get("min_sin", 0.2)))
            if sm is not None and sm.direction != 0 and tick > 0:
                # Extension line starts at the funnel (taken as ship centre)
                # and runs in the heading direction for `lead` ticks.
                ax = sm.start[0] + sm.direction * r.lead * tick
                r.aim = (int(round(ax)), int(sm.start[1]))
        r.ms = (time.perf_counter() - t0) * 1000.0
        return r


def ship_center(ring: tuple[int, int], s: float, cfg: dict) -> tuple[int, int]:
    """The marker ring floats a fixed distance above the ship at max scope
    zoom and is horizontally centred on it."""
    return int(ring[0]), int(round(ring[1] + float(cfg.get("ship_center_dy", 185)) * s))


def compose(slow: Result | None, ring: tuple[int, int] | None, s: float, cfg: dict,
            manual_smoke: float | None = None, direction: int = 0) -> Result:
    """Combine the slow numbers (flight time, angle, tick size; 3 Hz) with the
    fast ring position (20 Hz) and the player's manual inputs.

    The extension line starts at the ship centre and runs in the heading
    direction for ``lead`` ticks, so it moves with the locked ship rather
    than with the crosshair."""
    r = replace(slow) if slow is not None else Result()
    r.ring = ring
    manual = cfg.get("smoke_mode", "manual") != "auto"
    r.manual_smoke = manual
    if manual:
        r.smoke_ticks = manual_smoke if manual_smoke else None
        r.smoke_true = r.lead_true = r.lead = r.aim = None
        r.direction = direction
    else:
        r.direction = direction or (r.smoke.direction if r.smoke is not None else 0)
    if r.flight_time is not None and r.smoke_ticks:
        r.smoke_true, r.lead_true, r.lead = heading_geometry(
            r.smoke_ticks, r.flight_time, r.enemy_angle,
            float(cfg.get("smoke_seconds", 3.6)), float(cfg.get("min_sin", 0.2)))
    r.center = ship_center(ring, s, cfg) if ring is not None else None
    r.aim = None
    tick = r.tick_px if r.tick_px else float(cfg["tick_px"]) * s
    if r.center is not None and r.lead is not None and r.direction:
        r.aim = (int(round(r.center[0] + r.direction * r.lead * tick)), r.center[1])
    return r
