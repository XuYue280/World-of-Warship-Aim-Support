"""Drawing primitives for the on-screen aim marks, in frame px.

Shared by the Tk draw layer (live) and debugviz (screenshots / video tests),
so what you see in a debug image is what the overlay draws in game."""
from __future__ import annotations

from dataclasses import dataclass

from .pipeline import Result, round_half

YELLOW = "#ffd84a"
YELLOW_DIM = "#c9a93a"


@dataclass
class Mark:
    kind: str                 # rect | poly | line | oval | text
    pts: list                 # flat [x0, y0, x1, y1, ...]
    color: str
    width: int = 2
    dash: tuple | None = None
    fill: str | None = None
    text: str = ""
    size: int = 14
    anchor: str = "center"


def build(r: Result, s: float, cfg: dict) -> list[Mark]:
    """Ship centre dot and an extension line through it with a lead bar at
    each end. Everything hangs off the locked ring, so it follows the ship.
    The heading is not known, so both sides are marked; the player uses the
    one in front of the ship."""
    out: list[Mark] = []
    if r.center is None or r.ring is None:
        return out
    w = max(2, int(round(2 * s)))
    cx, cy = r.center
    ry = r.ring[1]
    dot = 5 * s
    out.append(Mark("oval", [cx - dot, cy - dot, cx + dot, cy + dot], YELLOW, w, fill=YELLOW))

    if not r.smoke_ticks:
        fs = max(11, int(14 * s))
        out.append(Mark("text", [cx, cy + 22 * s], YELLOW_DIM, text="小键盘 + 输入烟长", size=fs))
        return out
    if len(r.aims) != 2 or r.lead is None:
        return out

    (lx, _), (rx, _) = r.aims
    out.append(Mark("line", [lx, cy, rx, cy], YELLOW, w, dash=(10, 5)))
    b0, b1 = cfg.get("ship_bar", [115, 235])
    top, bot = ry + b0 * s, ry + b1 * s
    bw = max(2, int(3 * s))
    k = 9 * s
    label = f"{round_half(r.lead):.1f}"
    for ax in (lx, rx):
        out.append(Mark("line", [ax, top, ax, bot], YELLOW, bw))
        out.append(Mark("line", [ax - k, top - k, ax, top, ax + k, top - k], YELLOW, bw))
        out.append(Mark("text", [ax, top - k - 14 * s], YELLOW, text=label, size=max(12, int(16 * s))))
    return out
