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
    """Ship centre dot, extension line along the heading, and the lead bar.
    Everything hangs off the locked ring, so it follows the ship."""
    out: list[Mark] = []
    if r.center is None or r.ring is None:
        return out
    w = max(2, int(round(2 * s)))
    cx, cy = r.center
    ry = r.ring[1]
    dot = 5 * s
    out.append(Mark("oval", [cx - dot, cy - dot, cx + dot, cy + dot], YELLOW, w, fill=YELLOW))

    fs = max(11, int(14 * s))
    if not r.smoke_ticks:
        out.append(Mark("text", [cx, cy + 22 * s], YELLOW_DIM, text="小键盘 + 输入烟长", size=fs))
        return out
    if not r.direction:
        out.append(Mark("text", [cx, cy + 22 * s], YELLOW_DIM, text="◀ 4    6 ▶", size=fs))
        return out
    if r.aim is None or r.lead is None:
        return out

    ax, ay = r.aim
    out.append(Mark("line", [cx, cy, ax, ay], YELLOW, w, dash=(10, 5)))
    b0, b1 = cfg.get("ship_bar", [115, 235])
    top, bot = ry + b0 * s, ry + b1 * s
    bw = max(2, int(3 * s))
    out.append(Mark("line", [ax, top, ax, bot], YELLOW, bw))
    k = 9 * s
    out.append(Mark("line", [ax - k, top - k, ax, top, ax + k, top - k], YELLOW, bw))
    out.append(Mark("text", [ax, top - k - 14 * s], YELLOW, text=f"{round_half(r.lead):.1f}",
                    size=max(12, int(16 * s))))
    return out
