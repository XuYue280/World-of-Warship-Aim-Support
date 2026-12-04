"""Read the HUD numbers (shell flight time, angle badges) with RapidOCR
(PaddleOCR models on ONNX Runtime, open source, CPU)."""
from __future__ import annotations

import re

import cv2
import numpy as np

_engine = None


def _get_engine():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _engine = RapidOCR()
    return _engine


def crop_rel(frame: np.ndarray, cx: float, cy: float, s: float, roi) -> np.ndarray | None:
    x0, y0, x1, y1 = roi
    h, w = frame.shape[:2]
    a, b = int(round(cx + x0 * s)), int(round(cx + x1 * s))
    c, d = int(round(cy + y0 * s)), int(round(cy + y1 * s))
    a, b, c, d = max(0, a), min(w, b), max(0, c), min(h, d)
    if b - a < 4 or d - c < 4:
        return None
    return frame[c:d, a:b]


def _prep(roi: np.ndarray, s: float) -> np.ndarray:
    # Normalise to ~34 px text height, which suits the recognition model.
    fx = 3.0 / max(s, 0.25)
    g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    g = cv2.resize(g, None, fx=fx, fy=fx, interpolation=cv2.INTER_CUBIC)
    # Stretch contrast: HUD text is the brightest thing in the box.
    lo, hi = np.percentile(g, 5), np.percentile(g, 99.5)
    if hi - lo > 10:
        g = np.clip((g.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    g = cv2.copyMakeBorder(g, 8, 8, 12, 12, cv2.BORDER_REPLICATE)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def _rec(img: np.ndarray) -> tuple[str, float]:
    res, _ = _get_engine()(img, use_det=False, use_cls=False, use_rec=True)
    if not res:
        return "", 0.0
    txt, conf = res[0][0], float(res[0][1])
    return txt, conf


_FT_RE = re.compile(r"(\d{1,2})(?:[.,·:](\d))?\s*[sS5秒]")
_FT_RE_LOOSE = re.compile(r"(\d{1,2})(?:[.,·:](\d))?")


def read_flight_time(frame, cx, cy, s, roi) -> float | None:
    img = crop_rel(frame, cx, cy, s, roi)
    if img is None:
        return None
    txt, conf = _rec(_prep(img, s))
    if conf < 0.5:
        return None
    return parse_flight_time(txt)


def parse_flight_time(txt: str) -> float | None:
    """The game shows "X.Y s" below 10 s and whole seconds ("NN s") from
    10 s up. Using that format drops stray digits OCR picks up from the
    background (e.g. "19.55" for "9.5 s")."""
    t = txt.replace(" ", "")
    m = re.search(r"(\d)[.,·:](\d)", t)
    if m:
        val = float(f"{m.group(1)}.{m.group(2)}")
    else:
        m = _FT_RE.search(t) or re.search(r"(\d{2})", t)
        if not m:
            return None
        val = float(m.group(1)[-2:])
    if not (0.5 <= val <= 40.0):
        return None
    return val


def read_int(frame, cx, cy, s, roi, lo=0, hi=180) -> int | None:
    img = crop_rel(frame, cx, cy, s, roi)
    if img is None:
        return None
    txt, conf = _rec(_prep(img, s))
    if conf < 0.6:
        return None
    m = re.search(r"\d{1,3}", txt)
    if not m:
        return None
    v = int(m.group(0))
    return v if lo <= v <= hi else None
