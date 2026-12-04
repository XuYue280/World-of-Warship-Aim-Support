"""Run the recognition pipeline on a recorded video and write annotated frames.

Example (OBS recorded a 1920x1080 top-left crop of a 2560x1440 screen, so the
crosshair sits at 1280,720 in the video):

    python tools/test_video.py video.mp4 --center 1280 720 --step 1 --out out_dir
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wows_aim import config  # noqa: E402
from wows_aim.debugviz import annotate  # noqa: E402
from wows_aim.pipeline import Analyzer, compose, round_half  # noqa: E402
from wows_aim.smoke import find_marker  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--center", nargs=2, type=float, default=None, help="crosshair x y in video px")
    ap.add_argument("--scale", type=float, default=None, help="screen_height/1440 (default 1.0)")
    ap.add_argument("--step", type=float, default=1.0, help="seconds between analysed frames")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--times", type=float, nargs="*", default=None)
    ap.add_argument("--out", default="video_test_out")
    ap.add_argument("--crop", action="store_true", help="save only the central region")
    ap.add_argument("--smoke", type=float, default=0.0, help="simulated manual smoke length (ticks)")
    ap.add_argument("--dir", type=int, default=0, choices=[-1, 0, 1], help="simulated heading -1 left / 1 right")
    args = ap.parse_args()

    cfg = config.load()
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {args.video}")
    W, H = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(cap.get(cv2.CAP_PROP_FPS), 1)
    cx, cy = args.center if args.center else (W / 2, H / 2)
    s = args.scale if args.scale else 1.0
    os.makedirs(args.out, exist_ok=True)
    an = Analyzer(cfg)

    times = args.times if args.times else list(np.arange(args.start, args.end or dur, args.step))
    rows = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if not ok:
            break
        r = an.process(f, cx, cy, s, now=t, debug=True)
        ring = find_marker(f, cx, cy, s, cfg.get("marker_roi", [-960, -620, 960, 60]))
        r = compose(r, ring, s, cfg, args.smoke, args.dir)
        vis = annotate(f, r, cx, cy, s, cfg)
        if args.crop:
            a, c, b, d = (int(max(0, cx - 960 * s)), int(max(0, cy - 380 * s)),
                          int(min(W, cx + 960 * s)), int(min(H, cy + 300 * s)))
            vis = np.ascontiguousarray(vis[c:d, a:b])
            for i, txt in enumerate([f"t={t:.1f}"]):
                cv2.putText(vis, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imwrite(os.path.join(args.out, f"t{t:06.1f}.jpg"), vis)
        rows.append([f"{t:.1f}", r.flight_time, None if r.smoke_ticks is None else round(r.smoke_ticks, 2),
                     None if r.lead is None else round(r.lead, 2),
                     None if r.lead is None else round_half(r.lead),
                     None if r.tick_px is None else round(r.tick_px, 1), r.angle_top, r.angle_bottom,
                     None if r.smoke is None else int(r.smoke.length_px),
                     None if r.smoke is None else r.smoke.clipped, round(r.ms)])
        print(*rows[-1], sep="\t", flush=True)
    with open(os.path.join(args.out, "results.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "flight_time", "smoke_ticks", "lead", "lead_disp", "tick_px",
                    "angle_top", "angle_bottom", "smoke_px", "clipped", "ms"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
