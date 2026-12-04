"""Always-on-top, draggable HUD plus a click-through drawing layer.

Threads:
- NumberWorker (cfg fps, 3 Hz): OCR of flight time and angle, reticle tick size.
- Tracker (cfg track_fps, 20 Hz): finds the locked target's ring so the aim
  line stays on the ship while the camera moves.
- HotkeyThread: Numpad +/- (smoke length), Numpad 4/6 (heading left/right).
The Tk thread combines them (pipeline.compose) and draws."""
from __future__ import annotations

import ctypes
import os
import threading
import time
import tkinter as tk
import traceback

import cv2

from . import config as config_mod
from . import marks as marks_mod
from .capture import CenterGrabber
from .hotkeys import HotkeyThread
from .pipeline import Analyzer, Result, compose, round_half
from .smoke import find_marker

WDA_EXCLUDEFROMCAPTURE = 0x11
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
# Colour key: pixels of exactly this colour are see-through. Near-black so
# anti-aliased text/line edges blend into a dark outline, not a pink fringe.
KEY = "#010101"

BG = "#11161c"
FG_DIM = "#7f8b96"
FG = "#e8edf2"
FG_LEAD = "#ffd84a"
FG_WARN = "#ff7a6b"


class State:
    """Everything the threads share, guarded by one lock."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.slow: Result | None = None
        self.slow_time = 0.0
        self.ring: tuple[int, int] | None = None
        self.ring_time = 0.0
        self.geom = None                      # (frame_shape, cx, cy, s)
        self.box: dict | None = None          # screen rect of the frames
        self.manual_smoke = 0.0
        self.direction = 0
        self.version = 0                      # bumps on any change worth redrawing
        self.error: str | None = None
        self.snapshot_req = threading.Event()
        self.snapshot_msg: str | None = None
        self.stop_evt = threading.Event()

    # Hotkey callbacks (hotkey thread).
    def smoke_step(self, sign: int):
        step = float(self.cfg.get("manual_step", 0.5))
        top = float(self.cfg.get("manual_max", 10.0))
        with self.lock:
            v = round((self.manual_smoke + sign * step) / step) * step
            self.manual_smoke = min(top, max(0.0, v))
            self.version += 1

    def set_direction(self, d: int):
        with self.lock:
            self.direction = d
            self.version += 1

    def snapshot(self):
        with self.lock:
            ring = self.ring if time.monotonic() - self.ring_time <= 0.5 else None
            s = self.geom[3] if self.geom else 1.0
            return compose(self.slow, ring, s, self.cfg, self.manual_smoke, self.direction), self.version


class NumberWorker(threading.Thread):
    def __init__(self, st: State):
        super().__init__(daemon=True)
        self.st = st

    def run(self):
        st = self.st
        try:
            grabber = CenterGrabber(st.cfg)
            analyzer = Analyzer(st.cfg)
            from . import ocr
            ocr._get_engine()      # load the OCR model up front
            with st.lock:
                st.box = dict(grabber.box)
        except Exception as e:      # pragma: no cover - shown in the HUD
            st.error = f"初始化失败: {e}"
            traceback.print_exc()
            return
        period = 1.0 / max(0.5, float(st.cfg.get("fps", 3)))
        while not st.stop_evt.is_set():
            t0 = time.monotonic()
            try:
                frame, cx, cy, s = grabber.grab()
                want_snap = st.snapshot_req.is_set()
                r = analyzer.process(frame, cx, cy, s, now=t0, debug=want_snap)
                with st.lock:
                    st.slow, st.slow_time = r, t0
                    st.geom = (frame.shape, cx, cy, s)
                    st.error = None
                    st.version += 1
                if want_snap:
                    st.snapshot_req.clear()
                    self._save_snapshot(frame, cx, cy, s)
            except Exception as e:
                st.error = f"{type(e).__name__}: {e}"
                traceback.print_exc()
            self.st.stop_evt.wait(max(0.0, period - (time.monotonic() - t0)))
        grabber.close()

    def _save_snapshot(self, frame, cx, cy, s):
        from .debugviz import annotate
        st = self.st
        ring = find_marker(frame, cx, cy, s, st.cfg.get("marker_roi", [-960, -620, 960, 60]))
        with st.lock:
            r = compose(st.slow, ring, s, st.cfg, st.manual_smoke, st.direction)
        d = os.path.join(config_mod.app_dir(), "debug")
        os.makedirs(d, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        cv2.imwrite(os.path.join(d, f"{stamp}_raw.png"), frame)
        cv2.imwrite(os.path.join(d, f"{stamp}_annotated.png"), annotate(frame, r, cx, cy, s, st.cfg))
        st.snapshot_msg = f"已保存 debug/{stamp}_*.png"


class Tracker(threading.Thread):
    """Finds the locked target's ring many times per second."""

    def __init__(self, st: State):
        super().__init__(daemon=True)
        self.st = st

    def run(self):
        st = self.st
        roi = st.cfg.get("marker_roi", [-960, -620, 960, 60])
        try:
            # Only the marker area: smaller grabs keep the loop fast.
            grabber = CenterGrabber(st.cfg, rois=[roi])
        except Exception as e:
            st.error = f"跟踪初始化失败: {e}"
            return
        period = 1.0 / max(1.0, float(st.cfg.get("track_fps", 20)))
        self.iters = 0
        while not st.stop_evt.is_set():
            t0 = time.monotonic()
            try:
                frame, cx, cy, s = grabber.grab()
                ring = find_marker(frame, cx, cy, s, roi)
                self.iters += 1
                with st.lock:
                    main = st.box
                if ring is not None and main is not None:
                    # Convert to the coordinates of the main frame / draw layer.
                    tb = grabber.box
                    ring = (ring[0] + tb["left"] - main["left"], ring[1] + tb["top"] - main["top"])
                    with st.lock:
                        st.ring, st.ring_time = ring, t0
                        st.version += 1
            except Exception:
                traceback.print_exc()
            st.stop_evt.wait(max(0.0, period - (time.monotonic() - t0)))
        grabber.close()


def _exclude_hwnd(hwnd: int) -> bool:
    try:
        return bool(ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE))
    except Exception:
        return False


def _toplevel_hwnd(widget) -> int:
    u = ctypes.windll.user32
    return u.GetParent(widget.winfo_id()) or widget.winfo_id()


class DrawLayer:
    """A borderless, transparent, click-through window over the analysed
    screen region. Canvas coordinates equal frame coordinates."""

    def __init__(self, root: tk.Tk, alpha: float):
        self.win = tk.Toplevel(root)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.configure(bg=KEY)
        try:
            self.win.attributes("-transparentcolor", KEY)
            self.win.attributes("-alpha", alpha)
        except tk.TclError:
            pass
        self.canvas = tk.Canvas(self.win, bg=KEY, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.win.withdraw()
        self.placed = False
        self.excluded = False

    def place(self, box: dict) -> None:
        self.win.geometry(f"{box['width']}x{box['height']}+{box['left']}+{box['top']}")
        self.win.deiconify()
        self.win.update_idletasks()
        hwnd = _toplevel_hwnd(self.win)
        u = ctypes.windll.user32
        try:
            ex = u.GetWindowLongW(hwnd, GWL_EXSTYLE)
            u.SetWindowLongW(hwnd, GWL_EXSTYLE,
                             ex | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE)
        except Exception:
            pass
        # Must not be captured, or the ring tracker / OCR would see it.
        self.excluded = _exclude_hwnd(hwnd)
        self.placed = True

    def draw(self, mk: list) -> None:
        c = self.canvas
        c.delete("all")
        for m in mk:
            p = m.pts
            if m.kind == "rect":
                c.create_rectangle(*p, outline=m.color, width=m.width, dash=m.dash)
            elif m.kind == "poly":
                c.create_polygon(*p, outline=m.color, width=m.width, fill=m.fill or "")
            elif m.kind == "line":
                c.create_line(*p, fill=m.color, width=m.width, dash=m.dash)
            elif m.kind == "oval":
                c.create_oval(*p, outline=m.color, width=m.width, fill=m.fill or "")
            elif m.kind == "text":
                c.create_text(p[0], p[1], text=m.text, fill=m.color, anchor=m.anchor,
                              font=("Microsoft YaHei UI", -max(10, m.size), "bold"))

    def clear(self) -> None:
        self.canvas.delete("all")

    def destroy(self) -> None:
        try:
            self.win.destroy()
        except tk.TclError:
            pass


class Overlay:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        ocfg = cfg["overlay"]
        self.root = root = tk.Tk()
        root.title("WoWS Aim")
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        try:
            root.attributes("-alpha", float(ocfg.get("alpha", 0.85)))
        except tk.TclError:
            pass
        root.configure(bg=BG)
        root.geometry(f"+{int(ocfg.get('x', 80))}+{int(ocfg.get('y', 200))}")

        fs = int(ocfg.get("font_size", 20))
        big = ("Consolas", fs, "bold")
        mid = ("Consolas", max(9, int(fs * 0.7)), "bold")
        small = ("Microsoft YaHei UI", max(8, fs // 2))
        frm = tk.Frame(root, bg=BG, padx=10, pady=6)
        frm.pack()
        self.vars = {}
        rows = [("ft", "飞行时间", FG, big), ("smoke", "烟长 (+/-)", FG, big),
                ("angle", "敌方角度", FG, big), ("dir", "方向 (4/6)", FG, big),
                ("lead", "提前量", FG_LEAD, big), ("lead_true", "沿航向", FG_DIM, mid)]
        for i, (key, cap, col, font) in enumerate(rows):
            tk.Label(frm, text=cap, bg=BG, fg=FG_DIM, font=small, anchor="w").grid(row=i, column=0, sticky="w", padx=(0, 8))
            v = tk.StringVar(value="--")
            tk.Label(frm, textvariable=v, bg=BG, fg=col, font=font, anchor="e", width=8).grid(row=i, column=1, sticky="e")
            self.vars[key] = v
        self.status = tk.StringVar(value="启动中…")
        tk.Label(frm, textvariable=self.status, bg=BG, fg=FG_DIM, font=small, anchor="w").grid(
            row=len(rows), column=0, columnspan=2, sticky="w")

        self.layer = DrawLayer(root, alpha=float(ocfg.get("draw_alpha", 0.8)))
        self.show_aim = tk.BooleanVar(value=bool(ocfg.get("show_aim", True)))
        self._drawn_version = -1
        self._drawn_any = False

        # Drag anywhere to move; position is saved to config.json.
        for w in [root, frm] + list(frm.winfo_children()):
            w.bind("<ButtonPress-1>", self._start_move)
            w.bind("<B1-Motion>", self._on_move)
            w.bind("<ButtonRelease-1>", self._end_move)
            w.bind("<Button-3>", self._menu)
        self.menu = tk.Menu(root, tearoff=0)
        self.menu.add_checkbutton(label="显示提前量标记", variable=self.show_aim, command=self._toggle_aim)
        self.menu.add_separator()
        self.menu.add_command(label="保存调试截图", command=self._snapshot)
        self.menu.add_command(label="打开程序目录", command=lambda: os.startfile(config_mod.app_dir()))
        self.menu.add_separator()
        self.menu.add_command(label="退出", command=self.quit)

        self.st = st = State(cfg)
        self.numbers = NumberWorker(st)
        self.tracker = Tracker(st)
        self.hotkeys = HotkeyThread({
            "num+": lambda: st.smoke_step(+1),
            "num-": lambda: st.smoke_step(-1),
            "num4": lambda: st.set_direction(-1),
            "num6": lambda: st.set_direction(+1),
        })
        self.numbers.start()
        self.tracker.start()
        self.hotkeys.start()
        root.after(200, self._exclude_from_capture)
        root.after(50, self._refresh)

    # --- window helpers -------------------------------------------------
    def _exclude_from_capture(self):
        """Hide the HUD from screen capture so it never lands inside the
        region we analyse (also hides it from OBS)."""
        if not self.cfg["overlay"].get("exclude_from_capture", True):
            return
        _exclude_hwnd(_toplevel_hwnd(self.root))

    def _start_move(self, e):
        self._dx = e.x_root - self.root.winfo_x()
        self._dy = e.y_root - self.root.winfo_y()

    def _on_move(self, e):
        self.root.geometry(f"+{e.x_root - self._dx}+{e.y_root - self._dy}")

    def _end_move(self, _e):
        self.cfg["overlay"]["x"] = self.root.winfo_x()
        self.cfg["overlay"]["y"] = self.root.winfo_y()
        self._save_cfg()

    def _save_cfg(self):
        try:
            config_mod.save(self.cfg)
        except OSError:
            pass

    def _menu(self, e):
        self.menu.tk_popup(e.x_root, e.y_root)

    def _snapshot(self):
        self.st.snapshot_req.set()

    def _toggle_aim(self):
        self.cfg["overlay"]["show_aim"] = bool(self.show_aim.get())
        self.layer.clear()
        self._drawn_version = -1
        self._save_cfg()

    def quit(self):
        self.st.stop_evt.set()
        self.hotkeys.stop()
        self.layer.destroy()
        self.root.destroy()

    # --- drawing --------------------------------------------------------
    def _update_layer(self, r: Result, version: int) -> str | None:
        st = self.st
        with st.lock:
            box, geom = st.box, st.geom
        if box is None or geom is None:
            return None
        if not self.layer.placed:
            self.layer.place(box)
            self.root.lift()       # keep the HUD above the drawing layer
        if not self.layer.excluded:
            # Drawing over the analysed area without capture exclusion would
            # feed our own drawings back into the tracker.
            self.layer.clear()
            return "无法排除截屏，已关闭画面标记"
        if not self.show_aim.get() or r.center is None:
            if self._drawn_any:
                self.layer.clear()
                self._drawn_any = False
            self._drawn_version = version
            return None
        if version == self._drawn_version:
            return None
        self._drawn_version = version
        self.layer.draw(marks_mod.build(r, geom[3], self.cfg))
        self._drawn_any = True
        return None

    def _refresh(self):
        st = self.st
        now = time.monotonic()
        max_age = float(self.cfg["overlay"].get("draw_max_age", 0.4))
        with st.lock:
            ring = st.ring if now - st.ring_time <= max_age else None
            slow = st.slow if st.slow is not None and now - st.slow_time <= 2.0 else None
            s = st.geom[3] if st.geom else 1.0
            r = compose(slow, ring, s, self.cfg, st.manual_smoke, st.direction)
            version = st.version + (0 if ring is not None else 10 ** 9)
            err = st.error
        warn = None
        try:
            warn = self._update_layer(r, version)
        except Exception as e:
            err = err or f"绘制: {e}"

        self.vars["ft"].set("--" if r.flight_time is None else f"{r.flight_time:.1f} sec")
        self.vars["smoke"].set("x--" if not r.smoke_ticks else f"x{r.smoke_ticks:.1f}")
        self.vars["angle"].set("--" if r.enemy_angle is None else f"{r.enemy_angle}°")
        self.vars["dir"].set({-1: "◀ 左", 1: "右 ▶"}.get(r.direction, "--"))
        self.vars["lead"].set("--" if r.lead is None else f"{round_half(r.lead):.1f}")
        self.vars["lead_true"].set("--" if r.lead_true is None else f"{r.lead_true:.1f}")

        if st.snapshot_msg:
            self._msg, self._msg_until = st.snapshot_msg, now + 3.0
            st.snapshot_msg = None
        if err:
            self.status.set(err[:48])
        elif warn:
            self.status.set(warn)
        elif self.hotkeys.failed:
            self.status.set("热键被占用: " + " ".join(self.hotkeys.failed))
        elif now < getattr(self, "_msg_until", 0.0):
            self.status.set(self._msg)
        elif slow is not None:
            scope = "瞄准镜" if slow.reticle_found else "未开镜"
            lock = "已锁定" if ring is not None else "未锁定"
            self.status.set(f"{scope} · {lock}")
        self.root.after(30, self._refresh)

    def run(self):
        self.root.mainloop()
