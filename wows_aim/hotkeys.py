"""Global hotkeys via Win32 RegisterHotKey (works while the game has focus).

Registered keys are consumed by this program, so the game does not see
them. Numpad 4/6 only exist as such while NumLock is on."""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import threading

WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
MOD_NOREPEAT = 0x4000

VK = {
    "num+": 0x6B,   # VK_ADD
    "num-": 0x6D,   # VK_SUBTRACT
    "num4": 0x64,   # VK_NUMPAD4
    "num6": 0x66,   # VK_NUMPAD6
}


class HotkeyThread(threading.Thread):
    def __init__(self, bindings: dict[str, callable]):
        """bindings: {"num+": fn, ...}; callbacks run on this thread."""
        super().__init__(daemon=True)
        self.bindings = bindings
        self.failed: list[str] = []
        self._tid = None
        self._ready = threading.Event()

    def run(self):
        u = ctypes.windll.user32
        k32 = ctypes.windll.kernel32
        self._tid = k32.GetCurrentThreadId()
        ids = {}
        for i, (name, fn) in enumerate(self.bindings.items(), start=1):
            if u.RegisterHotKey(None, i, MOD_NOREPEAT, VK[name]):
                ids[i] = fn
            else:
                self.failed.append(name)
        self._ready.set()
        msg = wt.MSG()
        while u.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_HOTKEY and msg.wParam in ids:
                try:
                    ids[msg.wParam]()
                except Exception:
                    pass
        for i in ids:
            u.UnregisterHotKey(None, i)

    def wait_ready(self, timeout: float = 2.0) -> None:
        self._ready.wait(timeout)

    def stop(self):
        if self._tid:
            ctypes.windll.user32.PostThreadMessageW(self._tid, WM_QUIT, 0, 0)
