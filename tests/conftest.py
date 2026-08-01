"""Shared fixtures.

main.py sits at the repo root and imports with no side effects (no camera, no
window), so the tests import it directly and call into it. Anything that needs
the frame loop goes through run_headless, which stubs capture, display and
mediapipe so the real loop can run on synthetic input.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main as _main  # noqa: E402

_MUTABLE_GLOBALS = ("SIZE_MULT", "DOT_CELL", "TILT_ON", "PAUSED",
                    "PALETTE_SHIFT", "PALETTE_TARGET")


@pytest.fixture
def m():
    """The module under test, with its mutable globals restored afterwards."""
    saved = {name: getattr(_main, name) for name in _MUTABLE_GLOBALS}
    yield _main
    for name, value in saved.items():
        setattr(_main, name, value)
    _main._dist_cache.clear()


def synth_frame(seed=0, w=None, h=None):
    """Deterministic stand-in for a webcam frame, with structure at several
    scales so the styling has something to bite on."""
    w = w or _main.FRAME_W
    h = h or _main.FRAME_H
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = (128 + 60 * np.sin(xx / 90.0 + seed * 0.3) + 40 * np.cos(yy / 55.0)
            + 25 * np.sin((xx + yy) / 33.0))
    img = np.empty((h, w, 3), dtype=np.uint8)
    for c in range(3):
        img[:, :, c] = np.clip(base + 18 * c, 0, 255).astype(np.uint8)
    return img


# --- fake mediapipe --------------------------------------------------------
# Landmark ids the tracker actually reads: 0 wrist, 9 middle MCP (palm size),
# the five tips (4, 8, 12, 16, 20) and their pip/ip joints (3, 6, 10, 14, 18).
# Fingers are laid out as a fan from the wrist so that an extended tip really
# is farther from the wrist than its own middle joint, which is what
# count_extended measures.
_FAN_DEG = (-55.0, -18.0, 0.0, 15.0, 32.0)
_MCP, _PIP, _DIP = 0.10, 0.16, 0.20
_TIP_OPEN, _TIP_CURLED = 0.26, 0.12


class _Landmark:
    __slots__ = ("x", "y", "z")

    def __init__(self, x, y, z=0.0):
        self.x, self.y, self.z = float(x), float(y), float(z)


def fake_landmarks(cx=0.5, cy=0.45, spread=1.0, extended=True):
    """21 normalized landmarks in mediapipe order for one hand."""
    wrist = np.array([cx, cy + _MCP], dtype=np.float64)
    lms = [_Landmark(*wrist)]
    tip_r = _TIP_OPEN if extended else _TIP_CURLED
    for deg in _FAN_DEG:
        th = np.radians(deg * spread)
        d = np.array([np.sin(th), -np.cos(th)])
        for r in (_MCP, _PIP, _DIP, tip_r):
            lms.append(_Landmark(*(wrist + d * r)))
    return lms


class _Handedness:
    def __init__(self, label):
        self.classification = [type("C", (), {"label": label, "score": 0.99})()]


class _HandLandmarks:
    def __init__(self, landmark):
        self.landmark = landmark


class FakeHands:
    """Stands in for mp.solutions.hands.Hands. `script` is a callable taking
    the frame index and returning a list of (label, landmarks)."""

    def __init__(self, script=None):
        self.script = script or (lambda i: [])
        self.i = 0
        self.closed = False

    def process(self, rgb):
        entries = self.script(self.i)
        self.i += 1
        res = type("Result", (), {})()
        res.multi_hand_landmarks = [_HandLandmarks(lm) for _, lm in entries] or None
        res.multi_handedness = [_Handedness(lb) for lb, _ in entries] or None
        return res

    def close(self):
        self.closed = True


def two_open_hands(i):
    """Both hands open and drifting -> exercises the slab path."""
    dx = 0.05 * np.sin(i * 0.4)
    return [("Left", fake_landmarks(0.30 + dx, 0.45)),
            ("Right", fake_landmarks(0.70 - dx, 0.40))]


def one_fist(i):
    """A single curled hand -> exercises the tight spotlight path."""
    return [("Left", fake_landmarks(0.45 + 0.04 * np.sin(i * 0.5), 0.5,
                                    spread=0.4, extended=False))]


def no_hands(i):
    return []


MAX_ITERATIONS = 500


def run_headless(monkeypatch, frames=4, keys=(), script=None, argv=(),
                 window_visible=True, fail_on_frame=None):
    """Run main.main() with capture, display and mediapipe stubbed out.

    Returns a state dict describing what the loop did.
    """
    import cv2

    state = {"frames": 0, "shown": [], "released": False, "windows_destroyed": False,
             "hands": None, "waits": 0, "camera_args": None}
    seq = list(keys)

    class FakeCapture:
        def __init__(self, *a, **kw):
            state["camera_args"] = a

        def set(self, *a):
            return True

        def isOpened(self):
            return True

        def read(self):
            if fail_on_frame is not None and state["frames"] == fail_on_frame:
                raise RuntimeError("simulated camera fault")
            if state["frames"] >= frames:
                return False, None          # camera stops -> loop exits
            state["frames"] += 1
            return True, synth_frame(state["frames"])

        def release(self):
            state["released"] = True

    def fake_waitkey(_delay=0):
        # Counted per call, not per frame: while the loop is paused it keeps
        # polling for keys without pulling frames, and a frame-indexed
        # sequence would replay the same key forever.
        n = state["waits"]
        state["waits"] += 1
        if n >= MAX_ITERATIONS:
            raise AssertionError(f"loop did not exit within {MAX_ITERATIONS} iterations")
        return seq[n] if n < len(seq) else 255

    def make_hands(**kw):
        state["hands"] = FakeHands(script or no_hands)
        return state["hands"]

    def destroy():
        state["windows_destroyed"] = True

    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(cv2, "namedWindow", lambda *a, **kw: None)
    monkeypatch.setattr(cv2, "resizeWindow", lambda *a, **kw: None)
    monkeypatch.setattr(cv2, "imshow", lambda name, img: state["shown"].append(img.copy()))
    monkeypatch.setattr(cv2, "waitKey", fake_waitkey)
    monkeypatch.setattr(cv2, "destroyAllWindows", destroy)
    monkeypatch.setattr(cv2, "getWindowProperty",
                        lambda *a, **kw: 1.0 if window_visible else 0.0)
    monkeypatch.setattr(_main.mp_hands, "Hands", make_hands)

    _main.main(list(argv))
    return state
