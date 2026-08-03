"""Gesture recognition: the two-hand thumb-and-index pinch that scales the mask.

Split in two on purpose. `PinchTracker` answers "is this hand pinching, and
where", per hand, from raw landmarks. `TwoHandPinchScale` answers "what scale
is the user asking for", from those pinches. Only the second knows anything
about masks, and neither knows anything about drawing.
"""
from dataclasses import dataclass

import numpy as np

from .filters import OneEuro

THUMB_TIP, INDEX_TIP = 4, 8
WRIST, MIDDLE_MCP = 0, 9

# Pinch closes on a Schmitt trigger, same as the open/fist gesture: the gap
# between the thresholds is what stops the scale latching and unlatching while
# you hold your fingers near the threshold. Measured as a fraction of palm
# size, so it does not change as you move toward or away from the camera.
PINCH_ON = 0.42
PINCH_OFF = 0.62
PINCH_HOLD_FRAMES = 2

# Below this the span is too small to divide by sanely -- hands overlapping,
# or one hand's landmarks collapsing.
MIN_SPAN_PX = 40.0
SPAN_GAIN = 1.0            # exponent on the span ratio; >1 makes it twitchier


def palm_size(pts):
    """Wrist to middle-finger knuckle: the closest thing to a scale-invariant
    ruler on a hand, and unaffected by which fingers are curled."""
    return float(np.linalg.norm(pts[MIDDLE_MCP] - pts[WRIST]))


def pinch_ratio(pts):
    """Thumb-to-index distance over palm size. ~0.1 pinched, ~0.9 spread."""
    gap = float(np.linalg.norm(pts[INDEX_TIP] - pts[THUMB_TIP]))
    return gap / (palm_size(pts) + 1e-6)


def pinch_point(pts):
    """Midpoint of thumb and index tips -- the point the user is 'holding'."""
    return (pts[THUMB_TIP] + pts[INDEX_TIP]) * 0.5


@dataclass
class HandPinch:
    label: str
    point: np.ndarray        # filtered pinch point, px
    ratio: float             # filtered thumb/index gap over palm size
    pinching: bool
    missing: int = 0


class PinchTracker:
    """Per-hand pinch state, keyed by handedness label.

    The pinch point is One Euro filtered before anything downstream sees it,
    because the span between two raw fingertip midpoints is a difference of
    two noisy quantities and its jitter would land directly on the mask size.
    """

    def __init__(self, grace_frames=3):
        self.grace_frames = grace_frames
        self._state = {}

    def update(self, samples, now):
        """`samples` maps a handedness label to that hand's (21, 2) pixel
        landmark array. Returns {label: HandPinch} for hands currently held."""
        for label, pts in samples.items():
            st = self._state.get(label)
            if st is None:
                st = self._state[label] = {
                    "f_point": OneEuro(min_cutoff=1.2, beta=0.010),
                    "f_ratio": OneEuro(min_cutoff=1.5, beta=0.004),
                    "pinching": False, "pending": None, "count": 0,
                    "pinch": None, "missing": 0,
                }
            point = st["f_point"](pinch_point(pts), now)
            ratio = float(st["f_ratio"](
                np.array([pinch_ratio(pts)], dtype=np.float32), now)[0])
            st["missing"] = 0
            st["pinch"] = HandPinch(label=label, point=point.copy(), ratio=ratio,
                                    pinching=_schmitt(st, ratio))

        for label in list(self._state):
            if label in samples:
                continue
            st = self._state[label]
            st["missing"] += 1
            if st["missing"] > self.grace_frames:
                del self._state[label]
            elif st["pinch"] is not None:
                st["pinch"].missing = st["missing"]

        return {label: st["pinch"] for label, st in self._state.items()
                if st["pinch"] is not None}


def _schmitt(st, ratio):
    """Hysteresis plus a frame hold, so one noisy frame cannot latch or drop
    the gesture."""
    if ratio <= PINCH_ON:
        want = True
    elif ratio >= PINCH_OFF:
        want = False
    else:
        want = st["pinching"]

    if want == st["pinching"]:
        st["pending"], st["count"] = None, 0
    else:
        if want == st["pending"]:
            st["count"] += 1
        else:
            st["pending"], st["count"] = want, 1
        if st["count"] >= PINCH_HOLD_FRAMES:
            st["pinching"] = want
            st["pending"], st["count"] = None, 0
    return st["pinching"]


@dataclass
class PinchSpan:
    """What the gesture is doing this frame, for the interface readouts."""
    engaged: bool
    span: float              # px between the two pinch points
    ratio: float             # span over the span latched at engage
    hands: int               # how many hands are pinching


class TwoHandPinchScale:
    """Pinch with both hands, then move them apart or together to resize.

    On engage the current span and the current scale are latched, and the
    target is `latched_scale * (span / latched_span)`. That relative form is
    what makes it feel continuous: you can let go, move your hands anywhere,
    pinch again and carry on from the size you already had, instead of the
    mask jumping to whatever absolute distance your hands happen to be at.

    Hitting a clamp re-latches at the limit rather than letting the ratio wind
    up past it, so closing your hands again shrinks the mask immediately
    instead of first unwinding slack you cannot see.
    """

    def __init__(self, scale=1.0, min_scale=0.55, max_scale=2.2, gain=SPAN_GAIN):
        self.min_scale, self.max_scale = min_scale, max_scale
        self.gain = gain
        self.target = float(np.clip(scale, min_scale, max_scale))
        self._ref_span = None
        self._ref_scale = self.target

    def reset(self, scale=1.0):
        self.target = float(np.clip(scale, self.min_scale, self.max_scale))
        self._ref_span = None
        self._ref_scale = self.target

    def update(self, pinches):
        active = sorted((p for p in pinches.values() if p.pinching and not p.missing),
                        key=lambda p: p.label)
        if len(active) < 2:
            self._ref_span = None
            return self.target, PinchSpan(False, 0.0, 1.0, len(active))

        a, b = active[0], active[1]
        span = float(np.linalg.norm(a.point - b.point))
        if span < MIN_SPAN_PX:
            return self.target, PinchSpan(False, span, 1.0, len(active))

        if self._ref_span is None:
            self._ref_span = span
            self._ref_scale = self.target

        ratio = span / self._ref_span
        wanted = self._ref_scale * (ratio ** self.gain)
        clamped = float(np.clip(wanted, self.min_scale, self.max_scale))
        if clamped != wanted:
            self._ref_span, self._ref_scale = span, clamped
            ratio = 1.0
        self.target = clamped
        return self.target, PinchSpan(True, span, ratio, len(active))
