"""The two-hand pinch-to-scale gesture, and the controller that smooths it.

The interesting cases are all about feel rather than about geometry: latching,
clamping without wind-up, and not passing fingertip noise through to the mask
size.
"""
import numpy as np
import pytest
from conftest import PINCH_SPREAD, fake_landmarks

from arface import gesture as G
from arface.scaling import MAX_SCALE, MIN_SCALE, ScaleController

W, H = 1280, 720


def pts(cx, cy=0.5, spread=PINCH_SPREAD, extended=True):
    lms = fake_landmarks(cx, cy, spread=spread, extended=extended)
    return np.array([(lm.x * W, lm.y * H) for lm in lms], dtype=np.float32)


def feed(tracker, hands, frames=6, t0=0.0, dt=1 / 60):
    out = None
    for i in range(frames):
        out = tracker.update(hands, t0 + i * dt)
    return out


def test_a_closed_fan_reads_as_a_pinch_and_an_open_one_does_not():
    assert G.pinch_ratio(pts(0.4)) < G.PINCH_ON
    assert G.pinch_ratio(pts(0.4, spread=1.0)) > G.PINCH_OFF


def test_pinch_ratio_is_scale_invariant():
    """Palm-normalised, so moving toward or away from the camera must not
    latch or drop the gesture on its own."""
    near = pts(0.4)
    far = near * 0.5 + np.float32((0.25 * W, 0.25 * H))    # same hand, further
    assert G.pinch_ratio(far) == pytest.approx(G.pinch_ratio(near), rel=1e-5)


def test_latching_takes_the_full_hold():
    tr = G.PinchTracker()
    hands = {"Left": pts(0.4)}
    for i in range(G.PINCH_HOLD_FRAMES):
        state = tr.update(hands, i / 60)
    assert state["Left"].pinching is True

    tr2 = G.PinchTracker()
    assert tr2.update(hands, 0.0)["Left"].pinching is False


def test_the_dead_zone_holds_state():
    """A gap ratio between the two thresholds must change nothing, or the
    scale unlatches whenever you hold your fingers near the boundary."""
    tr = G.PinchTracker()
    feed(tr, {"Left": pts(0.4)}, frames=8)
    mid = 0.5 * (G.PINCH_ON + G.PINCH_OFF)
    st = tr._state["Left"]
    for _ in range(20):
        assert G._schmitt(st, mid) is True


def test_one_hand_pinching_does_not_scale():
    tr, ctl = G.PinchTracker(), G.TwoHandPinchScale()
    state = feed(tr, {"Left": pts(0.3), "Right": pts(0.7, spread=1.0)}, frames=8)
    target, span = ctl.update(state)
    assert span.engaged is False
    assert target == pytest.approx(1.0)


def test_moving_pinched_hands_apart_grows_the_mask():
    tr, ctl = G.PinchTracker(), G.TwoHandPinchScale()
    feed(tr, {"Left": pts(0.40), "Right": pts(0.60)}, frames=10)
    ctl.update(tr.update({"Left": pts(0.40), "Right": pts(0.60)}, 1.0))
    state = feed(tr, {"Left": pts(0.25), "Right": pts(0.75)}, frames=40, t0=2.0)
    target, span = ctl.update(state)
    assert span.engaged is True
    assert target > 1.3


def test_moving_them_together_shrinks_it():
    tr, ctl = G.PinchTracker(), G.TwoHandPinchScale()
    feed(tr, {"Left": pts(0.20), "Right": pts(0.80)}, frames=10)
    ctl.update(tr.update({"Left": pts(0.20), "Right": pts(0.80)}, 1.0))
    state = feed(tr, {"Left": pts(0.42), "Right": pts(0.58)}, frames=40, t0=2.0)
    target, _ = ctl.update(state)
    assert target < 0.8


def test_scale_is_clamped_at_both_ends():
    tr, ctl = G.PinchTracker(), G.TwoHandPinchScale()
    feed(tr, {"Left": pts(0.40), "Right": pts(0.60)}, frames=10)
    ctl.update(tr.update({"Left": pts(0.40), "Right": pts(0.60)}, 1.0))
    state = feed(tr, {"Left": pts(0.02), "Right": pts(0.98)}, frames=60, t0=2.0)
    assert ctl.update(state)[0] == pytest.approx(MAX_SCALE)

    state = feed(tr, {"Left": pts(0.45), "Right": pts(0.55)}, frames=60, t0=10.0)
    assert ctl.update(state)[0] == pytest.approx(MIN_SCALE)


def test_hands_too_close_together_never_latch_a_reference():
    """Overlapping pinch points would make the span ratio meaningless, so the
    gesture must simply not engage rather than latch a tiny reference and go
    wild on the first frame the hands separate."""
    tr, ctl = G.PinchTracker(), G.TwoHandPinchScale()
    state = feed(tr, {"Left": pts(0.495), "Right": pts(0.505)}, frames=10)
    assert ctl.update(state)[1].engaged is False
    state = feed(tr, {"Left": pts(0.30), "Right": pts(0.70)}, frames=10, t0=2.0)
    assert ctl.update(state)[0] == pytest.approx(1.0)


def test_hitting_the_clamp_does_not_wind_up():
    """Pushing well past the limit and coming back a little must shrink the
    mask immediately, not first unwind slack the user cannot see."""
    tr, ctl = G.PinchTracker(), G.TwoHandPinchScale()
    feed(tr, {"Left": pts(0.45), "Right": pts(0.55)}, frames=10)
    ctl.update(tr.update({"Left": pts(0.45), "Right": pts(0.55)}, 1.0))
    for _ in range(3):                       # way past the top, repeatedly
        state = feed(tr, {"Left": pts(0.01), "Right": pts(0.99)}, frames=40, t0=2.0)
        ctl.update(state)
    assert ctl.target == pytest.approx(MAX_SCALE)
    state = feed(tr, {"Left": pts(0.20), "Right": pts(0.80)}, frames=40, t0=20.0)
    assert ctl.update(state)[0] < MAX_SCALE - 0.2


def test_releasing_and_re_pinching_carries_on_from_the_current_size():
    """The gesture is relative, so you can let go, reposition, and continue --
    the mask must not jump to whatever absolute distance your hands are at."""
    tr, ctl = G.PinchTracker(), G.TwoHandPinchScale()
    feed(tr, {"Left": pts(0.40), "Right": pts(0.60)}, frames=10)
    ctl.update(tr.update({"Left": pts(0.40), "Right": pts(0.60)}, 1.0))
    state = feed(tr, {"Left": pts(0.28), "Right": pts(0.72)}, frames=40, t0=2.0)
    grown = ctl.update(state)[0]
    assert grown > 1.1

    open_hands = {"Left": pts(0.45, spread=1.0), "Right": pts(0.55, spread=1.0)}
    state = feed(tr, open_hands, frames=10, t0=6.0)
    assert ctl.update(state)[0] == pytest.approx(grown)

    state = feed(tr, {"Left": pts(0.45), "Right": pts(0.55)}, frames=10, t0=8.0)
    assert ctl.update(state)[0] == pytest.approx(grown, rel=0.05)


def test_overlapping_hands_do_not_divide_by_a_tiny_span():
    tr, ctl = G.PinchTracker(), G.TwoHandPinchScale()
    state = feed(tr, {"Left": pts(0.50), "Right": pts(0.5005)}, frames=10)
    target, span = ctl.update(state)
    assert span.engaged is False
    assert target == pytest.approx(1.0)


def test_fingertip_noise_does_not_reach_the_mask_size():
    """The span is a difference of two noisy points; without the filter its
    jitter lands straight on the mask."""
    rng = np.random.default_rng(3)
    tr, ctl, sc = G.PinchTracker(), G.TwoHandPinchScale(), ScaleController()
    scales, raw = [], []
    for i in range(160):
        t = i / 60
        left, right = pts(0.35), pts(0.65)
        left += rng.normal(0, 2.0, left.shape).astype(np.float32)
        right += rng.normal(0, 2.0, right.shape).astype(np.float32)
        state = tr.update({"Left": left, "Right": right}, t)
        target, _ = ctl.update(state)
        scales.append(sc.update(target, 1 / 60))
        raw.append(float(np.linalg.norm(G.pinch_point(left) - G.pinch_point(right))))
    tail = np.array(scales[80:])
    raw_rel = np.array(raw[80:]) / np.mean(raw[80:])
    assert tail.std() < raw_rel.std() * 0.5
    assert abs(np.mean(tail) - 1.0) < 0.25


def test_the_controller_eases_rather_than_jumping():
    sc = ScaleController(value=1.0)
    first = sc.update(2.0, 1 / 60)
    assert 1.0 < first < 1.3
    for _ in range(120):
        sc.update(2.0, 1 / 60)
    assert sc.value == pytest.approx(2.0, abs=1e-3)


def test_the_ease_is_framerate_independent():
    slow, fast = ScaleController(), ScaleController()
    for _ in range(30):
        slow.update(2.0, 1 / 30)
    for _ in range(60):
        fast.update(2.0, 1 / 60)
    assert slow.value == pytest.approx(fast.value, abs=0.02)


def test_the_controller_clamps_whatever_it_is_handed():
    sc = ScaleController()
    for _ in range(200):
        sc.update(99.0, 1 / 60)
    assert sc.value == pytest.approx(MAX_SCALE)
    for _ in range(400):
        sc.update(-5.0, 1 / 60)
    assert sc.value == pytest.approx(MIN_SCALE)


def test_a_vanished_hand_stops_driving_the_scale():
    """Grace keeps the pinch alive for a frame or two, but a hand that is gone
    must not keep resizing the mask from a stale position."""
    tr, ctl = G.PinchTracker(), G.TwoHandPinchScale()
    state = feed(tr, {"Left": pts(0.35), "Right": pts(0.65)}, frames=10)
    assert ctl.update(state)[1].engaged is True
    state = tr.update({"Left": pts(0.35)}, 1.0)
    assert ctl.update(state)[1].engaged is False
