"""Open/fist detection: a Schmitt trigger plus a frame hold. The dead zone
and the hold are the only things stopping the design strobing when a hand
hovers at the threshold, so both need teeth."""
import numpy as np


def test_dead_zone_keeps_whatever_state_it_had(m):
    entry = m._new_gesture_entry()
    mid = (m.OPEN_AT + m.CLOSE_AT) // 2
    assert m.CLOSE_AT < mid < m.OPEN_AT
    for _ in range(10):
        assert m.update_gesture(entry, mid) is True


def test_closing_takes_the_full_hold(m):
    entry = m._new_gesture_entry()
    for _ in range(m.GESTURE_HOLD_FRAMES - 1):
        assert m.update_gesture(entry, 0) is True
    assert m.update_gesture(entry, 0) is False


def test_reopening_takes_the_full_hold_too(m):
    entry = m._new_gesture_entry()
    for _ in range(m.GESTURE_HOLD_FRAMES):
        m.update_gesture(entry, 0)
    assert entry["open"] is False
    for _ in range(m.GESTURE_HOLD_FRAMES - 1):
        assert m.update_gesture(entry, 5) is False
    assert m.update_gesture(entry, 5) is True


def test_one_stray_frame_does_not_flip_the_state(m):
    """A single dropped-confidence frame in the middle of a hold must restart
    the count, not accumulate toward a flip."""
    entry = m._new_gesture_entry()
    for _ in range(m.GESTURE_HOLD_FRAMES * 3):
        m.update_gesture(entry, 0)      # trying to close
        m.update_gesture(entry, 5)      # ...interrupted every other frame
    assert entry["open"] is True


def test_count_extended_is_rotation_invariant(m):
    """Measuring tip-vs-joint distance from the wrist rather than comparing
    raw y is what lets a fist read as a fist when the hand is sideways."""
    from conftest import fake_landmarks

    for angle in (0.0, 45.0, 90.0, 180.0, 270.0):
        for extended, expected in ((True, 5), (False, 0)):
            lms = fake_landmarks(extended=extended)
            rotated = _rotate(lms, angle)
            assert m.count_extended(rotated, 1280, 720) == expected, (
                f"{angle} deg, extended={extended}")


def _rotate(landmarks, deg, cx=0.5, cy=0.5):
    """Spin a whole hand about the frame centre, correcting for the 16:9
    pixel aspect so the rotation is rigid in pixel space."""
    from conftest import _Landmark

    th = np.radians(deg)
    cs, sn = np.cos(th), np.sin(th)
    aspect = 1280 / 720
    out = []
    for lm in landmarks:
        x = (lm.x - cx) * aspect
        y = lm.y - cy
        out.append(_Landmark((x * cs - y * sn) / aspect + cx, x * sn + y * cs + cy))
    return out
