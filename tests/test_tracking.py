"""Hand identity across frames. mediapipe reorders its list and occasionally
mislabels, and every one of those quirks shows up on screen as an overlay
snapping between hands, so the tracker's job is to absorb them."""
import numpy as np


def obs(centroid, tip=None, spread=120.0, extended=5):
    return {"centroid": np.array(centroid, dtype=np.float32),
            "index_tip": np.array(tip if tip is not None else centroid, dtype=np.float32),
            "spread": spread,
            "extended": extended}


def test_state_follows_the_label_not_the_list_order(m):
    """Keying by list index would swap each hand's filter history onto the
    other one whenever mediapipe reshuffles."""
    tr = m.HandTracker()
    tr.update({"Left": obs((100, 100)), "Right": obs((900, 500))}, 0.0)
    for i in range(1, 30):
        ordered = {"Right": obs((900, 500)), "Left": obs((100, 100))} if i % 2 else \
                  {"Left": obs((100, 100)), "Right": obs((900, 500))}
        tr.update(ordered, i / 60)
    assert tr.hands["Left"].pos[0] < 200
    assert tr.hands["Right"].pos[0] > 800


def test_grace_window_covers_a_dropout_then_expires(m):
    """1-2 frame mediapipe dropouts must not pop the overlay off and back on."""
    tr = m.HandTracker()
    tr.update({"Left": obs((100, 100))}, 0.0)
    for i in range(m.HAND_GRACE_FRAMES):
        tr.update({}, (i + 1) / 60)
        assert "Left" in tr.hands
    tr.update({}, 1.0)
    assert "Left" not in tr.hands


def test_a_reappearing_hand_is_seeded_not_swept(m):
    """After the grace window expires the filter starts fresh, so a hand that
    comes back on the far side of the frame appears there rather than flying
    across."""
    tr = m.HandTracker()
    tr.update({"Left": obs((100, 100))}, 0.0)
    for i in range(m.HAND_GRACE_FRAMES + 1):
        tr.update({}, (i + 1) / 60)
    tr.update({"Left": obs((1100, 600))}, 1.0)
    assert np.allclose(tr.hands["Left"].pos, [1100, 600])


def test_direction_is_zero_inside_the_deadband(m):
    tr = m.HandTracker()
    tr.update({"Left": obs((500, 500))}, 0.0)
    for i in range(1, 40):
        tr.update({"Left": obs((500, 500))}, i / 60)
    hs = tr.hands["Left"]
    assert hs.speed < m.DIR_DEADBAND
    assert np.array_equal(hs.direction, np.zeros(2, dtype=np.float32))


def test_direction_is_a_unit_vector_when_moving(m):
    tr = m.HandTracker()
    tr.update({"Left": obs((0, 300))}, 0.0)
    t = 0.0
    for i in range(1, 40):
        t += 1 / 60
        tr.update({"Left": obs((i * 15.0, 300))}, t)   # 900 px/s, +x
    hs = tr.hands["Left"]
    assert hs.speed > m.DIR_DEADBAND
    assert abs(float(np.linalg.norm(hs.direction)) - 1.0) < 1e-5
    assert hs.direction[0] > 0.99


def test_duplicate_labels_are_resolved_by_proximity(m):
    """mediapipe sometimes reports the same handedness for both hands; the
    observation nearest that label's last position keeps it."""
    tr = m.HandTracker()
    tr.update({"Left": obs((100, 100)), "Right": obs((900, 500))}, 0.0)
    entries = [("Left", obs((880, 490))), ("Left", obs((110, 105)))]
    out = m.assign_labels(entries, tr)
    assert out["Left"]["centroid"][0] < 200
    assert out["Right"]["centroid"][0] > 800


def test_duplicate_labels_without_history_still_yield_two_hands(m):
    """First frame, no previous positions to match against: both hands must
    still get through, rather than one silently overwriting the other."""
    tr = m.HandTracker()
    entries = [("Right", obs((200, 200))), ("Right", obs((800, 400)))]
    out = m.assign_labels(entries, tr)
    assert set(out) == {"Left", "Right"}
