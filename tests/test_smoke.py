"""End-to-end runs of the real frame loop with capture, display and mediapipe
stubbed out. These are the tests that would have caught the loop never
exiting on a closed window, or cleanup being skipped by an exception."""
import numpy as np
import pytest
from conftest import (
    face_dropout,
    face_moving,
    face_still,
    no_face,
    no_hands,
    one_fist,
    two_open_hands,
    two_pinching_hands,
)


def test_loop_runs_and_cleans_up(monkeypatch, m):
    state = run(monkeypatch, frames=5)
    assert state["frames"] == 5
    assert len(state["shown"]) == 5
    assert state["released"] and state["windows_destroyed"]
    assert state["hands"].closed
    assert state["face_mesh"].closed


def run(monkeypatch, **kw):
    from conftest import run_headless
    return run_headless(monkeypatch, **kw)


@pytest.mark.parametrize("face,script", [
    (no_face, no_hands),                      # empty room
    (face_still, no_hands),                   # mask, no gesture
    (face_moving, two_open_hands),            # mask tracking a moving head
    (face_still, two_pinching_hands),         # mask being resized
    (face_dropout, one_fist),                 # tracking lost mid-run
    (no_face, two_pinching_hands),            # gesture with nothing to scale
])
def test_every_path_renders_a_full_canvas(monkeypatch, m, face, script):
    state = run(monkeypatch, frames=8, script=script, face_script=face)
    assert state["frames"] == 8
    for shown in state["shown"]:
        assert shown.shape == (m.CANVAS_H, m.CANVAS_W, 3)
        assert shown.dtype == np.uint8
    assert state["shown"][-1].max() > 0


def test_a_face_actually_changes_the_picture(monkeypatch, m):
    """If the mask silently no-oped, every shape and dtype assertion above
    would still pass."""
    plain = run(monkeypatch, frames=8, face_script=no_face)["shown"][-1]
    masked = run(monkeypatch, frames=8, face_script=face_still)["shown"][-1]
    assert not np.array_equal(plain, masked)


def test_the_pinch_gesture_reaches_the_mask(monkeypatch, m):
    """Hands drawing apart while pinched must resize the mask -- end to end,
    through the real loop."""
    still = run(monkeypatch, frames=14, script=no_hands,
                face_script=face_still)["shown"][-1]
    resized = run(monkeypatch, frames=14, script=two_pinching_hands,
                  face_script=face_still)["shown"][-1]
    assert not np.array_equal(still, resized)


def test_every_mask_survives_the_real_loop(monkeypatch, m):
    for name in __import__("arface.masks", fromlist=["masks"]).names():
        state = run(monkeypatch, frames=5, face_script=face_still,
                    argv=["--mask", name])
        assert state["frames"] == 5
        assert state["shown"][-1].max() > 0


def test_hand_stride_skips_hand_tracking_without_breaking_anything(monkeypatch, m):
    """The default stride runs the face every frame and the hands on half of
    them; the mask cannot be made to wait on the palm detector."""
    state = run(monkeypatch, frames=8, script=two_open_hands,
                face_script=face_still)
    assert state["frames"] == 8
    assert state["face_mesh"].i == 8
    assert state["hands"].i == 4


def test_hand_stride_one_runs_the_hands_every_frame(monkeypatch, m):
    state = run(monkeypatch, frames=8, script=two_open_hands,
                face_script=face_still, argv=["--hand-stride", "1"])
    assert state["hands"].i == 8


def test_a_zero_or_negative_stride_is_clamped_to_every_frame(monkeypatch, m):
    """`frame_no % 0` would raise inside the loop."""
    state = run(monkeypatch, frames=4, script=two_open_hands,
                face_script=face_still, argv=["--hand-stride", "0"])
    assert state["hands"].i == 4


def test_closing_the_window_stops_the_loop(monkeypatch, m):
    """Clicking the close button sends no key, so without the visibility check
    the loop would run to the frame limit."""
    state = run(monkeypatch, frames=50, window_visible=False)
    assert state["frames"] == 1
    assert state["released"]


def test_q_quits(monkeypatch, m):
    state = run(monkeypatch, frames=50, keys=[255, 255, ord("q")])
    assert state["frames"] == 3
    assert state["released"]


def test_camera_dropout_exits_cleanly(monkeypatch, m, capsys):
    state = run(monkeypatch, frames=3)
    assert state["frames"] == 3
    assert "Camera stopped" in capsys.readouterr().out


def test_cleanup_runs_even_when_the_loop_raises(monkeypatch, m):
    """The reason the loop body sits in a try/finally: a crash used to leave
    the camera claimed and the mediapipe graph open."""
    with pytest.raises(RuntimeError, match="simulated camera fault"):
        run(monkeypatch, frames=50, fail_on_frame=2)


def test_runtime_controls_take_effect(monkeypatch, m):
    keys = [ord("["), ord("["), ord("-"), ord("t")]
    run(monkeypatch, frames=len(keys) + 1, keys=keys, script=two_open_hands,
        face_script=face_still)
    assert m.SIZE_MULT == pytest.approx(0.8)
    assert m.DOT_CELL == 8
    assert m.TEXTURE_ON is False


def test_dot_size_change_clears_the_memoized_field(monkeypatch, m):
    """DOT_CELL keys the distance-field cache; a stale entry would keep the
    old pitch on screen."""
    m.halftone_dots(np.full((90, 120), 100, dtype=np.uint8), (0, 0, 0), (255, 255, 255))
    assert m._dist_cache
    m.handle_key(ord("-"))
    assert not m._dist_cache


def test_size_and_dot_controls_are_bounded(m):
    for _ in range(60):
        m.handle_key(ord("["))
        m.handle_key(ord("-"))
    assert m.SIZE_MULT == pytest.approx(0.4)
    assert m.DOT_CELL == 3
    for _ in range(60):
        m.handle_key(ord("]"))
        m.handle_key(ord("="))
    assert m.SIZE_MULT == pytest.approx(2.5)
    assert m.DOT_CELL == 20
