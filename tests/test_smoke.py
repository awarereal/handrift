"""End-to-end runs of the real frame loop with capture, display and mediapipe
stubbed out. These are the tests that would have caught the loop never
exiting on a closed window, or cleanup being skipped by an exception."""
import numpy as np
import pytest
from conftest import no_hands, one_fist, two_open_hands


def test_loop_runs_and_cleans_up(monkeypatch, m):
    state = run(monkeypatch, frames=5)
    assert state["frames"] == 5
    assert len(state["shown"]) == 5
    assert state["released"] and state["windows_destroyed"]
    assert state["hands"].closed


def run(monkeypatch, **kw):
    from conftest import run_headless
    return run_headless(monkeypatch, **kw)


@pytest.mark.parametrize("script,label", [(no_hands, "none"),
                                          (one_fist, "spotlight"),
                                          (two_open_hands, "slab")])
def test_every_effect_path_renders_a_full_canvas(monkeypatch, m, script, label):
    state = run(monkeypatch, frames=6, script=script)
    assert state["frames"] == 6
    for shown in state["shown"]:
        assert shown.shape == (m.CANVAS_H, m.CANVAS_W, 3)
        assert shown.dtype == np.uint8
    assert state["shown"][-1].max() > 0


def test_the_effects_actually_change_the_picture(monkeypatch, m):
    """A hand on screen must alter the composited output; if the styling
    silently no-oped, everything above would still pass."""
    plain = run(monkeypatch, frames=6, script=no_hands)["shown"][-1]
    slab = run(monkeypatch, frames=6, script=two_open_hands)["shown"][-1]
    spot = run(monkeypatch, frames=6, script=one_fist)["shown"][-1]
    assert not np.array_equal(plain, slab)
    assert not np.array_equal(plain, spot)
    assert not np.array_equal(slab, spot)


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
    run(monkeypatch, frames=len(keys) + 1, keys=keys, script=two_open_hands)
    assert m.SIZE_MULT == pytest.approx(0.8)
    assert m.DOT_CELL == 8
    assert m.TILT_ON is False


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
