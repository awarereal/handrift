"""Command-line flags and the runtime controls added on top of the original
q / [ ] / - = / t set."""
import numpy as np
import pytest
from conftest import run_headless


def run(monkeypatch, **kw):
    return run_headless(monkeypatch, **kw)


def test_esc_quits(monkeypatch, m):
    state = run(monkeypatch, frames=50, keys=[255, 27])
    assert state["frames"] == 2
    assert state["released"]


def test_space_holds_the_frame(monkeypatch, m):
    """While held the loop stops pulling frames but keeps drawing and keeps
    listening for keys, so it can be released again."""
    keys = [ord(" "), 255, 255, 255, ord(" "), 255, ord("q")]
    state = run(monkeypatch, frames=50, keys=keys)
    assert state["frames"] == 3               # one before the hold, two after
    assert len(state["shown"]) > state["frames"]
    assert m.PAUSED is False


def test_a_held_frame_is_the_same_picture_each_time(monkeypatch, m):
    keys = [ord(" "), 255, 255, ord("q")]
    shown = run(monkeypatch, frames=50, keys=keys)["shown"]
    assert np.array_equal(shown[-1], shown[-2])


def test_hold_marks_the_interface(monkeypatch, m):
    """A frozen picture with no indicator just looks like a hang."""
    live = run(monkeypatch, frames=50, keys=[255, ord("q")])["shown"][-1]
    held = run(monkeypatch, frames=50, keys=[ord(" "), 255, ord("q")])["shown"][-1]
    assert not np.array_equal(live[20:50, 1360:1460], held[20:50, 1360:1460])


def test_p_steps_the_palette(monkeypatch, m):
    state_before = m.PALETTE_TARGET
    run(monkeypatch, frames=30, keys=[ord("p")])
    assert m.PALETTE_TARGET == pytest.approx(state_before + m.PALETTE_PERIOD)
    assert m.PALETTE_SHIFT > 0.0              # and it has started easing there


def test_a_palette_step_equals_waiting_one_period(m):
    """The step reuses the automatic crossfade rather than hard-cutting."""
    m.PALETTE_SHIFT = 0.0
    now, one_period_later = m.riso_colors(0.0), m.riso_colors(m.PALETTE_PERIOD)
    m.PALETTE_SHIFT = m.PALETTE_PERIOD
    stepped = m.riso_colors(0.0)
    assert stepped == one_period_later
    assert stepped != now


def test_palette_shift_eases_rather_than_jumping(m):
    """Halfway through the catch-up the colours must be between the two, not
    already arrived."""
    m.PALETTE_SHIFT = 0.0
    start = m.riso_colors(0.0)
    m.PALETTE_SHIFT = m.PALETTE_PERIOD
    end = m.riso_colors(0.0)
    m.PALETTE_SHIFT = m.PALETTE_PERIOD * 0.5
    mid = m.riso_colors(0.0)
    assert mid != start and mid != end


def test_camera_index_flag_is_passed_through(monkeypatch, m):
    state = run(monkeypatch, frames=1, argv=["--camera", "3"])
    assert state["camera_args"][0] == 3


def test_feed_is_mirrored_by_default(monkeypatch, m):
    mirrored = run(monkeypatch, frames=2)["shown"][-1]
    direct = run(monkeypatch, frames=2, argv=["--no-mirror"])["shown"][-1]
    assert not np.array_equal(mirrored, direct)


def test_parse_args_defaults(m):
    args = m.parse_args([])
    assert args.camera == 0
    assert args.no_mirror is False
    assert args.mask == "cyberpunk"
    assert args.hand_stride == 2


def test_m_cycles_the_mask(monkeypatch, m):
    from arface import masks

    start = masks.names()[0]
    run(monkeypatch, frames=6, keys=[ord("m")], argv=["--mask", start])
    assert m.MASK_NAME == masks.next_name(start)


def test_the_mask_flag_picks_the_starting_mask(monkeypatch, m):
    other = m.masks.next_name(m.masks.names()[0])
    run(monkeypatch, frames=3, argv=["--mask", other])
    assert m.MASK_NAME == other


def test_r_resets_the_gesture_scale(monkeypatch, m):
    """The scale persists across pinches by design, so there has to be a way
    back to unity that is not another gesture."""
    from conftest import face_still, two_pinching_hands

    grown = run(monkeypatch, frames=16, script=two_pinching_hands,
                face_script=face_still)["shown"][-1]
    reset = run(monkeypatch, frames=16, script=two_pinching_hands,
                face_script=face_still,
                keys=[255] * 12 + [ord("r")])["shown"][-1]
    assert not np.array_equal(grown, reset)


def test_r_is_consumed_rather_than_latched(m):
    m.SCALE_RESET = False
    m.handle_key(ord("r"))
    assert m.SCALE_RESET is True


def test_fps_is_measured_from_the_unclamped_dt(m):
    """update_rift_state clamps dt to at best 1/15s to keep the eases sane on
    a stall. A readout inheriting that clamp would cheerfully report 15fps
    through a 2fps stall."""
    state = m.new_rift_state()
    m.update_rift_state(state, [], 0.0, 0.5)          # 2 fps
    assert state["fps"] == pytest.approx(2.0)
    t = 0.0
    for _ in range(60):
        t += 0.5
        m.update_rift_state(state, [], t, 0.5)
    assert state["fps"] < 5.0


def test_fps_settles_on_a_steady_framerate(m):
    state = m.new_rift_state()
    t = 0.0
    for _ in range(300):
        t += 1 / 60
        m.update_rift_state(state, [], t, 1 / 60)
    assert state["fps"] == pytest.approx(60.0, abs=1.0)


def test_fps_appears_on_the_rail(m):
    from conftest import synth_frame

    def rail(fps):
        state = m.new_rift_state()
        state["fps"] = fps
        canvas = np.zeros((m.CANVAS_H, m.CANVAS_W, 3), dtype=np.uint8)
        out = m.compose_rift(canvas, synth_frame(1), state, 1.0,
                             (92, 62, 10), (214, 240, 250))
        return out[112:132, 90:200].copy()

    assert not np.array_equal(rail(60.0), rail(12.0))
