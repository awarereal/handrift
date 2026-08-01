"""Rift interface state. It is all eased motion, and the one property that
matters everywhere is that the eases are driven by dt rather than by frame
count -- otherwise the whole interface changes character with framerate."""
import numpy as np


def hand(m, label="Left", pos=(640, 360), speed=0.0, is_open=True):
    hs = m.HandState(label=label)
    hs.pos = np.array(pos, dtype=np.float32)
    hs.index_tip = hs.pos.copy()
    hs.vel = np.array([speed, 0.0], dtype=np.float32)
    hs.speed = speed
    hs.direction = np.zeros(2, dtype=np.float32)
    hs.spread = 120.0
    hs.is_open = is_open
    return hs


def test_eases_are_framerate_independent(m):
    """Two seconds of the same input at 60fps and at 30fps must land in the
    same place."""
    fast, slow = m.new_rift_state(), m.new_rift_state()
    hs = hand(m, pos=(1000, 200), speed=600.0)

    t = 0.0
    for _ in range(120):
        t += 1 / 60
        m.update_rift_state(fast, [hs], t, 1 / 60)
    t = 0.0
    for _ in range(60):
        t += 1 / 30
        m.update_rift_state(slow, [hs], t, 1 / 30)

    assert np.allclose(fast["focus"], slow["focus"], atol=0.02)
    assert abs(fast["energy"] - slow["energy"]) < 0.02


def test_focus_follows_the_hands_in_normalized_coords(m):
    state = m.new_rift_state()
    hs = hand(m, pos=(m.FRAME_W, m.FRAME_H))          # bottom-right corner
    t = 0.0
    for _ in range(180):
        t += 1 / 60
        m.update_rift_state(state, [hs], t, 1 / 60)
    assert np.allclose(state["focus"], [1.0, 1.0], atol=0.05)


def test_energy_attacks_faster_than_it_releases(m):
    """Movement should snap the interface awake and let it settle slowly."""
    state = m.new_rift_state()
    moving = hand(m, speed=m.ENERGY_SPEED_FULL)
    t = 0.0
    for _ in range(6):
        t += 1 / 60
        m.update_rift_state(state, [moving], t, 1 / 60)
    risen = state["energy"]

    still = hand(m, speed=0.0)
    for _ in range(6):
        t += 1 / 60
        m.update_rift_state(state, [still], t, 1 / 60)
    fallen = risen - state["energy"]
    assert risen > fallen


def test_flash_fires_on_a_gesture_change_and_then_decays(m):
    state = m.new_rift_state()
    hs = hand(m)
    m.update_rift_state(state, [hs], 0.0, 1 / 60)
    assert state["flash"] == 1.0                      # first sighting counts
    m.update_rift_state(state, [hs], 1 / 60, 1 / 60)
    assert state["flash"] < 1.0

    hs.is_open = False
    m.update_rift_state(state, [hs], 2 / 60, 1 / 60)
    assert state["flash"] == 1.0


def test_idle_partially_heals_the_rifts(m):
    state = m.new_rift_state()
    t = 0.0
    for _ in range(6 * 60):
        t += 1 / 60
        m.update_rift_state(state, [], t, 1 / 60)
    assert state["scale"] < 1.0
    assert abs(state["scale"] - m.IDLE_HEAL) < 0.15


def test_rifts_reopen_quickly_when_a_hand_returns(m):
    state = m.new_rift_state()
    t = 0.0
    for _ in range(6 * 60):
        t += 1 / 60
        m.update_rift_state(state, [], t, 1 / 60)
    healed = state["scale"]

    hs = hand(m)
    for _ in range(30):                               # half a second
        t += 1 / 60
        m.update_rift_state(state, [hs], t, 1 / 60)
    assert state["scale"] > healed + 0.15


def test_idle_drift_keeps_moving_and_stays_small(m):
    """Never frozen, but only a few pixels of layer motion."""
    state = m.new_rift_state()
    t, seen = 0.0, []
    for i in range(20 * 60):
        t += 1 / 60
        m.update_rift_state(state, [], t, 1 / 60)
        if i % 120 == 0:
            seen.append(state["focus"].copy())
    spread = np.ptp(np.array(seen), axis=0)
    assert spread.max() > 0.01                        # it drifts
    assert np.abs(np.array(seen)).max() < 0.15        # but not far


def test_telemetry_reports_position_speed_and_gesture(m):
    state = m.new_rift_state()
    m.update_rift_state(state, [hand(m, "Right", (321, 654), speed=99.0, is_open=False)],
                        0.0, 1 / 60)
    x, y, speed, is_open = state["telemetry"]["Right"]
    assert (x, y, speed, is_open) == (321, 654, 99, False)


def test_telemetry_speed_is_clamped_to_the_field_width(m):
    """The readout is zero-padded to four digits; a spike must not widen it."""
    state = m.new_rift_state()
    m.update_rift_state(state, [hand(m, speed=1e9)], 0.0, 1 / 60)
    assert state["telemetry"]["Left"][2] == 9999


def test_hand_indicator_fades_out_after_the_hand_goes(m):
    state = m.new_rift_state()
    t = 0.0
    for _ in range(30):
        t += 1 / 60
        m.update_rift_state(state, [hand(m)], t, 1 / 60)
    assert state["hand_ui"]["Left"]["fill"] > 0.9
    for _ in range(120):
        t += 1 / 60
        m.update_rift_state(state, [], t, 1 / 60)
    assert "Left" not in state["hand_ui"]


def test_compose_rift_fills_the_canvas_and_places_the_feed(m):
    from conftest import synth_frame

    canvas = np.zeros((m.CANVAS_H, m.CANVAS_W, 3), dtype=np.uint8)
    frame = synth_frame(1)
    state = m.new_rift_state()
    m.update_rift_state(state, [hand(m)], 0.0, 1 / 60)
    out = m.compose_rift(canvas, frame, state, 1.0, (92, 62, 10), (214, 240, 250))

    assert out.shape == (m.CANVAS_H, m.CANVAS_W, 3)
    # the aperture is the one layer that never moves
    centre = out[m.FEED_Y + 400, m.FEED_X + 640]
    assert np.array_equal(centre, frame[400, 640])
    # and the surrounding canvas is not left black
    assert out[:m.FEED_Y].max() > 0
