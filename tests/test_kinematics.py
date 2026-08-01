"""One Euro filter: the thing standing between raw landmarks and a usable
overlay. Its whole selling point is being heavy at rest and light on fast
moves, so that is what these check."""
import numpy as np


def test_seeds_on_the_first_sample(m):
    """A reappearing hand must not sweep in from the origin."""
    f = m.OneEuro()
    out = f(np.array([100.0, 50.0], dtype=np.float32), 0.0)
    assert np.allclose(out, [100.0, 50.0])


def test_converges_to_a_held_position(m):
    f = m.OneEuro()
    f([0.0, 0.0], 0.0)
    t = 0.0
    for _ in range(200):
        t += 1 / 60
        out = f([10.0, -4.0], t)
    assert np.allclose(out, [10.0, -4.0], atol=1e-2)


def test_damps_jitter_but_still_tracks_a_fast_sweep(m):
    """Both halves of the adaptive-cutoff bargain in one test: hold still with
    noise on the input and the output barely moves; sweep at 1200 px/s and it
    stays within a few pixels."""
    rng = np.random.default_rng(0)
    still = m.OneEuro()
    still([500.0, 500.0], 0.0)
    t, err = 0.0, []
    for i in range(120):
        t += 1 / 60
        out = still(np.array([500.0, 500.0]) + rng.normal(0, 2.0, 2), t)
        if i > 30:
            err.append(float(np.linalg.norm(out - 500.0)))

    moving = m.OneEuro()
    moving([0.0, 0.0], 0.0)
    t, lag = 0.0, []
    for i in range(1, 120):
        t += 1 / 60
        truth = np.array([i * 20.0, 0.0])          # 1200 px/s
        out = moving(truth, t)
        if i > 30:
            lag.append(abs(float(out[0]) - truth[0]))

    assert np.mean(err) < 1.0, "input jitter (sigma 2px/axis) should be damped"
    assert np.mean(lag) < 25.0, "a 1200 px/s sweep should not lag by much"


def test_survives_a_repeated_timestamp(m):
    """Two samples with the same t would divide by a zero dt."""
    f = m.OneEuro()
    f([0.0, 0.0], 1.0)
    out = f([5.0, 5.0], 1.0)
    assert np.all(np.isfinite(out))


def test_a_long_stall_does_not_teleport_the_filter(m):
    """MAX_DT caps the step so a GC pause or a backgrounded app cannot let one
    sample slam the output onto the new position."""
    f = m.OneEuro()
    f([0.0, 0.0], 0.0)
    out = f([1000.0, 0.0], 5.0)
    assert np.all(np.isfinite(out))
    assert out[0] < 1000.0


def test_velocity_estimate_rises_with_real_speed(m):
    """The smoothed derivative doubles as the velocity readout.

    Note it is differenced against the *filtered* value, as in the reference
    One Euro implementation, so in steady motion it overstates true speed by
    roughly the filter's lag ratio. DIR_DEADBAND and ENERGY_SPEED_FULL are
    tuned against this signal rather than against calibrated px/s, so the
    property to hold on to is that it rises with speed and stays the same
    order of magnitude -- not that it equals it.
    """
    def measured(px_per_frame):
        f = m.OneEuro()
        f([0.0, 0.0], 0.0)
        t = 0.0
        for i in range(1, 200):
            t += 1 / 60
            f([i * px_per_frame, 0.0], t)
        return float(np.linalg.norm(f.dx_hat))

    slow, mid, fast = measured(2.0), measured(10.0), measured(30.0)
    assert slow < mid < fast
    assert 0.5 < mid / (10.0 * 60) < 3.0
