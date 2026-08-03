"""The animation system: every time-varying quantity a mask can ask for.

Masks do not keep their own clocks. They get an `AnimFrame` and read the
phases off it, which keeps them stateless enough to swap at runtime and keeps
all the timing in one place where it can be checked.

Everything is a function of wall time rather than of frame count, so the
animation runs at the same speed whatever the framerate -- and the glitch
bursts are derived from an integer hash of the time bucket rather than from a
random draw per frame, so they are reproducible and cannot fire twice in a row
because two frames landed close together.
"""
from dataclasses import dataclass

import numpy as np

SEGMENTS = 8                 # floating holo elements with independent phases
PULSE_PERIOD = 1.7           # s, the main energy pulse
BREATH_PERIOD = 5.3          # s, slow overall brightness swell
SWEEP_PERIOD = 2.4           # s, scan band down the visor
SWEEP_B_PERIOD = 3.7         # s, second, slower band
SPIN_PERIOD = 11.0           # s, reticle rotation
GLITCH_PERIOD = 4.5          # s, one burst window per period
GLITCH_LEN = 0.16            # s, burst duration
MAX_DT = 0.1                 # particle integration clamp


@dataclass
class AnimFrame:
    t: float
    dt: float
    pulse: float             # 0..1, the fast energy pulse
    breath: float            # 0..1, slow swell
    sweep: float             # 0..1, scan band position
    sweep_b: float           # 0..1, second scan band
    glitch: float            # 0..1, burst envelope (0 almost all the time)
    flicker: float           # ~0.9..1.1 multiplicative brightness
    spin: float              # rad
    seg: np.ndarray          # (SEGMENTS,) independent 0..1 phases
    energy: float            # 0..1 external motion energy, passed through


def _hash01(n):
    """Deterministic 0..1 from an integer. Keeps the glitch schedule stable
    across runs and independent of how the frames happen to land."""
    n = (int(n) * 0x9E3779B1) & 0xFFFFFFFF
    n ^= n >> 15
    n = (n * 0x85EBCA6B) & 0xFFFFFFFF
    n ^= n >> 13
    return (n & 0xFFFFFF) / float(0xFFFFFF)


class AnimationClock:
    def __init__(self, seed=11):
        rng = np.random.default_rng(seed)
        self._seg_freq = rng.uniform(0.17, 0.95, SEGMENTS)
        self._seg_phase = rng.uniform(0.0, 2 * np.pi, SEGMENTS)

    def sample(self, t, dt, energy=0.0):
        two_pi = 2 * np.pi
        seg = 0.5 + 0.5 * np.sin(two_pi * self._seg_freq * t + self._seg_phase)

        bucket = int(t // GLITCH_PERIOD)
        start = bucket * GLITCH_PERIOD + _hash01(bucket) * (GLITCH_PERIOD - GLITCH_LEN)
        into = t - start
        glitch = float(np.sin(np.pi * into / GLITCH_LEN)) if 0.0 <= into <= GLITCH_LEN else 0.0

        # Two incommensurable sines rather than a random draw: it reads as a
        # failing tube instead of as noise, and it is the same every run.
        flicker = 1.0 + 0.045 * np.sin(two_pi * 13.3 * t) + 0.03 * np.sin(two_pi * 7.1 * t + 1.2)

        return AnimFrame(
            t=t, dt=dt,
            pulse=float(0.5 + 0.5 * np.sin(two_pi * t / PULSE_PERIOD)),
            breath=float(0.5 + 0.5 * np.sin(two_pi * t / BREATH_PERIOD)),
            sweep=float((t % SWEEP_PERIOD) / SWEEP_PERIOD),
            sweep_b=float((t % SWEEP_B_PERIOD) / SWEEP_B_PERIOD),
            glitch=glitch,
            flicker=float(flicker),
            spin=float(two_pi * (t % SPIN_PERIOD) / SPIN_PERIOD),
            seg=seg.astype(np.float32),
            energy=float(np.clip(energy, 0.0, 1.0)),
        )


# Spawn strips in canonical face space: along the visor's top and bottom rims
# and off the left cheek plate. (u0, u1, v0, v1, weight)
_SPAWN = (
    (-2.5, 2.6, -1.30, -1.05, 0.42),
    (-2.3, 2.4,  0.70,  0.95, 0.34),
    (-2.1, -0.8, 1.30,  2.60, 0.24),
)


class ParticleField:
    """A small pool of motes in canonical face space.

    Canonical rather than pixel space so they inherit the head's position,
    rotation and the mask scale for free -- the particles turn with your head
    because they are authored on the same sheet as the plates.
    """

    def __init__(self, count=44, seed=5):
        self.count = count
        self._rng = np.random.default_rng(seed)
        self.pos = np.zeros((count, 2), dtype=np.float32)
        self.vel = np.zeros((count, 2), dtype=np.float32)
        self.life = np.zeros(count, dtype=np.float32)
        self.span = np.ones(count, dtype=np.float32)
        self.kind = self._rng.integers(0, 3, count)
        self._spawn(np.ones(count, dtype=bool))
        # Stagger the initial lives so they do not all expire together on the
        # first pass and pop as one.
        self.life *= self._rng.uniform(0.05, 1.0, count).astype(np.float32)

    def _spawn(self, mask):
        n = int(mask.sum())
        if not n:
            return
        weights = np.array([s[4] for s in _SPAWN], dtype=np.float64)
        pick = self._rng.choice(len(_SPAWN), size=n, p=weights / weights.sum())
        lo = np.array([[_SPAWN[i][0], _SPAWN[i][2]] for i in pick], dtype=np.float32)
        hi = np.array([[_SPAWN[i][1], _SPAWN[i][3]] for i in pick], dtype=np.float32)
        self.pos[mask] = lo + self._rng.random((n, 2)).astype(np.float32) * (hi - lo)
        # Mostly upward drift with a sideways spread, in canonical units/s.
        self.vel[mask] = np.stack([
            self._rng.uniform(-0.30, 0.30, n),
            self._rng.uniform(-0.85, -0.18, n),
        ], axis=1).astype(np.float32)
        self.span[mask] = self._rng.uniform(0.9, 2.3, n).astype(np.float32)
        self.life[mask] = self.span[mask]
        self.kind[mask] = self._rng.integers(0, 3, n)

    def update(self, dt, energy=0.0):
        """Advance and respawn. Returns (positions, alphas, kinds), where the
        alpha envelope fades in over the first fifth of a mote's life and out
        over the last half so nothing appears or vanishes abruptly."""
        dt = float(np.clip(dt, 0.0, MAX_DT))
        # Energy makes them livelier without making them faster to the point
        # of streaking.
        self.pos += self.vel * (dt * (1.0 + 0.8 * energy))
        self.life -= dt
        dead = self.life <= 0.0
        if dead.any():
            self._spawn(dead)

        frac = np.clip(self.life / np.maximum(self.span, 1e-3), 0.0, 1.0)
        alpha = np.minimum((1.0 - frac) / 0.2, frac / 0.5)
        return self.pos, np.clip(alpha, 0.0, 1.0).astype(np.float32), self.kind
