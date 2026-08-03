"""Smoothing primitives shared by the hand kinematics, the face pose and the
scale controller.

Everything in here is framerate-independent: the same gesture performed at
24fps and at 60fps produces the same motion, which matters because the frame
time of this pipeline swings with how much of the frame the mask covers.
"""
import numpy as np

# Tuning rule: jitter while holding still -> lower min_cutoff;
#              lag on fast moves          -> raise beta.
EURO_MIN_CUTOFF = 1.5             # Hz, smoothing floor at rest
EURO_BETA = 0.008                 # cutoff growth per px/s of speed
EURO_D_CUTOFF = 1.0               # derivative smoothing cutoff
MAX_DT = 0.1                      # dt clamp so a stall can't spike the filters


class OneEuro:
    """Speed-adaptive smoothing (Casiez et al.) over an np.float32 point.

    A fixed-alpha EMA has to choose between shivering at rest and lagging on
    fast moves; here the cutoff rises with speed, so landmarks are heavily
    filtered while you hold still and pass through nearly raw when you move.
    The internally smoothed derivative doubles as the velocity estimate.
    """

    def __init__(self, min_cutoff=EURO_MIN_CUTOFF, beta=EURO_BETA,
                 d_cutoff=EURO_D_CUTOFF):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_hat = None
        self.dx_hat = None
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        return 1.0 / (1.0 + 1.0 / (2.0 * np.pi * cutoff * dt))

    def __call__(self, x, t):
        x = np.asarray(x, dtype=np.float32)
        if self.x_hat is None:
            self.x_hat = x.copy()
            self.dx_hat = np.zeros_like(x)
            self.t = t
            return self.x_hat
        dt = float(np.clip(t - self.t, 1e-3, MAX_DT))
        self.t = t
        dx = (x - self.x_hat) / dt
        ad = self._alpha(self.d_cutoff, dt)
        self.dx_hat = self.dx_hat + ad * (dx - self.dx_hat)
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self.dx_hat))
        a = self._alpha(cutoff, dt)
        self.x_hat = self.x_hat + a * (x - self.x_hat)
        return self.x_hat

    def reset(self):
        """Drop the history so the next sample seeds instead of being lerped
        toward. Used when a face reappears after being lost -- without it the
        mask sweeps across the frame from wherever the face was last seen."""
        self.x_hat = None
        self.dx_hat = None
        self.t = None


def ease(current, target, dt, tau):
    """Exponential approach to `target` with time constant `tau`, correct at
    any frame time. `1 - exp(-dt/tau)` rather than a fixed lerp factor."""
    return current + (target - current) * (1.0 - float(np.exp(-dt / tau)))
