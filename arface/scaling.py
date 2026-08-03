"""The scaling controller: one number, kept smooth.

Separate from the gesture on purpose. The gesture says what size the user is
asking for; this decides how the mask gets there. Anything else that wants to
drive the size -- the keyboard nudge, a preset, a future gesture -- feeds the
same controller and inherits the same smoothing and the same limits.
"""
import numpy as np

from .filters import ease

SCALE_TAU = 0.11            # s, how quickly the mask follows the gesture
SCALE_SNAP = 0.0015         # below this the ease is finished; stop drifting
MIN_SCALE, MAX_SCALE = 0.55, 2.2


class ScaleController:
    """Framerate-independent easing toward a target scale, with hard limits.

    The ease is what makes the resize read as fluid rather than as the mask
    tracking finger noise one-to-one: the gesture's own filtering removes the
    jitter, and this removes the steps.
    """

    def __init__(self, value=1.0, tau=SCALE_TAU,
                 min_scale=MIN_SCALE, max_scale=MAX_SCALE):
        self.min_scale, self.max_scale = min_scale, max_scale
        self.tau = tau
        self.value = self._clamp(value)
        self.target = self.value

    def _clamp(self, v):
        return float(np.clip(v, self.min_scale, self.max_scale))

    def update(self, target, dt):
        self.target = self._clamp(target)
        if abs(self.target - self.value) < SCALE_SNAP:
            self.value = self.target
        else:
            self.value = float(ease(self.value, self.target, dt, self.tau))
        return self.value

    @property
    def settled(self):
        return abs(self.target - self.value) < SCALE_SNAP
