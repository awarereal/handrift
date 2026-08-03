"""Face detection and tracking.

Turns a frame of mediapipe FaceMesh landmarks into one 2x3 affine that maps
*canonical face space* onto the frame, plus a fade alpha that handles the face
being lost. Nothing downstream ever sees a landmark index.

Canonical face space
--------------------
Origin at the pupil midpoint, u to the right, v down, one unit = half the
inter-pupillary distance. So the eyes sit at (-1, 0) and (1, 0), the chin near
(0, 3.4), the face silhouette near u = +-2.3. Masks are drawn in these units
and are therefore automatically the right size and orientation on any face at
any distance -- which is the whole point of the split, and what makes swapping
in a different mask a change to one file under masks/.

Why an affine, and why fit it over a dozen points
-------------------------------------------------
Three points (two eyes and the chin) are enough to define an affine, but each
one carries mediapipe's per-landmark noise straight into the mask, and a
wobble in the chin landmark shears the whole thing. Fitting six affine
parameters to twelve rigid correspondences in a least-squares sense averages
that noise down instead, and the residual is spread over the whole face rather
than concentrated wherever the mask happens to be anchored.

An affine also gets head rotation for free: roll turns both basis vectors,
yaw shortens the u basis, pitch shortens the v basis, and distance scales
both. That covers everything a flat mask can honestly represent.
"""
from dataclasses import dataclass

import numpy as np

from .filters import OneEuro, ease

# --- Landmark ids ----------------------------------------------------------
# mediapipe FaceMesh, 468-landmark (non-refined) topology. Names are by
# *image* side: `a` is the smaller-x eye, `b` the larger-x one, which stays
# true whether or not the feed is mirrored.
EYE_A_OUT, EYE_A_IN = 33, 133
EYE_B_IN, EYE_B_OUT = 362, 263
NASION, BRIDGE = 168, 6
NOSE_TIP, SUBNASALE = 1, 2
CHIN = 152
SIDE_A, SIDE_B = 234, 454
FOREHEAD = 10

# --- Canonical anchors -----------------------------------------------------
# Standard adult facial proportions expressed in half-IPD units (IPD ~63mm, so
# one unit ~31.5mm). These do not have to match any particular face: the
# least-squares fit below absorbs individual variation as a small global
# adjustment rather than as a distortion.
CANON = {
    "eye_a_out":  (-1.48,  0.02),
    "eye_a_in":   (-0.52,  0.02),
    "eye_b_in":   ( 0.52,  0.02),
    "eye_b_out":  ( 1.48,  0.02),
    "eye_a":      (-1.00,  0.00),
    "eye_b":      ( 1.00,  0.00),
    "eye_mid":    ( 0.00,  0.00),
    "nasion":     ( 0.00, -0.18),
    "bridge":     ( 0.00,  0.30),
    "nose_tip":   ( 0.00,  1.45),
    "subnasale":  ( 0.00,  1.78),
    "chin":       ( 0.00,  3.40),
    "side_a":     (-2.30,  0.50),
    "side_b":     ( 2.30,  0.50),
    "forehead":   ( 0.00, -2.30),
    "brow_a":     (-1.15, -0.85),
    "brow_b":     ( 1.15, -0.85),
    "temple_a":   (-2.15, -0.75),
    "temple_b":   ( 2.15, -0.75),
    "cheek_a":    (-1.95,  1.35),
    "cheek_b":    ( 1.95,  1.35),
    "jaw_a":      (-1.75,  2.45),
    "jaw_b":      ( 1.75,  2.45),
    "mouth_a":    (-0.80,  2.25),
    "mouth_b":    ( 0.80,  2.25),
    "mouth_mid":  ( 0.00,  2.20),
    "crown":      ( 0.00, -3.05),
}

# The mask scales about this point rather than the origin, so growing it keeps
# the face centred inside it instead of pushing it up out of the eye line.
CANON_CENTER = np.array([0.0, 1.15], dtype=np.float32)

# Correspondences used for the fit. Deliberately all rigid: no lip, eyelid or
# eyebrow landmarks, which move when you talk, blink or raise your brows and
# would drag the whole mask with them.
FIT_POINTS = (
    (EYE_A_OUT, "eye_a_out"), (EYE_A_IN, "eye_a_in"),
    (EYE_B_IN, "eye_b_in"), (EYE_B_OUT, "eye_b_out"),
    (NASION, "nasion"), (BRIDGE, "bridge"),
    (NOSE_TIP, "nose_tip"), (SUBNASALE, "subnasale"),
    (CHIN, "chin"), (SIDE_A, "side_a"), (SIDE_B, "side_b"),
    (FOREHEAD, "forehead"),
)

_FIT_IDS = np.array([i for i, _ in FIT_POINTS], dtype=np.intp)
# Design matrix [u, v, 1] for the fit set, built once. The normal-equations
# solve below is then a 3x3 inverse against a 12x2 right-hand side.
_FIT_DESIGN = np.array([[*CANON[name], 1.0] for _, name in FIT_POINTS],
                       dtype=np.float64)
_FIT_PINV = np.linalg.pinv(_FIT_DESIGN)          # (3, 12), constant

# --- Tuning ----------------------------------------------------------------
FACE_GRACE_FRAMES = 3       # frames the face may vanish before the mask fades
FACE_FADE_TAU = 0.22        # s, fade-out once the grace window is spent
FACE_RISE_TAU = 0.12        # s, fade-in on re-acquisition
FACE_DROP_ALPHA = 0.02      # below this the pose is dropped entirely

# Face motion is slower and steadier than fingertip motion, so it takes more
# smoothing at rest; beta still opens the filter up on a fast head turn.
POSE_MIN_CUTOFF = 1.1
POSE_BETA = 0.010
LINEAR_MIN_CUTOFF = 0.9
LINEAR_BETA = 0.006
HINT_TAU = 0.18             # s, smoothing on the yaw/pitch parallax hints

# Canonical ratio of (eye line -> nose tip) to (eye line -> chin); the pitch
# hint is how far the real face departs from it. Measured from the midpoint of
# the two outer eye corners, which is the same origin `_pose_hints` uses and
# is not quite the canonical origin -- taking the ratio from (0, 0) instead
# leaves a constant tilt in the hint on a perfectly level head.
_EYE_LINE_V = 0.5 * (CANON["eye_a_out"][1] + CANON["eye_b_out"][1])
_PITCH_REF = ((CANON["nose_tip"][1] - _EYE_LINE_V)
              / (CANON["chin"][1] - _EYE_LINE_V))


def canon(name, du=0.0, dv=0.0):
    """A named canonical anchor, optionally offset. Masks build their geometry
    out of these rather than out of bare numbers, so a plate stays pinned to
    the brow or the jaw even where the constants above are imperfect."""
    u, v = CANON[name]
    return np.array([u + du, v + dv], dtype=np.float32)


def lerp(a, b, f):
    """Blend two canonical anchors. `lerp(canon('mouth_a'), canon('jaw_a'), .4)`
    reads as a place on the face, which is what mask geometry wants."""
    return np.asarray(a, dtype=np.float32) * (1.0 - f) + np.asarray(b, dtype=np.float32) * f


def landmark_array(landmarks, w, h):
    """All landmarks as an (N, 2) float32 array of pixel coordinates."""
    return np.array([(lm.x * w, lm.y * h) for lm in landmarks], dtype=np.float32)


def solve_affine(observed):
    """Least-squares 2x3 affine taking canonical space to the observed points.

    `observed` is the (12, 2) block of pixel coordinates in FIT_POINTS order.
    The design matrix is constant, so its pseudo-inverse is precomputed and
    this is one (3, 12) x (12, 2) product per frame.
    """
    return (_FIT_PINV @ observed.astype(np.float64)).T.astype(np.float32)


def apply_affine(affine, pts):
    """Transform an (N, 2) array of canonical points into frame pixels."""
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float32))
    return pts @ affine[:, :2].T + affine[:, 2]


@dataclass
class FacePose:
    """One frame of face pose. `affine` maps canonical space to frame pixels;
    everything else is derived from it and is here for the interface and for
    parallax, not for placement."""
    affine: np.ndarray            # (2, 3) float32, canonical -> frame px
    alpha: float                  # 0..1 mask opacity (fades when tracking drops)
    tracked: bool                 # a face was actually seen this frame
    scale: float                  # px per canonical unit
    roll: float                   # rad, image-plane rotation
    yaw: float                    # -1..1, signed left/right turn hint
    pitch: float                  # -1..1, signed up/down tilt hint
    missing: int                  # consecutive frames without a detection

    def to_frame(self, pts, scale=1.0):
        """Canonical points -> frame pixels, with the mask scale applied about
        CANON_CENTER so the face stays centred as the mask grows."""
        pts = np.atleast_2d(np.asarray(pts, dtype=np.float32))
        if scale != 1.0:
            pts = CANON_CENTER + (pts - CANON_CENTER) * scale
        return apply_affine(self.affine, pts)

    def bbox(self, pts, scale=1.0, pad=0):
        """Integer bounding box of some canonical points in frame space."""
        f = self.to_frame(pts, scale)
        return (int(np.floor(f[:, 0].min())) - pad, int(np.floor(f[:, 1].min())) - pad,
                int(np.ceil(f[:, 0].max())) + pad, int(np.ceil(f[:, 1].max())) + pad)


class FaceTracker:
    """mediapipe FaceMesh landmarks in, a filtered FacePose out.

    Loss handling is the reason this is a class and not a function. mediapipe
    drops a frame here and there even with a face sitting still in view, and a
    mask that blinks out on every dropped frame is unusable. So: a short grace
    window holds the last pose outright, and only past that does the mask fade
    -- frozen in place, not snapped to the origin. Coming back from a full
    loss reseeds the filters instead of lerping, so the mask appears on the
    face rather than flying in from wherever it was last seen.
    """

    def __init__(self):
        self._f_trans = OneEuro(POSE_MIN_CUTOFF, POSE_BETA)
        self._f_linear = OneEuro(LINEAR_MIN_CUTOFF, LINEAR_BETA)
        self.affine = None
        self.alpha = 0.0
        self.missing = 0
        self.yaw = 0.0
        self.pitch = 0.0
        self._lost = True

    def update(self, landmarks, w, h, now, dt):
        """`landmarks` is a mediapipe landmark list, or None when no face was
        detected. Returns a FacePose, or None while nothing is on screen."""
        if landmarks is not None:
            pts = landmark_array(landmarks, w, h)
            if len(pts) > int(_FIT_IDS.max()):
                self._observe(pts[_FIT_IDS], pts, now, dt)
            else:                                  # truncated landmark list
                landmarks = None
        if landmarks is None:
            self.missing += 1
            if self.affine is None:
                return None
            if self.missing > FACE_GRACE_FRAMES:
                self.alpha = ease(self.alpha, 0.0, dt, FACE_FADE_TAU)
                if self.alpha < FACE_DROP_ALPHA:
                    self._forget()
                    return None

        return self._pose(tracked=landmarks is not None)

    def _observe(self, fit_pts, all_pts, now, dt):
        raw = solve_affine(fit_pts)
        if self._lost:
            # Seed rather than lerp: a filter still holding the pose from
            # before the loss would sweep the mask across the frame.
            self._f_trans.reset()
            self._f_linear.reset()
            self.alpha = 0.0
        trans = self._f_trans(raw[:, 2], now)
        linear = self._f_linear(raw[:, :2].reshape(4), now)
        self.affine = np.empty((2, 3), dtype=np.float32)
        self.affine[:, :2] = linear.reshape(2, 2)
        self.affine[:, 2] = trans

        yaw, pitch = _pose_hints(all_pts)
        self.yaw = ease(self.yaw, yaw, dt, HINT_TAU)
        self.pitch = ease(self.pitch, pitch, dt, HINT_TAU)

        self.missing = 0
        self._lost = False
        self.alpha = ease(self.alpha, 1.0, dt, FACE_RISE_TAU)

    def _pose(self, tracked):
        a = self.affine
        return FacePose(
            affine=a,
            alpha=float(np.clip(self.alpha, 0.0, 1.0)),
            tracked=tracked,
            scale=float(np.hypot(a[0, 0], a[1, 0])),
            roll=float(np.arctan2(a[1, 0], a[0, 0])),
            yaw=float(self.yaw),
            pitch=float(self.pitch),
            missing=self.missing,
        )

    def _forget(self):
        self.affine = None
        self.alpha = 0.0
        self._lost = True
        self._f_trans.reset()
        self._f_linear.reset()


def _pose_hints(pts):
    """Signed yaw / pitch in roughly -1..1, from raw landmark asymmetry.

    They cannot come out of the affine: a least-squares affine fit maps the
    canonical face onto the observed one, so a turned head shows up as a
    shortened basis vector with no sign attached. Comparing the nose tip's
    distance to each eye corner does carry the sign, and costs two norms.

    Positive yaw means the head is turned toward +x, i.e. image right: the
    nose has swung toward the `b` eye and away from the `a` eye.
    """
    nose = pts[NOSE_TIP]
    da = float(np.linalg.norm(nose - pts[EYE_A_OUT]))
    db = float(np.linalg.norm(nose - pts[EYE_B_OUT]))
    yaw = (da - db) / (db + da + 1e-6) * 2.4

    eye_mid = (pts[EYE_A_OUT] + pts[EYE_B_OUT]) * 0.5
    axis = pts[CHIN] - eye_mid
    span = float(np.linalg.norm(axis)) + 1e-6
    along = float(np.dot(nose - eye_mid, axis)) / (span * span)
    pitch = (along / _PITCH_REF - 1.0) * 2.0

    return float(np.clip(yaw, -1.0, 1.0)), float(np.clip(pitch, -1.0, 1.0))
