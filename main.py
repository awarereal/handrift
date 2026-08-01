"""
Hand-Reactive Thermal / Halftone Filter  -  rift interface edition
------------------------------------------------------------------
Live webcam with a two-band treatment driven by your hands, embedded in a
fractured, asymmetric "rift" interface: the feed sits off-center on a dark
canvas, three edge slices are sheared out of it along visible seams, ghost
echoes extend past the window, and the whole structure parallaxes subtly
with your hand position and speed.

    2 open hands  -> SLAB: a perspective-warped plane stretched between
                     your index fingertips.
    1 hand / fist -> SPOTLIGHT: soft circle on your fingertips, scaling
                     with spread (tighter when curled).
    0 hands       -> plain feed; the interface settles into an idle drift
                     and the rifts partially heal.

Inside the treated window, top half is a thermal/IR ramp, bottom half is a
real circular-dot halftone in riso ink/paper pairs, with a soft seam.

Tracking: mediapipe hands (full model) on a half-res copy, then a per-hand
One Euro filter for jitter-free position plus smoothed velocity/direction.
The same kinematics drive the interface motion and telemetry readouts.

Nothing is ever written to disk; frames exist only in RAM.

Install:
    pip install -r requirements.txt   # mediapipe must stay < 0.10.30

Run:
    python main.py [--camera N] [--no-mirror]

Controls:
    q, Esc  quit (closing the window works too)
    space   hold the current frame
    p       step to the next palette
    [ / ]   shrink / grow the hand overlay
    - / =   dot size down / up
    t       toggle tilt (perspective on/off)
"""

import argparse
import time
from dataclasses import dataclass, field

import cv2
import mediapipe as mp
import numpy as np

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
FRAME_W, FRAME_H = 1280, 720
PROC_SCALE = 0.5                  # mediapipe input scale; the landmark model crops
                                  # the hand ROI from this image, so 640x360 gives
                                  # visibly better fingertip precision than 448x252

GRAIN_STRENGTH = 5
FEATHER_KSIZE = 25
SEAM_BLEND_PX = 34
ROI_PADDING = 50

BAND_HALF_THICKNESS = 130         # slab half-height at the near edge
BAND_EXTEND = 60
SLAB_TILT = 0.42                  # 0 = flat rect, higher = more perspective

SPOTLIGHT_BASE_RADIUS = 95
SPOTLIGHT_SPREAD_GAIN = 0.9

PALETTE_PERIOD = 9.0
PALETTE_STEP_TAU = 0.35           # s, how fast a manual palette step catches up
PALETTE_SHIFT = 0.0               # eased offset into the palette cycle
PALETTE_TARGET = 0.0              # where the p key has asked it to go
PAUSED = False                    # holding the last composed frame

# Kinematic tracking (One Euro filter) --------------------------------------
# Tuning rule: jitter while holding still -> lower EURO_MIN_CUTOFF;
#              lag on fast moves          -> raise EURO_BETA.
EURO_MIN_CUTOFF = 1.5             # Hz, smoothing floor at rest
EURO_BETA = 0.008                 # cutoff growth per px/s of speed
EURO_D_CUTOFF = 1.0               # derivative smoothing cutoff
DIR_DEADBAND = 40.0               # px/s below which direction reads as none
HAND_GRACE_FRAMES = 5             # frames a hand may vanish before state resets
MAX_DT = 0.1                      # dt clamp so a stall can't spike the filters

SIZE_MULT = 1.0
DOT_CELL = 9                      # halftone pitch; 7 moires badly after IG compression
TILT_ON = True

# --- Rift interface --------------------------------------------------------
CANVAS_W, CANVAS_H = 1600, 920    # composition buffer; window is scaled to fit
FEED_X, FEED_Y = 256, 56          # feed home: unequal margins are the point
                                  # (left rail 256, top 56, right 64, bottom 144)

BG = (14, 13, 12)                 # lifted charcoal, not pure black
CHROME_HI = (208, 216, 224)       # primary segments / brackets / live values
CHROME_MID = (96, 99, 104)        # secondary strokes and labels
CHROME_LO = (52, 54, 58)          # hairlines, dead zones, absent readouts

# Cut slices: punched out of the aperture and redrawn displaced, opening dark
# rift seams. src is in feed space; base is the home displacement; gain is px
# of parallax at full focus deflection (signs mixed so layers shear, not slide
# together).
CUT_SLICES = [
    dict(name="cutA", src=(880, 0, 400, 96),   base=(24, -20), gain=(6, 4)),
    dict(name="cutB", src=(0, 180, 72, 540),   base=(-36, 14), gain=(-9, -6)),
    dict(name="cutC", src=(320, 664, 704, 56), base=(18, 26),  gain=(7, 0)),
]
# Echo slices: dimmed ghosts drawn UNDER the feed, partially outside it.
ECHO_SLICES = [
    dict(name="echoR", src=(1160, 120, 120, 440), base=(140, 24),
         gain=(14, 10), dim=0.55, outline=("top", "left")),
    dict(name="echoT", src=(96, 0, 384, 64), base=(-44, -48),
         gain=(-18, -12), dim=0.45, outline=("bottom", "right")),
]

FOCUS_TAU = 0.25                  # s, hand-position smoothing for parallax
ENERGY_ATTACK, ENERGY_RELEASE = 0.08, 0.5
ENERGY_SPEED_FULL = 1200.0        # px/s that counts as full energy
RIFT_BREATHE = 0.35               # how much seams widen at full energy
IDLE_AFTER = 1.2                  # s without hands before idle drift starts
IDLE_HEAL = 0.7                   # rifts relax toward this fraction when idle
FLASH_TAU = 0.1                   # s, state-change acknowledgment decay

SCREEN_ANGLE_DEG = 22.5           # rotate the dot lattice; 0 looks computer-generated
THERMAL_LEVELS = 11               # quantize the IR ramp into visible contour bands
TRAIL_DECAY = 0.72                # 0 = no trails, higher = longer smear
DEPTH_SHADE = 0.45                # how much the far edge of the slab darkens
HUD_TEXT = "day 1 // mediapipe"

FINGERTIP_IDS = [4, 8, 12, 16, 20]
INDEX_TIP_ID = 8

# Gesture detection ---------------------------------------------------------
# Finger counts use a Schmitt trigger: you must reach OPEN_AT to be called
# open, and fall to CLOSE_AT to be called closed. The dead zone between them
# is what stops the design strobing when you hover at the threshold.
OPEN_AT = 3                       # >= this many extended fingers -> open
CLOSE_AT = 1                      # <= this many extended fingers -> closed
GESTURE_HOLD_FRAMES = 3           # frames a new state must persist to commit

FIST_BASE_RADIUS = 55             # tighter circle for a curled hand
FIST_SPREAD_GAIN = 0.5

OUTLINE_COLOR = (215, 228, 240)

# ---------------------------------------------------------------------------
# Palettes
# ---------------------------------------------------------------------------
RISO_PALETTES = [
    ((92, 62, 10),  (214, 240, 250)),   # teal ink        / warm cream
    ((150, 74, 33), (226, 238, 246)),   # cornflower ink  / cool paper
    ((48, 42, 200), (200, 232, 250)),   # bright red ink  / cream
    ((120, 40, 90), (235, 228, 246)),   # violet ink      / blush paper
    ((60, 92, 24),  (210, 242, 240)),   # hunter green    / mint paper
    ((60, 30, 120), (215, 235, 250)),   # burgundy ink    / cream
]

# Brighter IR ramp: near-black -> blue -> cyan -> yellow -> red -> white.
_THERMAL_STOPS_RGB = [
    (8, 4, 40),
    (20, 40, 170),
    (0, 170, 210),
    (60, 220, 130),
    (250, 220, 40),
    (240, 90, 40),
    (255, 250, 235),
]


def _build_lut(stops_rgb):
    xs = np.linspace(0, 255, len(stops_rgb))
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.interp(np.arange(256), xs, [s[c] for s in stops_rgb])
    return lut[:, ::-1].copy()  # RGB -> BGR


THERMAL_LUT = _build_lut(_THERMAL_STOPS_RGB)


def _build_thermal_ramps():
    """Fold contour quantization, the IR ramp and the scanline darkening into
    two 256-entry BGR tables. All three are per-value maps on an 8-bit input,
    so baking them once turns what was three full-frame float passes per frame
    into a pair of gathers, with bit-identical output."""
    v = np.arange(256, dtype=np.uint8)
    if THERMAL_LEVELS > 1:
        step = 255.0 / (THERMAL_LEVELS - 1)
        v = (np.round(v.astype(np.float32) / step) * step).astype(np.uint8)
    base = THERMAL_LUT[v]
    dark = (base.astype(np.float32) * 0.88).astype(np.uint8)
    return base.reshape(1, 256, 3), dark.reshape(1, 256, 3)


THERMAL_RAMP, THERMAL_RAMP_DARK = _build_thermal_ramps()

_clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
_dist_cache = {}


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------
# One oversized noise plate, crops taken at a random offset per frame: the
# grain look survives, the per-frame full-res gaussian generation does not.
_rng = np.random.default_rng(7)
# Stored 3-channel (the same grain in each) so the crop can go straight into
# cv2.add, whose saturating uint8 add replaces an int16 round trip through
# numpy for the same result at a fraction of the cost.
_NOISE_BANK = np.repeat((_rng.standard_normal(
    (FRAME_H + 64, FRAME_W + 64), dtype=np.float32) * GRAIN_STRENGTH
).astype(np.int16)[:, :, None], 3, axis=2)


def add_grain(img):
    h, w = img.shape[:2]
    oy = int(_rng.integers(0, _NOISE_BANK.shape[0] - h + 1))
    ox = int(_rng.integers(0, _NOISE_BANK.shape[1] - w + 1))
    return cv2.add(img, _NOISE_BANK[oy:oy + h, ox:ox + w], dtype=cv2.CV_8U)


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def riso_colors(t):
    n = len(RISO_PALETTES)
    # PALETTE_SHIFT lets the p key skip ahead. It is eased toward its target
    # rather than jumped, so a manual step runs through the same crossfade the
    # automatic cycle uses, only faster.
    pos = ((t + PALETTE_SHIFT) / PALETTE_PERIOD) % n
    i = int(pos)
    f = _smoothstep(pos - i)
    (ink_a, paper_a) = RISO_PALETTES[i]
    (ink_b, paper_b) = RISO_PALETTES[(i + 1) % n]
    ink = tuple(int(a * (1 - f) + b * f) for a, b in zip(ink_a, ink_b, strict=True))
    paper = tuple(int(a * (1 - f) + b * f) for a, b in zip(paper_a, paper_b, strict=True))
    return ink, paper


def _dot_distance_field(h, w, cell, angle_deg=SCREEN_ANGLE_DEG):
    """Distance from each pixel to the nearest lattice point of a rotated
    dot screen. Rotating the coordinates before the modulo gives a real
    angled screen -- an axis-aligned grid is the main thing that makes
    code-generated halftone read as fake.

    Keyed on (cell, angle) at full-frame size and sliced, NOT on (h, w):
    spotlight ROIs and rectified slab panels change size every frame as the
    hands move, so a size-keyed cache missed on nearly every call and paid
    for a fresh mgrid + sqrt each time. Every value derives from absolute
    pixel coordinates, so a top-left slice of the big field is exactly the
    field built at that size.
    """
    key = (cell, angle_deg)
    field = _dist_cache.get(key)
    if field is None or field.shape[0] < h or field.shape[1] < w:
        fh, fw = max(h, FRAME_H), max(w, FRAME_W)
        yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
        th = np.radians(angle_deg)
        cs, sn = np.cos(th), np.sin(th)
        xr = xx * cs + yy * sn
        yr = -xx * sn + yy * cs
        c = cell / 2.0
        dx = (xr % cell) - c
        dy = (yr % cell) - c
        field = np.sqrt(dx * dx + dy * dy)
        if len(_dist_cache) > 4:      # entries are full-frame now, so keep few
            _dist_cache.clear()
        _dist_cache[key] = field
    return field[:h, :w]


def halftone_dots(gray, ink_color, paper_color, cell=None):
    """True AM halftone: one circle per grid cell, radius driven by the
    local average brightness. Dark areas -> fat dots that merge; bright
    areas -> tiny dots or bare paper."""
    cell = cell or DOT_CELL
    h, w = gray.shape
    gh, gw = max(h // cell, 1), max(w // cell, 1)

    small = cv2.resize(gray, (gw, gh), interpolation=cv2.INTER_AREA)
    ink_amt = 1.0 - small.astype(np.float32) / 255.0
    # sqrt so dot AREA tracks ink amount linearly, like a real screen
    radius = np.sqrt(np.clip(ink_amt, 0, 1)) * (cell * 0.78)

    r_up = cv2.resize(radius, (gw * cell, gh * cell),
                      interpolation=cv2.INTER_NEAREST)
    r_full = np.zeros((h, w), dtype=np.float32)
    r_full[:r_up.shape[0], :r_up.shape[1]] = r_up[:h, :w]

    mask = _dot_distance_field(h, w, cell) <= r_full

    # Misregistration fringe: faint second ink pass, offset a hair.
    fringe = np.roll(mask, shift=(1, 2), axis=(0, 1)) & ~mask

    # Paint through a table instead of by boolean assignment: `out[mask] = ink`
    # over a full-frame mask was the most expensive single operation in the
    # whole pipeline (~19ms at 1280x720, plus ~4ms for the fringe pass).
    # Encoding paper/ink/fringe as 0/1/2 and running one cv2.LUT produces the
    # identical image about 20x faster. mask and fringe are disjoint by
    # construction, so code 3 never occurs.
    codes = mask.astype(np.uint8)
    codes += fringe.astype(np.uint8) * 2

    lut = np.zeros((1, 256, 3), dtype=np.uint8)
    lut[0, 0] = paper_color
    lut[0, 1] = ink_color
    lut[0, 2] = (0.55 * np.array(ink_color)
                 + 0.45 * np.array(paper_color)).astype(np.uint8)
    return cv2.LUT(cv2.cvtColor(codes, cv2.COLOR_GRAY2BGR), lut)


def thermal_style(gray, t):
    # THERMAL_RAMP already carries the contour quantization (hard temperature
    # bands, the way a real IR camera reads -- smooth gradients turn to mush
    # under Instagram's bitrate). Every third row comes from the darkened
    # table instead, for the scanline. cv2.LUT rather than numpy fancy
    # indexing: same gather, an order of magnitude faster.
    gray3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    colored = cv2.LUT(gray3, THERMAL_RAMP)
    colored[::3] = cv2.LUT(np.ascontiguousarray(gray3[::3]), THERMAL_RAMP_DARK)

    phase = t % 3.5
    if phase < 0.3:
        h, w = gray.shape
        rng = np.random.default_rng(int(t * 24))
        for _ in range(int(rng.integers(2, 5))):
            y = int(rng.integers(0, max(h - 1, 1)))
            band_h = int(rng.integers(2, 10))
            shift = int(rng.integers(-22, 22))
            y2 = min(y + band_h, h)
            if y2 > y and shift != 0:
                colored[y:y2] = np.roll(colored[y:y2], shift, axis=1)
        colored[..., 2] = np.roll(colored[..., 2], 2, axis=1)

    return colored


def style_panel(gray, ink_color, paper_color, t):
    """Top half thermal, bottom half halftone, soft seam between.

    The ramp is exactly 0 above the seam band and exactly 1 below it, so only
    the rows inside the band need the float composite and the rest are plain
    copies. Blending the full panel cost two full-size float conversions and a
    multiply-add every frame to serve a band a few dozen rows tall.
    """
    rh = gray.shape[0]
    top = thermal_style(gray, t)
    bottom = halftone_dots(gray, ink_color, paper_color)

    mid = rh / 2.0
    ramp = _smoothstep((np.arange(rh, dtype=np.float32) - (mid - SEAM_BLEND_PX))
                       / (2.0 * SEAM_BLEND_PX))
    band = np.nonzero((ramp > 0.0) & (ramp < 1.0))[0]
    if band.size:
        r0, r1 = int(band[0]), int(band[-1]) + 1
    else:                                   # degenerate panel: hard seam
        r0 = r1 = int(np.searchsorted(ramp, 1.0))

    combined = np.empty_like(top)
    combined[:r0] = top[:r0]
    combined[r1:] = bottom[r1:]
    if r1 > r0:
        a = ramp[r0:r1, None, None]
        combined[r0:r1] = (top[r0:r1].astype(np.float32) * (1.0 - a)
                           + bottom[r0:r1].astype(np.float32) * a).astype(np.uint8)
    return add_grain(combined)


def landmark_pt(landmarks, idx, w, h):
    lm = landmarks[idx]
    return np.array([lm.x * w, lm.y * h], dtype=np.float32)


def fingertip_centroid(landmarks, w, h):
    pts = np.array([landmark_pt(landmarks, i, w, h) for i in FINGERTIP_IDS])
    return pts.mean(axis=0)


def fingertip_spread(landmarks, w, h):
    """Widest distance between any two fingertips, as one broadcast pairwise
    norm rather than a Python double loop over the 10 pairs."""
    pts = np.array([landmark_pt(landmarks, i, w, h) for i in FINGERTIP_IDS])
    return float(np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1).max())


# --- Gesture ---------------------------------------------------------------
# Tip / PIP pairs. Thumb uses IP (3) since it has no true PIP joint.
_FINGER_JOINTS = [(4, 3), (8, 6), (12, 10), (16, 14), (20, 18)]


def count_extended(landmarks, w, h):
    """Count extended fingers using distance-from-wrist rather than raw y.

    Comparing tip.y < pip.y is the usual shortcut and it fails the moment
    you rotate your wrist or point sideways. Measuring whether the tip sits
    farther from the wrist than its own middle joint is rotation-invariant,
    so a fist reads as a fist no matter which way your hand is facing.
    """
    wrist = landmark_pt(landmarks, 0, w, h)
    # Palm size normalises for how close the hand is to the camera.
    palm = float(np.linalg.norm(landmark_pt(landmarks, 9, w, h) - wrist)) + 1e-6

    n = 0
    for tip_id, pip_id in _FINGER_JOINTS:
        tip_d = float(np.linalg.norm(landmark_pt(landmarks, tip_id, w, h) - wrist))
        pip_d = float(np.linalg.norm(landmark_pt(landmarks, pip_id, w, h) - wrist))
        # 6% of palm width of clearance, so a half-curled finger doesn't flicker
        if tip_d > pip_d + 0.06 * palm:
            n += 1
    return n


def update_gesture(entry, extended):
    """Schmitt trigger + frame hold. Returns True if the hand is open."""
    if extended >= OPEN_AT:
        want = True
    elif extended <= CLOSE_AT:
        want = False
    else:
        want = entry["open"]          # dead zone: keep whatever we had

    if want == entry["open"]:
        entry["pending"], entry["count"] = None, 0
    else:
        if want == entry["pending"]:
            entry["count"] += 1
        else:
            entry["pending"], entry["count"] = want, 1
        if entry["count"] >= GESTURE_HOLD_FRAMES:
            entry["open"] = want
            entry["pending"], entry["count"] = None, 0

    return entry["open"]


# --- Kinematics ------------------------------------------------------------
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


def _new_gesture_entry():
    return {"open": True, "pending": None, "count": 0}


@dataclass
class HandState:
    """Filtered per-hand kinematics, consumed by the effects and the rift UI."""
    label: str
    pos: np.ndarray = None          # fingertip centroid, px
    index_tip: np.ndarray = None    # slab endpoint, px
    vel: np.ndarray = None          # px/s
    speed: float = 0.0
    direction: np.ndarray = None    # unit vector, zeros under DIR_DEADBAND
    spread: float = 0.0             # fingertip spread, px
    is_open: bool = True
    extended: int = 0
    last_t: float = 0.0
    missing: int = 0                # consecutive frames unseen
    _f_pos: OneEuro = field(default_factory=OneEuro, repr=False)
    _f_tip: OneEuro = field(default_factory=OneEuro, repr=False)
    _f_spread: OneEuro = field(default_factory=OneEuro, repr=False)
    _gesture: dict = field(default_factory=_new_gesture_entry, repr=False)


class HandTracker:
    """Per-hand kinematics keyed by handedness label.

    Filters are seeded (not lerped) on first sight so a reappearing hand
    never sweeps across the frame, and a short grace window keeps state
    alive through 1-2 frame mediapipe dropouts so the overlay doesn't pop
    on re-lock.
    """

    def __init__(self):
        self.hands = {}

    def update(self, observations, now):
        for label, obs in observations.items():
            hs = self.hands.get(label)
            if hs is None:
                hs = self.hands[label] = HandState(label=label)
            hs.missing = 0
            hs.pos = hs._f_pos(obs["centroid"], now)
            hs.index_tip = hs._f_tip(obs["index_tip"], now)
            hs.spread = float(hs._f_spread(
                np.array([obs["spread"]], dtype=np.float32), now)[0])
            hs.vel = hs._f_pos.dx_hat.copy()
            hs.speed = float(np.linalg.norm(hs.vel))
            hs.direction = (hs.vel / hs.speed if hs.speed >= DIR_DEADBAND
                            else np.zeros(2, dtype=np.float32))
            hs.extended = obs["extended"]
            hs.is_open = update_gesture(hs._gesture, obs["extended"])
            hs.last_t = now
        for label in list(self.hands):
            if label not in observations:
                hs = self.hands[label]
                hs.missing += 1
                if hs.missing > HAND_GRACE_FRAMES:
                    del self.hands[label]
        return self.hands


def assign_labels(entries, tracker):
    """entries: list of (label, obs). Mediapipe occasionally reports the same
    handedness for both hands; when that happens, the observation closest to
    that label's previous position keeps it and the other takes the free
    label -- matched by proximity rather than list order, which mediapipe
    shuffles between frames."""
    out = {}
    for label, obs in entries:
        if label not in out:
            out[label] = obs
            continue
        other = "Right" if label == "Left" else "Left"
        prev = tracker.hands.get(label)
        if prev is not None and prev.pos is not None:
            d_new = float(np.linalg.norm(obs["centroid"] - prev.pos))
            d_old = float(np.linalg.norm(out[label]["centroid"] - prev.pos))
            if d_new < d_old:
                out[label], obs = obs, out[label]
        if other not in out:
            out[other] = obs
    return out


def slab_quad(p1, p2, half_thickness, extend, tilt):
    """Quad ordered TL, TR, BR, BL along the p1->p2 axis. The 'top' edge
    is narrowed and pulled in, which reads as the plane tipping away."""
    p1, p2 = np.array(p1, dtype=np.float32), np.array(p2, dtype=np.float32)
    direction = p2 - p1
    length = float(np.linalg.norm(direction)) + 1e-6
    unit = direction / length
    perp = np.array([-unit[1], unit[0]], dtype=np.float32)

    p1e, p2e = p1 - unit * extend, p2 + unit * extend
    mid = (p1e + p2e) * 0.5

    near = perp * half_thickness
    shrink = 1.0 - (tilt if TILT_ON else 0.0)
    far = perp * (half_thickness * shrink)

    def narrow(pt):
        return mid + (pt - mid) * shrink

    tl = narrow(p1e) - far
    tr = narrow(p2e) - far
    br = p2e + near
    bl = p1e + near
    return np.array([tl, tr, br, bl], dtype=np.float32)


_ghost_buf = np.empty((FRAME_H, FRAME_W, 3), dtype=np.uint8)


def apply_trails(output, prev, decay=TRAIL_DECAY):
    """Composite a decayed copy of the previous frame under the current one
    using a lighten blend, so bright slab pixels smear but the plain webcam
    background stays sharp. Motion is what stops a viewer scrolling past.
    Runs uint8-in/uint8-out through a preallocated buffer: no per-frame
    allocation, identical output to the float version."""
    if prev is None or decay <= 0:
        return output
    cv2.convertScaleAbs(prev, alpha=decay, dst=_ghost_buf)
    cv2.max(output, _ghost_buf, dst=output)
    return output


def draw_soft_outline(output, draw_fn, color=None, bbox=None):
    """Glow stroke around a shape. The blur pass runs inside the shape's
    bounding box: three full-frame passes per hand was the sleeper cost at
    HD. draw_fn(img, color, thickness, off) must draw the shape shifted by
    the (x, y) offset so it lands correctly inside the ROI."""
    color = color or OUTLINE_COLOR
    h, w = output.shape[:2]
    if bbox is None:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        margin = 18  # ~3 sigma of the blur plus the stroke width
        x0 = max(int(bbox[0]) - margin, 0)
        y0 = max(int(bbox[1]) - margin, 0)
        x1 = min(int(bbox[2]) + margin, w)
        y1 = min(int(bbox[3]) + margin, h)
    if x1 <= x0 or y1 <= y0:
        return
    roi = output[y0:y1, x0:x1]
    glow = np.zeros_like(roi)
    draw_fn(glow, color, 6, (-x0, -y0))
    glow = cv2.GaussianBlur(glow, (0, 0), 5)
    cv2.add(roi, cv2.convertScaleAbs(glow, alpha=0.6), dst=roi)
    draw_fn(output, color, 1, (0, 0))


def edge_color(paper_color):
    """Pull the stroke toward the live paper tone so the frame shifts with
    the palette crossfade instead of sitting there as inert white."""
    return tuple(int(0.45 * a + 0.55 * b)
                 for a, b in zip(OUTLINE_COLOR, paper_color, strict=True))


# ---------------------------------------------------------------------------
# Design 1: Slab (two hands)
# ---------------------------------------------------------------------------
def draw_slab(frame, output, hand_a, hand_b, w, h, ink_color, paper_color, t):
    # x-sort AFTER filtering: each hand's filter history stays its own even
    # when the hands cross, so the quad flips orientation without the two
    # smoothing histories bleeding into each other.
    p1, p2 = hand_a.index_tip, hand_b.index_tip
    if p2[0] < p1[0]:
        p1, p2 = p2, p1

    quad = slab_quad(p1, p2,
                     BAND_HALF_THICKNESS * SIZE_MULT, BAND_EXTEND, SLAB_TILT)

    # Rectified panel size: generous so dots stay crisp after warp, but never
    # larger than the frame -- styling pixels that can't be displayed is waste.
    span = float(np.linalg.norm(quad[2] - quad[3]))
    pw = int(np.clip(span, 160, FRAME_W))
    ph = int(np.clip(BAND_HALF_THICKNESS * 2 * SIZE_MULT, 120, FRAME_H))

    dst = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)

    # 1. rectify what's behind the slab
    panel = cv2.warpPerspective(frame, M, (pw, ph), flags=cv2.INTER_LINEAR)
    gray = _clahe.apply(cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY))

    # 2. style it flat (dots stay perfectly regular in panel space)
    styled = style_panel(gray, ink_color, paper_color, t)

    # Depth shading: the far edge (top of the panel) is further from the
    # viewer, so darken it, and run a soft specular band across the middle.
    # Without this the plane is perspective-correct but lit dead flat, which
    # reads as a sticker pasted on the frame rather than a surface in it.
    if DEPTH_SHADE > 0:
        ramp = np.linspace(1.0 - DEPTH_SHADE, 1.0, ph, dtype=np.float32)
        spec = 1.0 + 0.22 * np.exp(-((np.linspace(0, 1, ph) - 0.62) ** 2) / 0.012)
        shade = (ramp * spec)[:, None, None]
        styled = np.clip(styled.astype(np.float32) * shade, 0, 255).astype(np.uint8)

    # 3. warp back onto the quad, compositing only inside the quad's bounding
    #    box. The warp, the mask blur and the float composite all ran on the
    #    full frame for a shape that usually covers a fraction of it. The
    #    margin is wider than the feather kernel, so the blurred mask is
    #    already zero at the ROI border and the crop composites identically.
    margin = FEATHER_KSIZE + 2
    x0 = max(int(np.floor(quad[:, 0].min())) - margin, 0)
    y0 = max(int(np.floor(quad[:, 1].min())) - margin, 0)
    x1 = min(int(np.ceil(quad[:, 0].max())) + margin, w)
    y1 = min(int(np.ceil(quad[:, 1].max())) + margin, h)
    if x1 <= x0 or y1 <= y0:
        return

    # Panel -> ROI in one step: WARP_INVERSE_MAP takes a destination->source
    # matrix, which here is M composed with the ROI translation, so neither an
    # explicit np.linalg.inv nor a full-frame intermediate is needed.
    to_roi = M @ np.array([[1.0, 0.0, x0], [0.0, 1.0, y0], [0.0, 0.0, 1.0]])
    warped = cv2.warpPerspective(styled, to_roi, (x1 - x0, y1 - y0),
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillConvexPoly(mask, (quad - np.float32((x0, y0))).astype(np.int32), 255)
    alpha = (cv2.blur(mask, (FEATHER_KSIZE, FEATHER_KSIZE)).astype(np.float32) / 255.0)[:, :, None]

    roi = output[y0:y1, x0:x1]
    np.copyto(roi, np.clip(roi.astype(np.float32) * (1 - alpha)
                           + warped.astype(np.float32) * alpha, 0, 255).astype(np.uint8))

    draw_soft_outline(
        output,
        lambda img, color, thickness, off: cv2.polylines(
            img, [(quad + np.float32(off)).astype(np.int32)], True, color,
            thickness, lineType=cv2.LINE_AA),
        color=edge_color(paper_color),
        bbox=(quad[:, 0].min(), quad[:, 1].min(),
              quad[:, 0].max(), quad[:, 1].max()),
    )


# ---------------------------------------------------------------------------
# Design 2: Spotlight (one hand)
# ---------------------------------------------------------------------------
def draw_spotlight(frame, output, hand, w, h, ink_color, paper_color, t):
    base = SPOTLIGHT_BASE_RADIUS if hand.is_open else FIST_BASE_RADIUS
    gain = SPOTLIGHT_SPREAD_GAIN if hand.is_open else FIST_SPREAD_GAIN

    # pos and spread are already One-Euro filtered by the tracker; the old
    # separate radius EMA is gone.
    radius = (base + hand.spread * gain) * SIZE_MULT
    cx, cy = hand.pos

    x0 = max(int(cx - radius - ROI_PADDING), 0)
    y0 = max(int(cy - radius - ROI_PADDING), 0)
    x1 = min(int(cx + radius + ROI_PADDING), w)
    y1 = min(int(cy + radius + ROI_PADDING), h)
    if x1 <= x0 or y1 <= y0:
        return

    roi = frame[y0:y1, x0:x1]
    roi_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.circle(roi_mask, (int(cx - x0), int(cy - y0)), int(radius), 255, -1)

    gray = _clahe.apply(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))
    styled = style_panel(gray, ink_color, paper_color, t).astype(np.float32)

    alpha = (cv2.blur(roi_mask, (FEATHER_KSIZE, FEATHER_KSIZE)).astype(np.float32) / 255.0)[:, :, None]
    blended = roi.astype(np.float32) * (1 - alpha) + styled * alpha
    output[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)

    draw_soft_outline(
        output,
        lambda img, color, thickness, off: cv2.circle(
            img, (int(cx + off[0]), int(cy + off[1])), int(radius), color,
            thickness, lineType=cv2.LINE_AA),
        color=edge_color(paper_color),
        bbox=(cx - radius, cy - radius, cx + radius, cy + radius),
    )


# ---------------------------------------------------------------------------
# Rift interface
# ---------------------------------------------------------------------------
_FONT = cv2.FONT_HERSHEY_PLAIN


def _bracket(img, corner, arm, thickness, color, kind):
    """L-shape wrapping a corner; kind is 'tl'/'tr'/'bl'/'br' -- which corner
    of a box the bracket sits on, arms extending along its two edges."""
    x, y = int(corner[0]), int(corner[1])
    dx = arm if kind[1] == "l" else -arm
    dy = arm if kind[0] == "t" else -arm
    cv2.line(img, (x, y), (x + dx, y), color, thickness)
    cv2.line(img, (x, y), (x, y + dy), color, thickness)


def blit(canvas, src, x, y, dim=1.0):
    """Clipped copy of src into canvas at (x, y). Slices intentionally hang
    past the canvas edge, so both rects are trimmed to the overlap. Returns
    the placed (x0, y0, x1, y1) rect, or None if fully off-canvas."""
    ch, cw = canvas.shape[:2]
    sh, sw = src.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + sw, cw), min(y + sh, ch)
    if x1 <= x0 or y1 <= y0:
        return None
    view = src[y0 - y:y1 - y, x0 - x:x1 - x]
    if dim < 1.0:
        view = cv2.convertScaleAbs(view, alpha=dim)
    canvas[y0:y1, x0:x1] = view
    return (x0, y0, x1, y1)


def _build_bg_plate():
    """Everything static, rendered once: per frame the canvas restarts as a
    single memcpy of this plate instead of dozens of draw calls."""
    plate = np.empty((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    plate[:] = BG

    # Left rail: extends past the feed's vertical span on both ends.
    cv2.line(plate, (140, 120), (140, 860), CHROME_MID, 2)
    for i, y in enumerate(range(120, 861, 40)):
        x0, x1 = (128, 140) if i % 2 == 0 else (140, 152)
        cv2.line(plate, (x0, y), (x1, y), CHROME_LO, 1)

    # Bottom band: broken hairline (two deliberate gaps), one diagonal slash
    # crossing the dead corner. Nothing else decorative.
    for x0, x1 in ((256, 620), (648, 1080), (1108, 1440)):
        cv2.line(plate, (x0, 848), (x1, 848), CHROME_LO, 1)
    cv2.line(plate, (140, 780), (256, 920), CHROME_LO, 1)

    # Top bar + title.
    cv2.rectangle(plate, (256, 30), (436, 36), CHROME_HI, -1)
    cv2.putText(plate, HUD_TEXT, (452, 41), _FONT, 1.0, CHROME_MID, 1, cv2.LINE_AA)

    # One orphan bracket, attached to nothing.
    _bracket(plate, (1180, 858), 32, 1, CHROME_MID, "tl")
    return plate


BG_PLATE = _build_bg_plate()
RIFT_CANVAS = np.empty_like(BG_PLATE)


def new_rift_state():
    return {
        "focus": np.zeros(2, dtype=np.float32),   # smoothed mean hand pos, [-1, 1]
        "energy": 0.0,                            # smoothed peak speed, 0..1
        "flash": 0.0,                             # state-change acknowledgment
        "scale": 1.0,                             # rift openness (idle heal)
        "idle_since": None,
        "prev_sig": (0, ()),
        "hand_ui": {},                            # label -> eased indicator state
        "telemetry": {},                          # label -> (x, y, speed, is_open)
        "fps": 0.0,                               # smoothed, from unclamped dt
        "paused": False,
    }


def update_rift_state(state, hand_states, t, dt):
    """Pure math, no drawing: smoothed focus/energy, state-change flash,
    idle heal, per-hand indicator eases. Framerate-independent."""
    raw_dt = float(dt)
    dt = float(np.clip(dt, 1.0 / 120.0, 1.0 / 15.0))

    def ease(cur, target, tau):
        return cur + (target - cur) * (1.0 - np.exp(-dt / tau))

    # Measured from the UNCLAMPED dt. The clamp above keeps the animation sane
    # through a stall, but a framerate readout that hides stalls is useless --
    # it would floor at 15 no matter how bad things got.
    if raw_dt > 0:
        inst = 1.0 / raw_dt
        state["fps"] = inst if state["fps"] <= 0 else float(ease(state["fps"], inst, 0.5))

    if hand_states:
        pts = np.array([h.pos for h in hand_states], dtype=np.float32)
        target = np.array([(pts[:, 0].mean() - FRAME_W / 2) / (FRAME_W / 2),
                           (pts[:, 1].mean() - FRAME_H / 2) / (FRAME_H / 2)],
                          dtype=np.float32)
        peak = max(h.speed for h in hand_states)
        state["idle_since"] = None
        scale_target, scale_tau = 1.0, 0.4    # rifts crack back open fast
    else:
        if state["idle_since"] is None:
            state["idle_since"] = t
        idle = (t - state["idle_since"]) > IDLE_AFTER
        if idle:
            # Slow Lissajous drift: ~1-4px of layer motion. Alive, never frozen.
            target = np.array([0.06 * np.sin(2 * np.pi * t / 19.0),
                               0.05 * np.sin(2 * np.pi * t / 23.0 + 1.0)],
                              dtype=np.float32)
        else:
            target = state["focus"]
        peak = 0.0
        scale_target = IDLE_HEAL if idle else 1.0
        scale_tau = 2.0                       # ...but heal slowly

    state["focus"] = ease(state["focus"], target, FOCUS_TAU)
    e_target = float(np.clip(peak / ENERGY_SPEED_FULL, 0.0, 1.0))
    tau_e = ENERGY_ATTACK if e_target > state["energy"] else ENERGY_RELEASE
    state["energy"] = float(ease(state["energy"], e_target, tau_e))
    state["scale"] = float(ease(state["scale"], scale_target, scale_tau))

    sig = (len(hand_states),
           tuple(sorted((h.label, h.is_open) for h in hand_states)))
    if sig != state["prev_sig"]:
        state["flash"] = 1.0
        state["prev_sig"] = sig
    else:
        state["flash"] = float(state["flash"] * np.exp(-dt / FLASH_TAU))

    state["telemetry"] = {
        h.label: (int(round(h.pos[0])), int(round(h.pos[1])),
                  min(int(round(h.speed)), 9999), h.is_open)
        for h in hand_states
    }

    seen = set()
    for h in hand_states:
        ui = state["hand_ui"].setdefault(
            h.label, {"y": 490.0, "tick": 8.0, "fill": 0.0})
        rail_y = 120 + (np.clip(h.pos[1], 0, FRAME_H) / FRAME_H) * (860 - 120 - 36)
        ui["y"] = float(ease(ui["y"], rail_y, 0.15))
        ui["tick"] = float(ease(ui["tick"], 18.0 if h.is_open else 8.0, 0.12))
        ui["fill"] = float(ease(ui["fill"], 1.0, 0.15))
        seen.add(h.label)
    for label in list(state["hand_ui"]):
        if label not in seen:
            ui = state["hand_ui"][label]
            ui["fill"] = float(ease(ui["fill"], 0.0, 0.15))
            if ui["fill"] < 0.01:
                del state["hand_ui"][label]


def compose_rift(canvas, frame, state, t, ink_color, paper_color):
    """Assemble the fractured interface around the feed. Pure numpy slice
    copies plus a few dozen cv2 primitives -- well under the frame budget."""
    focus = state["focus"]
    energy = state["energy"]
    # Seams breathe open with movement energy on top of the idle-heal scale.
    scale = state["scale"] * (1.0 + RIFT_BREATHE * energy)

    def slice_dst(sl):
        sx, sy = sl["src"][0], sl["src"][1]
        bx, by = sl["base"]
        ex = float(np.clip(bx * (scale - 1.0) + sl["gain"][0] * focus[0], -20, 20))
        ey = float(np.clip(by * (scale - 1.0) + sl["gain"][1] * focus[1], -20, 20))
        return (int(round(FEED_X + sx + bx + ex)),
                int(round(FEED_Y + sy + by + ey)))

    np.copyto(canvas, BG_PLATE)

    # 1. Echo ghosts, drawn first so the feed covers their overlap.
    for sl in ECHO_SLICES:
        sx, sy, sw, sh = sl["src"]
        dx, dy = slice_dst(sl)
        dim = min(sl["dim"] + 0.25 * energy, 1.0)
        rect = blit(canvas, frame[sy:sy + sh, sx:sx + sw], dx, dy, dim)
        if rect:
            x0, y0, x1, y1 = rect
            if "top" in sl["outline"]:
                cv2.line(canvas, (x0, y0), (x1 - 1, y0), CHROME_MID, 1)
            if "bottom" in sl["outline"]:
                cv2.line(canvas, (x0, y1 - 1), (x1 - 1, y1 - 1), CHROME_MID, 1)
            if "left" in sl["outline"]:
                cv2.line(canvas, (x0, y0), (x0, y1 - 1), CHROME_MID, 1)
            if "right" in sl["outline"]:
                cv2.line(canvas, (x1 - 1, y0), (x1 - 1, y1 - 1), CHROME_MID, 1)

    # 2. Main aperture -- the one layer that never moves.
    canvas[FEED_Y:FEED_Y + FRAME_H, FEED_X:FEED_X + FRAME_W] = frame

    # 3. Punch the cut homes back to background, then redraw them displaced:
    #    the offset leaves a dark seam where each slice used to sit.
    for sl in CUT_SLICES:
        sx, sy, sw, sh = sl["src"]
        canvas[FEED_Y + sy:FEED_Y + sy + sh, FEED_X + sx:FEED_X + sx + sw] = BG
    for sl in CUT_SLICES:
        sx, sy, sw, sh = sl["src"]
        dx, dy = slice_dst(sl)
        blit(canvas, frame[sy:sy + sh, sx:sx + sw], dx, dy)

    # 4. Chrome anchored to the displaced slices (moves with them).
    a_dx, a_dy = slice_dst(CUT_SLICES[0])
    a_sw = CUT_SLICES[0]["src"][2]
    cv2.line(canvas, (a_dx, a_dy), (a_dx + a_sw, a_dy), CHROME_HI, 2)
    _bracket(canvas, (a_dx + a_sw + 4, a_dy - 4), 32, 2, CHROME_HI, "tr")
    b_dx, b_dy = slice_dst(CUT_SLICES[1])
    b_sh = CUT_SLICES[1]["src"][3]
    cv2.line(canvas, (b_dx, b_dy + 70), (b_dx, b_dy + 320), CHROME_HI, 1)
    _bracket(canvas, (b_dx - 4, b_dy + b_sh + 4), 32, 2, CHROME_MID, "bl")
    c_dx, c_dy = slice_dst(CUT_SLICES[2])
    c_sw, c_sh = CUT_SLICES[2]["src"][2:]
    cv2.line(canvas, (c_dx, c_dy + c_sh), (c_dx + c_sw, c_dy + c_sh), CHROME_MID, 1)

    # 5. Border segments: deliberately incomplete, endpoints under tension --
    #    fixed per-segment sinusoids scaled by energy (deterministic, no RNG,
    #    reads as strain rather than flicker). The top gap slides with focus.
    def ext(f, phi):
        return int(round(3.0 * energy * np.sin(2 * np.pi * f * t + phi)))

    gap = int(round(24 * focus[0]))
    cv2.line(canvas, (256, 52), (596 + gap + ext(1.7, 0.0), 52), CHROME_HI, 2)
    cv2.line(canvas, (652 + gap, 52), (1000 + ext(2.3, 1.3), 52), CHROME_HI, 2)
    cv2.line(canvas, (1540, 160 - ext(2.9, 0.7)), (1540, 430), CHROME_HI, 2)
    cv2.line(canvas, (1540, 470), (1540, 700 + ext(1.7, 2.1)), CHROME_HI, 2)
    cv2.line(canvas, (340, 780), (560 + ext(2.3, 3.0), 780), CHROME_HI, 2)
    cv2.line(canvas, (252, 56), (252, 200 + ext(2.9, 4.2)), CHROME_HI, 2)

    # 6. The one palette-keyed element: a continuous keyline flush on the
    #    aperture's top and right edges, 4px inside the segmented strokes.
    #    State changes briefly pull it toward white -- a 200ms acknowledgment.
    key_col = tuple(int(c * 0.6) for c in edge_color(paper_color))
    f = state["flash"]
    if f > 0.01:
        key_col = tuple(int(k * (1 - f) + hi * f)
                        for k, hi in zip(key_col, CHROME_HI, strict=True))
    cv2.line(canvas, (FEED_X, FEED_Y), (FEED_X + 880, FEED_Y), key_col, 1)
    cv2.line(canvas, (FEED_X + FRAME_W - 1, FEED_Y + 96),
             (FEED_X + FRAME_W - 1, FEED_Y + FRAME_H - 1), key_col, 1)

    # 7. Aperture corner brackets: TL doubled (the layered-border moment),
    #    BR single, drifting a few px against the cuts.
    tdx, tdy = int(round(3 * focus[0])), int(round(3 * focus[1]))
    _bracket(canvas, (250 + tdx, 50 + tdy), 32, 2, CHROME_HI, "tl")
    _bracket(canvas, (244 + tdx, 44 + tdy), 32, 2, CHROME_MID, "tl")
    bdx, bdy = int(round(-4 * focus[0])), int(round(-3 * focus[1]))
    _bracket(canvas, (1542 + bdx, 782 + bdy), 32, 2, CHROME_HI, "br")

    # 8. Telemetry: four text clusters total, zero-padded so columns hold.
    for i, label in enumerate(("Left", "Right")):
        yb = 838 + i * 24
        entry = state["telemetry"].get(label)
        tag = label[0]
        if entry:
            x, y, sp, is_open = entry
            cv2.putText(canvas, tag, (256, yb), _FONT, 1.0,
                        CHROME_MID, 1, cv2.LINE_AA)
            txt = f"{x:04d} {y:04d} +{sp:04d} {'OPEN' if is_open else 'FIST'}"
            cv2.putText(canvas, txt, (276, yb), _FONT, 1.0,
                        CHROME_HI, 1, cv2.LINE_AA)
        else:
            cv2.putText(canvas, f"{tag} ---- ---- ----- ----", (256, yb),
                        _FONT, 1.0, CHROME_LO, 1, cv2.LINE_AA)

    # Hand-count squares + open/fist ticks, bottom-right.
    for i, label in enumerate(("Left", "Right")):
        x0 = 1380 + i * 26
        ui = state["hand_ui"].get(label)
        if ui and ui["fill"] > 0.5:
            cv2.rectangle(canvas, (x0, 838), (x0 + 10, 848), CHROME_HI, -1)
        else:
            cv2.rectangle(canvas, (x0, 838), (x0 + 10, 848), CHROME_MID, 1)
        if ui:
            th = max(int(round(ui["tick"])), 1)
            col = CHROME_HI if state["flash"] > 0.3 else CHROME_MID
            cv2.rectangle(canvas, (x0 + 14, 848 - th), (x0 + 16, 848), col, -1)

    # Rail hand-Y blocks.
    for ui in state["hand_ui"].values():
        if ui["fill"] < 0.05:
            continue
        y0 = int(round(ui["y"]))
        cv2.rectangle(canvas, (135, y0), (145, y0 + 36), CHROME_MID, -1)

    # Elapsed time and framerate, top of the rail.
    mm, ss = divmod(int(t), 60)
    cv2.putText(canvas, f"t {mm:02d}:{ss:02d}", (96, 108), _FONT, 1.0,
                CHROME_LO, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"fps {min(int(round(state['fps'])), 999):03d}",
                (96, 126), _FONT, 1.0, CHROME_LO, 1, cv2.LINE_AA)

    # Held frame: say so, or a frozen picture just looks like a hang.
    if state["paused"]:
        cv2.putText(canvas, "HOLD", (1380, 41), _FONT, 1.0,
                    CHROME_HI, 1, cv2.LINE_AA)

    return canvas


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
mp_hands = mp.solutions.hands

WIN_NAME = "rift // hand tracker"


def open_camera(index=0):
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # needed for 30fps HD
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(
            f"Could not open webcam {index} (check camera permission for your "
            "terminal in System Settings > Privacy & Security > Camera)")
    return cap


def window_closed(name):
    """True once the window has been closed from its title bar. Clicking the
    close button never sends a key, so without this the loop keeps running --
    and keeps holding the camera -- with nothing on screen."""
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def handle_key(key):
    """Apply a runtime control. Returns False when it is time to quit."""
    global SIZE_MULT, DOT_CELL, TILT_ON, PALETTE_TARGET, PAUSED
    if key in (ord('q'), 27):        # q or Esc
        return False
    if key == ord(' '):
        PAUSED = not PAUSED
    elif key == ord('p'):
        PALETTE_TARGET += PALETTE_PERIOD
    elif key == ord('['):
        SIZE_MULT = max(0.4, SIZE_MULT - 0.1)
    elif key == ord(']'):
        SIZE_MULT = min(2.5, SIZE_MULT + 0.1)
    elif key == ord('-'):
        DOT_CELL = max(3, DOT_CELL - 1)
        _dist_cache.clear()          # memoized distance field is keyed on pitch
    elif key == ord('='):
        DOT_CELL = min(20, DOT_CELL + 1)
        _dist_cache.clear()
    elif key == ord('t'):
        TILT_ON = not TILT_ON
    return True


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Hand-reactive thermal / halftone webcam filter.")
    parser.add_argument("--camera", type=int, default=0, metavar="N",
                        help="camera index to open (default: 0)")
    parser.add_argument("--no-mirror", action="store_true",
                        help="don't flip the feed horizontally")
    return parser.parse_args(argv)


def main(argv=None):
    global PALETTE_SHIFT
    args = parse_args(argv)

    hands = mp_hands.Hands(
        max_num_hands=2,
        model_complexity=1,             # full model: ~8-12ms on M2, much steadier tips
        min_detection_confidence=0.6,   # fewer false palms stealing a hand slot
        min_tracking_confidence=0.5,    # NOT higher: forcing re-detection causes snaps
    )
    cap = open_camera(args.camera)
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, 1280, 736)  # fits a 13" screen; buffer stays 1600x920

    tracker = HandTracker()
    rift_state = new_rift_state()
    trail_prev = None
    # Seeded so the pause branch has something coherent to hold if the very
    # first frames are paused.
    output, t = None, 0.0
    ink_color, paper_color = riso_colors(0.0)
    # perf_counter, not time.time: this clock feeds the One Euro filters and
    # every ease in the interface, and a wall-clock adjustment (NTP, DST)
    # would spike all of them at once.
    start_time = time.perf_counter()
    prev_now = start_time

    print("Gestures: two open hands = slab | curl a fist = spotlight (tight)")
    print("q/Esc=quit  space=hold  p=palette  [ ]=overlay size  - ==dot size  t=tilt")

    try:
        while True:
            if PAUSED:
                # Hold the last composed frame, and hold the clock with it, so
                # the palette and glitch phase don't jump across the pause.
                if output is not None:
                    rift_state["paused"] = True
                    cv2.imshow(WIN_NAME, compose_rift(
                        RIFT_CANVAS, output, rift_state, t, ink_color, paper_color))
                if not handle_key(cv2.waitKey(30) & 0xFF) or window_closed(WIN_NAME):
                    break
                resumed = time.perf_counter()
                start_time += resumed - prev_now
                prev_now = resumed
                continue
            rift_state["paused"] = False

            ret, frame = cap.read()
            if not ret:
                print("Camera stopped delivering frames -- exiting.")
                break

            if not args.no_mirror:
                frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            now = time.perf_counter()
            frame_dt = now - prev_now
            prev_now = now
            t = now - start_time
            PALETTE_SHIFT += ((PALETTE_TARGET - PALETTE_SHIFT)
                              * (1.0 - np.exp(-frame_dt / PALETTE_STEP_TAU)))
            ink_color, paper_color = riso_colors(t)

            # INTER_AREA: default linear aliases at a 0.5x downscale. Marking
            # the RGB copy non-writeable lets the legacy solutions API skip an
            # internal copy.
            small = cv2.resize(frame, (0, 0), fx=PROC_SCALE, fy=PROC_SCALE,
                               interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)

            output = frame.copy()

            # Observations keyed by handedness ("Left"/"Right") rather than
            # list position -- mediapipe reorders the list between frames, and
            # keying by index would swap each hand's filter history onto the
            # other one.
            obs_entries = []
            if results.multi_hand_landmarks:
                for i, hand in enumerate(results.multi_hand_landmarks):
                    label = None
                    if results.multi_handedness and i < len(results.multi_handedness):
                        label = results.multi_handedness[i].classification[0].label
                    lm = hand.landmark
                    obs_entries.append((label or f"hand{i}", {
                        "centroid": fingertip_centroid(lm, w, h),
                        "index_tip": landmark_pt(lm, INDEX_TIP_ID, w, h),
                        "spread": fingertip_spread(lm, w, h),
                        "extended": count_extended(lm, w, h),
                    }))
            observations = assign_labels(obs_entries, tracker)
            tracked = tracker.update(observations, now)
            hand_states = sorted(tracked.values(), key=lambda hs: hs.label)

            if len(hand_states) >= 2 and all(hs.is_open for hs in hand_states[:2]):
                # Both hands open -> the slab stretches between the index tips.
                draw_slab(frame, output, hand_states[0], hand_states[1], w, h,
                          ink_color, paper_color, t)
            else:
                # Anything curled -> one spotlight per hand, sized by gesture.
                for hs in hand_states:
                    draw_spotlight(frame, output, hs, w, h,
                                   ink_color, paper_color, t)

            output = apply_trails(output, trail_prev)
            trail_prev = output.copy()

            update_rift_state(rift_state, hand_states, t, frame_dt)
            display = compose_rift(RIFT_CANVAS, output, rift_state, t,
                                   ink_color, paper_color)
            cv2.imshow(WIN_NAME, display)

            if not handle_key(cv2.waitKey(1) & 0xFF) or window_closed(WIN_NAME):
                break
    except KeyboardInterrupt:
        print()
    finally:
        # Runs on exceptions too: without it a crash mid-loop leaves the camera
        # claimed and the mediapipe graph open until the process is killed.
        cap.release()
        cv2.destroyAllWindows()
        hands.close()


if __name__ == "__main__":
    main()
