"""Layered rendering for masks: armour plates, emissive line art, bloom.

A mask draws into two buffers rather than onto the frame:

    plate / plate_a   opaque geometry with a soft-edged alpha. Armour, visor
                      shell, anything that occludes the face.
    emis              additive emissive layer. Neon strokes, holo segments,
                      particles, scan bands -- everything that glows.

Keeping them apart is what makes the glow look like light rather than like a
bright line: the emissive layer is blurred at two scales into a bloom and
added *under* its own crisp core, so a 1px stroke reads as a thin filament
inside a soft halo. Compositing a single flat layer can only ever look like a
sticker.

Both buffers are ROI-sized, not frame-sized. At 1280x720 a face covers maybe a
fifth of the frame, and the bloom blur is the most expensive thing here.
"""
import cv2
import numpy as np

BLOOM_TIGHT = 0.60          # weight of the near halo
BLOOM_WIDE = 1.00           # weight of the wide glow
BLOOM_SIGMA = 2.4


def _as_pts(pts):
    """Round an (N, 2) float array to the int32 array the cv2 drawing calls
    want, once, so callers never do it themselves."""
    return np.rint(np.asarray(pts, dtype=np.float32)).astype(np.int32)


def _blend(dst, src, alpha):
    """dst = dst * (1 - a) + src * a, in place, uint8, three cv2 passes.

    The float version of this is the obvious way to write it and costs more
    than everything else the mask does put together once you run it a dozen
    times per frame.
    """
    a3 = cv2.cvtColor(alpha, cv2.COLOR_GRAY2BGR)
    cv2.multiply(dst, cv2.bitwise_not(a3), dst, scale=1.0 / 255.0)
    cv2.add(dst, cv2.multiply(src, a3, scale=1.0 / 255.0), dst)


class MaskCanvas:
    """Accumulation buffers over one frame ROI, plus the composite."""

    def __init__(self, h, w):
        self.h, self.w = h, w
        self.plate = np.zeros((h, w, 3), dtype=np.uint8)
        self.plate_a = np.zeros((h, w), dtype=np.uint8)
        self.emis = np.zeros((h, w, 3), dtype=np.uint8)
        # Union of every region the plate layer has been written to. The
        # armour covers well under half the ROI, and the alpha composite is
        # one of the more expensive steps, so there is no reason to run it
        # over the empty rest.
        self._dirty = None

    def _touch(self, region):
        if self._dirty is None:
            self._dirty = region
        else:
            x0, y0, x1, y1 = self._dirty
            self._dirty = (min(x0, region[0]), min(y0, region[1]),
                           max(x1, region[2]), max(y1, region[3]))

    # --- plate layer -------------------------------------------------------
    def _region(self, pts, pad=2):
        """Clipped bbox of a shape, so every fill touches only its own pixels."""
        p = np.asarray(pts, dtype=np.float32)
        x0 = max(int(np.floor(p[:, 0].min())) - pad, 0)
        y0 = max(int(np.floor(p[:, 1].min())) - pad, 0)
        x1 = min(int(np.ceil(p[:, 0].max())) + pad + 1, self.w)
        y1 = min(int(np.ceil(p[:, 1].max())) + pad + 1, self.h)
        if x1 <= x0 or y1 <= y0:
            return None
        return x0, y0, x1, y1

    def fill(self, pts, color, alpha=1.0, texture=None, texture_mix=0.0):
        """Fill a polygon into the plate layer.

        `texture` is an ROI-sized image -- the styled camera feed -- mixed in
        at `texture_mix`, which is how the visor lenses show a treated view of
        the face underneath instead of a flat panel.
        """
        region = self._region(pts)
        if region is None:
            return
        x0, y0, x1, y1 = region
        local = _as_pts(pts) - (x0, y0)
        mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillPoly(mask, [local], 255, lineType=cv2.LINE_AA)
        if alpha < 1.0:
            mask = cv2.convertScaleAbs(mask, alpha=float(np.clip(alpha, 0.0, 1.0)))

        src = np.empty((y1 - y0, x1 - x0, 3), dtype=np.uint8)
        src[:] = color
        if texture is not None and texture_mix > 0.0:
            cv2.addWeighted(src, 1.0 - texture_mix,
                            texture[y0:y1, x0:x1], texture_mix, 0.0, dst=src)

        _blend(self.plate[y0:y1, x0:x1], src, mask)
        cv2.max(self.plate_a[y0:y1, x0:x1], mask, dst=self.plate_a[y0:y1, x0:x1])
        self._touch(region)

    def plate_stroke(self, pts, color, thickness=1, closed=True):
        """A stroke that occludes rather than glows -- panel gaps, vent slots,
        the dark lines between layered plates."""
        cv2.polylines(self.plate, [_as_pts(pts)], closed, color, thickness,
                      lineType=cv2.LINE_AA)
        region = self._region(pts, pad=thickness + 2)
        if region is not None:
            self._touch(region)

    # --- emissive layer ----------------------------------------------------
    def stroke(self, pts, color, thickness=1, closed=False):
        cv2.polylines(self.emis, [_as_pts(pts)], closed, color, thickness,
                      lineType=cv2.LINE_AA)

    def line(self, a, b, color, thickness=1):
        cv2.line(self.emis, _as_pts([a])[0], _as_pts([b])[0], color, thickness,
                 lineType=cv2.LINE_AA)

    def glow_fill(self, pts, color):
        cv2.fillPoly(self.emis, [_as_pts(pts)], color, lineType=cv2.LINE_AA)

    def dot(self, pt, color, radius=2):
        cv2.circle(self.emis, _as_pts([pt])[0], max(int(radius), 1), color, -1,
                   lineType=cv2.LINE_AA)

    def motes(self, pts, colors, alphas, radius=1):
        """Particles. One AA circle each; at a few dozen motes this is far
        cheaper than any array-based scatter that has to handle clipping."""
        pts = _as_pts(pts)
        for (x, y), color, a in zip(pts, colors, alphas, strict=True):
            if a <= 0.02 or not (0 <= x < self.w and 0 <= y < self.h):
                continue
            cv2.circle(self.emis, (int(x), int(y)),
                       max(int(radius), 1), tuple(int(c * a) for c in color), -1,
                       lineType=cv2.LINE_AA)

    def arc(self, center, radius, start_deg, end_deg, color, thickness=1, angle=0.0):
        cv2.ellipse(self.emis, _as_pts([center])[0],
                    (max(int(radius), 1), max(int(radius), 1)),
                    float(np.degrees(angle)), float(start_deg), float(end_deg),
                    color, thickness, lineType=cv2.LINE_AA)

    def text(self, s, org, color, scale=0.7, thickness=1):
        cv2.putText(self.emis, s, _as_pts([org])[0], cv2.FONT_HERSHEY_PLAIN,
                    scale, color, thickness, cv2.LINE_AA)

    # --- output ------------------------------------------------------------
    def glitch_rows(self, amount, seed):
        """Shear a few horizontal bands of the emissive layer sideways. Only
        the emissive layer: displacing the plates too would tear the mask off
        the face, which reads as a bug rather than as interference."""
        if amount <= 0.01:
            return
        rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
        for _ in range(int(2 + 4 * amount)):
            y = int(rng.integers(0, max(self.h - 1, 1)))
            band = int(rng.integers(2, 14))
            shift = int(rng.integers(-26, 27) * amount)
            y2 = min(y + band, self.h)
            if y2 > y and shift:
                self.emis[y:y2] = np.roll(self.emis[y:y2], shift, axis=1)

    def bloom(self, strength=1.0):
        """Two-scale blur of the emissive layer: a tight halo at 1/4 linear
        resolution and a wide glow at 1/16, combined *while still small* so
        only one full-size resize is paid for. Blurring at full size looks the
        same after the upsample and costs an order of magnitude more; doing
        the two levels' upsamples separately costs twice what this does."""
        h, w = self.h, self.w
        sw, sh = max(w // 4, 2), max(h // 4, 2)
        s1 = cv2.resize(self.emis, (sw, sh), interpolation=cv2.INTER_AREA)
        cv2.GaussianBlur(s1, (0, 0), BLOOM_SIGMA, dst=s1)
        s2 = cv2.resize(s1, (max(sw // 4, 2), max(sh // 4, 2)),
                        interpolation=cv2.INTER_AREA)
        cv2.GaussianBlur(s2, (0, 0), BLOOM_SIGMA, dst=s2)
        cv2.addWeighted(s1, BLOOM_TIGHT * strength,
                        cv2.resize(s2, (sw, sh), interpolation=cv2.INTER_LINEAR),
                        BLOOM_WIDE * strength, 0.0, dst=s1)
        return cv2.resize(s1, (w, h), interpolation=cv2.INTER_LINEAR)

    def composite(self, dst, fade=1.0, bloom_strength=1.0):
        """Lay the two buffers onto an ROI view of the output frame.

        Order matters: plates occlude, then the bloom goes down as light on
        top of them, then the crisp emissive core on top of its own halo.
        `fade` scales both layers together, which is how the mask dissolves
        when tracking is lost instead of blinking out. It is folded into the
        bloom weights rather than applied as a separate pass over the result.
        """
        fade = float(np.clip(fade, 0.0, 1.0))
        if fade <= 0.0:
            return dst
        if self._dirty is not None:
            x0, y0, x1, y1 = self._dirty
            alpha = self.plate_a[y0:y1, x0:x1]
            if fade < 1.0:
                alpha = cv2.convertScaleAbs(alpha, alpha=fade)
            _blend(dst[y0:y1, x0:x1], self.plate[y0:y1, x0:x1], alpha)
        if bloom_strength > 0.0:
            cv2.add(dst, self.bloom(bloom_strength * fade), dst=dst)
        cv2.add(dst, self.emis if fade >= 1.0 else cv2.convertScaleAbs(self.emis, alpha=fade),
                dst=dst)
        return dst


def shade(color, factor):
    """Scale a BGR tuple, clamped. Used for the tonal steps between layered
    plates and for pulsing an accent without changing its hue."""
    return tuple(int(np.clip(c * factor, 0, 255)) for c in color)


def mix(a, b, f):
    """Blend two BGR tuples."""
    f = float(np.clip(f, 0.0, 1.0))
    return tuple(int(np.clip(x * (1.0 - f) + y * f, 0, 255)) for x, y in zip(a, b, strict=True))
