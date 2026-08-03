"""What a mask is, and what it is handed each frame.

A mask is geometry in canonical face space plus a render method. It never
sees a landmark, a frame coordinate, a hand or a mediapipe result -- only a
`RenderContext`, which carries the one transform it needs and the animation
phases it may read. That is the seam that makes masks swappable: adding one is
a new file in this package and a `@register`, with nothing upstream touched.
"""
import numpy as np


class RenderContext:
    """Per-frame inputs for a mask.

    `pts` is the only thing most drawing code needs: canonical points in,
    ROI-space pixels out, with the head pose and the gesture scale already
    folded in.
    """

    def __init__(self, pose, anim, scale, origin, accents, texture=None,
                 particles=None):
        self.pose = pose
        self.anim = anim
        self.scale = float(scale)
        self.origin = np.asarray(origin, dtype=np.float32)
        self.accents = accents
        self.texture = texture
        self.particles = particles
        # px per canonical unit after the gesture scale: the number to reach
        # for when a stroke width or a dot radius should track the mask size.
        self.upx = float(pose.scale) * self.scale

    def pts(self, canonical):
        return self.pose.to_frame(canonical, self.scale) - self.origin

    def pt(self, canonical):
        return self.pts([canonical])[0]

    def px(self, units, lo=1, hi=None):
        """Canonical units -> a pixel count, floored at `lo`. Line weights go
        through here so the mask thickens as it grows rather than turning into
        a hairline drawing at 2x."""
        n = int(round(units * self.upx))
        n = max(n, lo)
        return n if hi is None else min(n, hi)


class Mask:
    """Base class. Subclasses set `name`, `label` and `extent` and implement
    `render`."""

    name = "base"
    label = "MASK"
    # Canonical bounding box, ((u0, v0), (u1, v1)). main.py turns this into
    # the frame ROI the mask is allowed to touch, so a mask that grows new
    # floating elements only has to widen this.
    extent = ((-3.0, -3.0), (3.0, 3.5))
    # Where the mask wants the styled camera feed, if it wants it at all.
    # Styling costs milliseconds per frame and the floating holo elements
    # reach far outside the face, so this is deliberately a separate, smaller
    # box: it must cover every plate drawn with `texture=`, and nothing else.
    # None means the mask uses no texture and none is built.
    texture_extent = None

    def render(self, canvas, ctx):
        raise NotImplementedError

    @staticmethod
    def _box(extent):
        (u0, v0), (u1, v1) = extent
        return np.array([(u0, v0), (u1, v0), (u1, v1), (u0, v1)], dtype=np.float32)

    def corners(self):
        """The extent as a (4, 2) canonical polygon."""
        return self._box(self.extent)

    def texture_corners(self):
        """The texture extent as a (4, 2) canonical polygon, or None."""
        return None if self.texture_extent is None else self._box(self.texture_extent)


def clip_slab(poly, v0, v1):
    """Sutherland-Hodgman clip of a canonical polygon to the band v0 <= v <= v1.

    Used for the scan bands: a bright horizontal sweep has to stop at the edge
    of the lens it is sweeping, and clipping the polygon is exact, cheap at
    these vertex counts, and needs no second mask buffer.
    """
    out = np.asarray(poly, dtype=np.float32)
    for keep_above, bound in ((True, v0), (False, v1)):
        if len(out) == 0:
            return out
        inside = out[:, 1] >= bound if keep_above else out[:, 1] <= bound
        nxt = np.roll(out, -1, axis=0)
        nxt_in = np.roll(inside, -1)
        clipped = []
        for p, q, pin, qin in zip(out, nxt, inside, nxt_in, strict=True):
            if pin:
                clipped.append(p)
            if pin != qin:
                dv = q[1] - p[1]
                f = 0.0 if abs(dv) < 1e-6 else (bound - p[1]) / dv
                clipped.append(p + (q - p) * f)
        out = np.array(clipped, dtype=np.float32) if clipped else np.zeros((0, 2), np.float32)
    return out


def path_lengths(path):
    """Cumulative arc length of a polyline, and its total. Precomputed once so
    a pulse can be placed at a fraction of the way along a circuit trace."""
    p = np.asarray(path, dtype=np.float32)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)]).astype(np.float32)
    return cum, float(cum[-1])


def walk(path, cum, total, s):
    """The point a fraction `s` of the way along a polyline."""
    d = float(np.clip(s, 0.0, 1.0)) * total
    i = int(np.searchsorted(cum, d, side="right")) - 1
    i = int(np.clip(i, 0, len(path) - 2))
    span = cum[i + 1] - cum[i]
    f = 0.0 if span < 1e-6 else (d - cum[i]) / span
    return path[i] + (path[i + 1] - path[i]) * f
