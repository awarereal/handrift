"""The cyberpunk visor.

All geometry is authored once, at import, in canonical face space -- eyes at
(-1, 0) and (1, 0), chin near (0, 3.4). Per frame the mask transforms those
constants through the pose affine and draws. Nothing here measures a face or
touches a landmark.

The composition is deliberately not symmetric. A mirrored mask reads as a
prop; the asymmetry is what makes it read as hardware that was bolted on:

    image-left    heavy. Layered brow armour, a solid temple pod, a full
                  cheek plate with vents, the larger lens.
    image-right   broken. A single brow strut with a detached chevron, a
                  wireframe temple cage with two edges missing, a segmented
                  jaw bar instead of a plate, a lens with a corner cut off.

Depth comes from three things stacked, not from any one of them: layered
plates with tonal steps between them, the emissive layer blooming under its
own crisp core, and the visor lenses showing the thermal treatment of the
actual face underneath rather than a flat fill.
"""
import numpy as np

from ..render import mix, shade
from . import register
from .base import Mask, clip_slab, path_lengths, walk


def _poly(*uv):
    return np.array(uv, dtype=np.float32)


# --- Visor ------------------------------------------------------------------
VISOR = _poly(
    (-2.62, -0.42), (-2.40, -1.02), (-1.30, -1.30), (-0.10, -1.14),
    (1.02, -1.34), (2.28, -1.16), (2.74, -0.58), (2.66, 0.22),
    (2.02, 0.74), (1.44, 0.50), (1.06, 0.86), (0.12, 1.02),
    (-1.02, 0.92), (-2.06, 0.62), (-2.56, 0.14),
)
VISOR_INNER = _poly(
    (-2.46, -0.40), (-2.26, -0.92), (-1.28, -1.16), (-0.10, -1.02),
    (1.02, -1.20), (2.16, -1.04), (2.56, -0.56), (2.50, 0.16),
    (1.94, 0.62), (1.42, 0.40), (1.02, 0.72), (0.12, 0.88),
    (-1.00, 0.78), (-1.98, 0.50), (-2.42, 0.10),
)

LENS_A = _poly(
    (-2.30, -0.60), (-1.62, -0.88), (-0.62, -0.78), (-0.30, -0.30),
    (-0.42, 0.22), (-1.10, 0.50), (-2.02, 0.38), (-2.34, -0.04),
)
# Corner cut off at the top right and a slot bitten out of the bottom edge.
LENS_B = _poly(
    (0.34, -0.42), (0.86, -0.88), (1.78, -0.94), (2.36, -0.44),
    (2.40, 0.02), (1.86, 0.34), (1.30, 0.28), (1.22, 0.08),
    (0.92, 0.30), (0.44, 0.06),
)

# --- Brow -------------------------------------------------------------------
# These sit ON the visor rather than above it: the lower edge of each plate
# runs well inside the visor's top edge, and they are drawn after it, so the
# stack reads as armour bolted to the shell. Drawn before it, the parts that
# overlap disappear and what is left looks like two detached wings.
BROW_A1 = _poly(
    (-2.50, -0.86), (-2.20, -1.60), (-0.88, -1.76), (-0.44, -1.30),
    (-0.66, -1.02), (-2.04, -0.90),
)
BROW_A2 = _poly(
    (-2.30, -1.02), (-2.08, -1.48), (-1.02, -1.60), (-0.72, -1.28),
    (-0.88, -1.10), (-1.94, -1.02),
)
BROW_B = _poly(
    (1.00, -1.30), (1.38, -1.66), (2.30, -1.54), (2.54, -1.12),
    (2.22, -0.96), (1.28, -1.06),
)
BROW_B_CHEVRON = _poly((2.66, -1.76), (3.02, -1.42), (2.70, -1.08))

# --- Cheek / jaw ------------------------------------------------------------
CHEEK_A1 = _poly(
    (-2.16, 0.70), (-1.28, 0.98), (-0.90, 1.54), (-1.04, 2.36),
    (-1.62, 2.64), (-2.12, 2.04), (-2.28, 1.26),
)
CHEEK_A2 = _poly(
    (-2.02, 0.86), (-1.40, 1.08), (-1.10, 1.56), (-1.22, 2.20),
    (-1.62, 2.42), (-1.98, 1.94), (-2.12, 1.30),
)
VENTS = (
    ((-2.00, 1.30), (-1.30, 1.36)),
    ((-2.00, 1.56), (-1.24, 1.62)),
    ((-1.96, 1.82), (-1.28, 1.88)),
    ((-1.88, 2.08), (-1.34, 2.12)),
)
# Right side gets a bar broken into four pieces instead of a plate.
JAW_B = (
    _poly((2.28, 0.62), (2.52, 0.74), (2.32, 1.14), (2.08, 1.02)),
    _poly((2.22, 1.24), (2.46, 1.36), (2.20, 1.76), (1.96, 1.64)),
    _poly((2.08, 1.88), (2.32, 2.00), (1.98, 2.36), (1.76, 2.22)),
    _poly((1.84, 2.46), (2.04, 2.58), (1.66, 2.86), (1.48, 2.72)),
)
BRIDGE = _poly((-0.34, 0.94), (0.34, 0.94), (0.26, 1.48), (-0.26, 1.48))
CHIN_BRACKET = _poly((-0.62, 3.10), (-0.62, 3.46), (0.16, 3.52))

# --- Temples ----------------------------------------------------------------
TEMPLE_POD_A = _poly(
    (-2.58, -0.86), (-3.06, -0.68), (-3.10, 0.24), (-2.62, 0.38),
)
TEMPLE_POD_LEDS = ((-2.86, -0.46), (-2.88, -0.14), (-2.90, 0.18))
# Two of the four edges are missing on purpose.
TEMPLE_CAGE_B = (
    _poly((2.62, -0.72), (3.08, -0.58), (3.10, 0.10)),
    _poly((2.66, 0.24), (2.64, -0.20)),
    _poly((2.86, -0.66), (2.88, 0.18)),
)

# --- Circuit traces ---------------------------------------------------------
# Right-angled runs, board-trace style, each carrying a pulse at its own rate.
TRACES = (
    (_poly((-2.36, 0.30), (-2.86, 0.30), (-2.86, 1.14), (-2.44, 1.14),
           (-2.44, 1.86)), 0.42),
    (_poly((1.98, 0.70), (2.56, 0.70), (2.56, 1.46), (2.18, 1.46),
           (2.18, 2.16)), 0.31),
    (_poly((0.10, 1.06), (0.10, 1.66), (0.82, 1.66), (0.82, 2.10)), 0.55),
    (_poly((-0.90, -1.44), (-0.90, -2.10), (0.46, -2.10), (0.46, -1.66)), 0.24),
)
_TRACE_METRICS = tuple((p, *path_lengths(p), speed) for p, speed in TRACES)

# --- Floating holographic segments ------------------------------------------
# (kind, anchor, depth, accent) -- depth drives how far it parallaxes against
# the head. Colours are assigned rather than cycled: rotating through the
# accents by index put the brightest one on the largest element, which pulled
# the eye off the visor.
HOLO = (
    ("bracket_tl", (-3.44, -1.20), 0.55, "cyan"),
    ("chevron", (3.30, -1.56), 0.42, "magenta"),
    ("bar", (3.54, 0.42), 0.85, "violet"),
    ("ticks", (-3.62, 0.86), 0.70, "cyan"),
    ("bracket_br", (2.98, 2.22), 0.50, "violet"),
    ("dots", (-3.06, 2.46), 0.40, "ice"),
    ("arc", (0.05, -2.56), 0.95, "cyan"),
    ("readout", (-2.30, -2.40), 0.60, "magenta"),
)

RETICLE_AT = np.array([1.36, -0.26], dtype=np.float32)

LENS_TEX_MIX = 0.88         # the lens is basically the treated face
ARMOUR_TEX_MIX = 0.16       # a sheen on the plates; more and the thermal ramp
                            # over the forehead turns the armour olive
CHEEK_TEX_MIX = 0.30        # the cheek plate sits in the halftone half, where
                            # the dot screen reads as a machined surface


@register
class CyberpunkVisor(Mask):
    name = "cyberpunk"
    label = "VISOR-77"
    extent = ((-3.85, -3.00), (3.85, 3.75))
    # Just the plated area: brow armour down to the jaw bar, temple pod to
    # temple cage. Roughly half the area of the full extent, and the styling
    # pass is the single most expensive thing the mask asks for.
    texture_extent = ((-3.15, -1.95), (3.15, 2.95))

    def render(self, canvas, ctx):
        a = ctx.accents
        anim = ctx.anim
        # One global emissive gain: the pulse and the tube flicker ride on
        # every neon element together, which is what makes it read as one
        # powered object rather than a set of independently blinking parts.
        gain = (0.80 + 0.34 * anim.pulse + 0.10 * anim.breath) * anim.flicker
        cyan = shade(a["cyan"], gain)
        magenta = shade(a["magenta"], gain)
        violet = shade(a["violet"], gain)
        ice = shade(a["ice"], gain * 0.9)

        self._armour(canvas, ctx, a)
        self._lenses(canvas, ctx, a, cyan, magenta)
        self._rims(canvas, ctx, cyan, magenta, violet, ice)
        self._circuits(canvas, ctx, cyan, magenta)
        self._reticle(canvas, ctx, ice, magenta)
        self._holo(canvas, ctx, cyan, magenta, violet, ice)
        self._motes(canvas, ctx, a)

    # --- plates ------------------------------------------------------------
    def _armour(self, canvas, ctx, a):
        tex = ctx.texture
        dark, dim = a["dark"], a["dim"]

        # Back to front, each layer a tonal step lighter than the one under
        # it. The steps are what give the stack visible thickness, and the
        # order is what makes it a stack: the brow plates go on *after* the
        # visor shell so they overlap it.
        canvas.fill(ctx.pts(TEMPLE_POD_A), shade(dark, 1.5))
        canvas.fill(ctx.pts(VISOR), dark, texture=tex, texture_mix=ARMOUR_TEX_MIX)
        canvas.fill(ctx.pts(VISOR_INNER), shade(dark, 0.55))

        canvas.fill(ctx.pts(BROW_A1), dark, texture=tex, texture_mix=ARMOUR_TEX_MIX)
        canvas.fill(ctx.pts(BROW_A2), shade(dark, 1.9))
        canvas.fill(ctx.pts(BROW_B), dark, texture=tex, texture_mix=ARMOUR_TEX_MIX)

        canvas.fill(ctx.pts(CHEEK_A1), dark, texture=tex, texture_mix=CHEEK_TEX_MIX)
        canvas.fill(ctx.pts(CHEEK_A2), shade(dark, 1.7))
        for quad in JAW_B:
            canvas.fill(ctx.pts(quad), shade(dark, 1.35))
        canvas.fill(ctx.pts(BRIDGE), shade(dark, 1.2))

        # Vent slots are cut into the plate, not glued on top of it: dark
        # strokes on the plate layer, below anything emissive.
        for p, q in VENTS:
            canvas.plate_stroke(ctx.pts([p, q]), shade(dim, 0.35),
                                ctx.px(0.055, lo=1), closed=False)

    def _lenses(self, canvas, ctx, a, cyan, magenta):
        tex = ctx.texture
        # The lens is the face underneath, thermally treated by the existing
        # pipeline and pushed toward the accent. That is where the depth comes
        # from -- a flat fill here kills the whole effect.
        canvas.fill(ctx.pts(LENS_A), shade(a["cyan"], 0.22),
                    texture=tex, texture_mix=LENS_TEX_MIX)
        canvas.fill(ctx.pts(LENS_B), shade(a["violet"], 0.20),
                    texture=tex, texture_mix=LENS_TEX_MIX)

        # Scan bands, clipped to each lens so the sweep stops at the glass.
        anim = ctx.anim
        for lens, sweep, color, height in (
            (LENS_A, anim.sweep, cyan, 0.17),
            (LENS_B, anim.sweep_b, magenta, 0.12),
        ):
            v0, v1 = float(lens[:, 1].min()), float(lens[:, 1].max())
            top = v0 - height + sweep * (v1 - v0 + 2 * height)
            band = clip_slab(lens, top, top + height)
            if len(band) >= 3:
                canvas.glow_fill(ctx.pts(band), shade(color, 0.34))
                edge = clip_slab(lens, top, top + height * 0.18)
                if len(edge) >= 3:
                    canvas.glow_fill(ctx.pts(edge), shade(color, 0.85))

    def _rims(self, canvas, ctx, cyan, magenta, violet, ice):
        hair = ctx.px(0.022, lo=1)
        edge = ctx.px(0.035, lo=1)

        canvas.stroke(ctx.pts(VISOR), cyan, edge, closed=True)
        canvas.stroke(ctx.pts(LENS_A), shade(cyan, 0.85), hair, closed=True)
        canvas.stroke(ctx.pts(LENS_B), shade(magenta, 0.9), hair, closed=True)

        canvas.stroke(ctx.pts(BROW_A1), shade(ice, 0.7), hair, closed=True)
        canvas.stroke(ctx.pts(BROW_A2), shade(cyan, 0.7), hair, closed=True)
        canvas.stroke(ctx.pts(BROW_B), shade(violet, 0.8), hair, closed=True)
        canvas.stroke(ctx.pts(BROW_B_CHEVRON), magenta, edge, closed=False)

        canvas.stroke(ctx.pts(CHEEK_A1), shade(cyan, 0.75), hair, closed=True)
        canvas.stroke(ctx.pts(CHEEK_A2), shade(violet, 0.6), hair, closed=True)
        for quad in JAW_B:
            canvas.stroke(ctx.pts(quad), shade(magenta, 0.8), hair, closed=True)
        canvas.stroke(ctx.pts(BRIDGE), shade(cyan, 0.6), hair, closed=True)
        canvas.stroke(ctx.pts(CHIN_BRACKET), shade(violet, 0.85), hair, closed=False)

        canvas.stroke(ctx.pts(TEMPLE_POD_A), shade(ice, 0.65), hair, closed=True)
        for i, led in enumerate(TEMPLE_POD_LEDS):
            lit = 0.35 + 0.65 * float(ctx.anim.seg[i])
            canvas.dot(ctx.pt(led), shade(cyan if i != 1 else magenta, lit),
                       ctx.px(0.05, lo=1))
        for part in TEMPLE_CAGE_B:
            canvas.stroke(ctx.pts(part), shade(violet, 0.8), hair, closed=False)

    # --- circuits ----------------------------------------------------------
    def _circuits(self, canvas, ctx, cyan, magenta):
        hair = ctx.px(0.02, lo=1)
        t = ctx.anim.t
        for i, (path, cum, total, speed) in enumerate(_TRACE_METRICS):
            base = cyan if i % 2 == 0 else magenta
            canvas.stroke(ctx.pts(path), shade(base, 0.30), hair, closed=False)
            if total <= 0.0:
                continue
            # A head and a short tail: three samples behind the pulse, drawn
            # as one brightening polyline. Cheaper and steadier than dropping
            # a sprite at a sampled position every frame.
            s = (t * speed + 0.19 * i) % 1.0
            tail = [walk(path, cum, total, s - k * 0.035) for k in (3, 2, 1, 0)]
            canvas.stroke(ctx.pts(tail), shade(base, 0.8), hair + 1, closed=False)
            canvas.dot(ctx.pt(walk(path, cum, total, s)), base, ctx.px(0.045, lo=1))

    def _reticle(self, canvas, ctx, ice, magenta):
        anim = ctx.anim
        r = ctx.px(0.62, lo=3)
        c = ctx.pt(RETICLE_AT)
        canvas.arc(c, r, 20, 130, shade(ice, 0.8), ctx.px(0.02, lo=1), angle=anim.spin)
        canvas.arc(c, r, 200, 310, shade(ice, 0.8), ctx.px(0.02, lo=1), angle=anim.spin)
        canvas.arc(c, int(r * 0.62), 0, 360, shade(magenta, 0.35 + 0.4 * anim.pulse),
                   ctx.px(0.02, lo=1), angle=-anim.spin)
        tick = ctx.px(0.16, lo=2)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            canvas.line((c[0] + dx * r * 1.25, c[1] + dy * r * 1.25),
                        (c[0] + dx * (r * 1.25 + tick), c[1] + dy * (r * 1.25 + tick)),
                        shade(ice, 0.7), ctx.px(0.02, lo=1))
        canvas.dot(c, shade(magenta, 0.5 + 0.5 * anim.pulse), ctx.px(0.04, lo=1))

    # --- floating holograms -------------------------------------------------
    def _holo(self, canvas, ctx, cyan, magenta, violet, ice):
        anim = ctx.anim
        hair = ctx.px(0.022, lo=1)
        palette = {"cyan": cyan, "magenta": magenta, "violet": violet, "ice": ice}
        for i, (kind, anchor, depth, accent) in enumerate(HOLO):
            phase = float(anim.seg[i])
            # Parallax against the head turn plus a small independent bob, so
            # they sit in front of the face rather than painted on it.
            u = anchor[0] + depth * (0.45 * ctx.pose.yaw)
            v = anchor[1] + depth * (0.35 * ctx.pose.pitch + 0.06 * (phase - 0.5))
            o = np.array([u, v], dtype=np.float32)
            lit = 0.35 + 0.65 * phase
            self._holo_shape(canvas, ctx, kind, o, shade(palette[accent], lit), hair)

    def _holo_shape(self, canvas, ctx, kind, o, color, hair):
        def at(du, dv):
            return o + np.array([du, dv], dtype=np.float32)

        if kind.startswith("bracket"):
            sx = 1.0 if kind.endswith("tl") else -1.0
            sy = 1.0 if kind.endswith("tl") else -1.0
            canvas.stroke(ctx.pts([at(0.42 * sx, 0), (o[0], o[1]), at(0, 0.42 * sy)]),
                          color, hair + 1, closed=False)
            canvas.stroke(ctx.pts([at(0.30 * sx, 0.16 * sy), at(0.16 * sx, 0.30 * sy)]),
                          color, hair, closed=False)
        elif kind == "chevron":
            for k, s in enumerate((0.0, 0.20, 0.40)):
                canvas.stroke(ctx.pts([at(-0.24 + s, -0.26), at(0.02 + s, 0.0),
                                       at(-0.24 + s, 0.26)]),
                              shade(color, 1.0 - 0.28 * k), hair, closed=False)
        elif kind == "bar":
            canvas.stroke(ctx.pts([at(0, -0.62), at(0, 0.62)]), color, hair, closed=False)
            for k in range(5):
                dv = -0.62 + k * 0.31
                width = 0.16 + 0.10 * ((k * 5 + 3) % 4)
                canvas.stroke(ctx.pts([at(0, dv), at(-width, dv)]),
                              shade(color, 0.55 + 0.15 * k), hair, closed=False)
        elif kind == "ticks":
            for k in range(4):
                dv = -0.34 + k * 0.23
                canvas.stroke(ctx.pts([at(0, dv), at(0.20 + 0.14 * (k % 3), dv)]),
                              shade(color, 0.5 + 0.16 * k), hair, closed=False)
        elif kind == "dots":
            for k in range(3):
                canvas.dot(ctx.pt(at(k * 0.22, 0.0)), shade(color, 0.6 + 0.2 * k),
                           ctx.px(0.04, lo=1))
            canvas.dot(ctx.pt(at(0.11, 0.26)), color, ctx.px(0.03, lo=1))
        elif kind == "arc":
            c = ctx.pt(o)
            r = ctx.px(0.86, lo=4)
            canvas.arc(c, r, 210, 330, color, hair, angle=ctx.anim.spin * 0.5)
            canvas.arc(c, int(r * 1.24), 235, 305, shade(color, 0.6), hair,
                       angle=-ctx.anim.spin * 0.3)
        elif kind == "readout":
            for k, width in enumerate((0.62, 0.38, 0.50)):
                dv = k * 0.20
                canvas.stroke(ctx.pts([at(0, dv), at(width, dv)]),
                              shade(color, 0.45 + 0.2 * k), hair + 1, closed=False)
            if ctx.upx > 50:                     # illegible below this, so skip it
                canvas.text("SYS//77", ctx.pt(at(0.0, -0.22)), shade(color, 0.75),
                            scale=0.016 * ctx.upx, thickness=1)

    def _motes(self, canvas, ctx, a):
        if ctx.particles is None:
            return
        pos, alpha, kind = ctx.particles
        palette = (a["cyan"], a["magenta"], a["ice"])
        canvas.motes(ctx.pts(pos), [palette[int(k)] for k in kind], alpha,
                     radius=ctx.px(0.028, lo=1))


@register
class CyberpunkVisorMono(CyberpunkVisor):
    """The same hardware with the accents collapsed toward one hue -- proof
    that a variant is a subclass and a palette, not a fork of the geometry."""

    name = "cyberpunk-mono"
    label = "VISOR-77/M"

    def render(self, canvas, ctx):
        ctx.accents = dict(ctx.accents)
        ctx.accents["magenta"] = mix(ctx.accents["magenta"], ctx.accents["cyan"], 0.72)
        ctx.accents["violet"] = mix(ctx.accents["violet"], ctx.accents["cyan"], 0.55)
        super().render(canvas, ctx)
