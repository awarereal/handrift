"""A second mask, deliberately nothing like the first.

Its only job is to be the proof that the seam holds: a wireframe net with no
plates, no lenses, no texture and no particles, sharing every line of the
tracking, gesture, scaling and compositing code. If adding this had required
touching anything outside this file, the architecture would be wrong.
"""
import numpy as np

from ..render import shade
from . import register
from .base import Mask

NODES = np.array([
    (0.00, -2.10), (-1.20, -1.70), (1.20, -1.70),
    (-2.20, -0.60), (2.20, -0.60),
    (-1.00, 0.00), (1.00, 0.00),
    (-2.35, 0.75), (2.35, 0.75),
    (0.00, 1.45),
    (-1.60, 1.60), (1.60, 1.60),
    (-0.80, 2.25), (0.80, 2.25),
    (-1.55, 2.45), (1.55, 2.45),
    (0.00, 3.30),
], dtype=np.float32)

EDGES = (
    (0, 1), (0, 2), (1, 3), (2, 4), (1, 5), (2, 6), (1, 2),
    (3, 5), (4, 6), (3, 7), (4, 8), (5, 9), (6, 9),
    (7, 10), (8, 11), (5, 10), (6, 11), (9, 12), (9, 13),
    (10, 12), (11, 13), (10, 14), (11, 15), (12, 13),
    (14, 16), (15, 16), (12, 16), (13, 16), (14, 12), (15, 13),
)

OVAL = np.array([
    (0.00, -2.45), (1.05, -2.20), (1.95, -1.45), (2.42, -0.35),
    (2.48, 0.75), (2.20, 1.75), (1.65, 2.55), (0.85, 3.15),
    (0.00, 3.42), (-0.85, 3.15), (-1.65, 2.55), (-2.20, 1.75),
    (-2.48, 0.75), (-2.42, -0.35), (-1.95, -1.45), (-1.05, -2.20),
], dtype=np.float32)


@register
class Lattice(Mask):
    name = "lattice"
    label = "MESH-01"
    extent = ((-2.9, -2.9), (2.9, 3.8))

    def render(self, canvas, ctx):
        anim = ctx.anim
        cyan, magenta, ice = (ctx.accents["cyan"], ctx.accents["magenta"],
                              ctx.accents["ice"])
        hair = ctx.px(0.02, lo=1)
        nodes = ctx.pts(NODES)

        # Each edge lights on its own phase, so the charge appears to cross the
        # net rather than the whole thing blinking.
        for k, (i, j) in enumerate(EDGES):
            lit = 0.22 + 0.78 * (0.5 + 0.5 * np.sin(2 * np.pi * (0.35 * anim.t + k * 0.07)))
            canvas.stroke([nodes[i], nodes[j]],
                          shade(cyan if k % 3 else magenta, lit * anim.flicker),
                          hair, closed=False)

        for k, node in enumerate(nodes):
            lit = 0.4 + 0.6 * float(anim.seg[k % len(anim.seg)])
            canvas.dot(node, shade(ice, lit), ctx.px(0.035, lo=1))

        canvas.stroke(ctx.pts(OVAL), shade(cyan, 0.5 + 0.5 * anim.pulse),
                      hair + 1, closed=True)

        if ctx.particles is not None:
            pos, alpha, kind = ctx.particles
            palette = (cyan, magenta, ice)
            canvas.motes(ctx.pts(pos), [palette[int(x)] for x in kind], alpha,
                         radius=ctx.px(0.025, lo=1))
