"""Slab quad construction and the rift compositor's clipped blit."""
import numpy as np


def test_quad_is_ordered_tl_tr_br_bl(m):
    """draw_slab hands this straight to getPerspectiveTransform, which will
    happily produce a folded quad if the winding is wrong."""
    quad = m.slab_quad((200, 400), (800, 400), 100, 50, 0.4)
    tl, tr, br, bl = quad
    assert tl[0] < tr[0] and bl[0] < br[0]
    assert tl[1] < bl[1] and tr[1] < br[1]


def test_tilt_narrows_the_far_edge(m):
    m.TILT_ON = True
    quad = m.slab_quad((200, 400), (800, 400), 100, 50, 0.4)
    far = np.linalg.norm(quad[1] - quad[0])
    near = np.linalg.norm(quad[2] - quad[3])
    assert far < near


def test_tilt_off_gives_a_flat_band(m):
    m.TILT_ON = False
    quad = m.slab_quad((200, 400), (800, 400), 100, 50, 0.4)
    assert np.isclose(np.linalg.norm(quad[1] - quad[0]),
                      np.linalg.norm(quad[2] - quad[3]))


def test_quad_extends_past_the_fingertips(m):
    """BAND_EXTEND runs the plane out beyond the hands so it reads as a
    surface passing through them, not a bar strung between them."""
    m.TILT_ON = False
    extend = 50
    quad = m.slab_quad((200, 400), (800, 400), 100, extend, 0.0)
    assert quad[:, 0].min() < 200 - extend + 1
    assert quad[:, 0].max() > 800 + extend - 1


def test_quad_follows_a_diagonal_axis(m):
    """The band is perpendicular to the p1->p2 axis at any angle."""
    quad = m.slab_quad((200, 200), (700, 700), 100, 0, 0.0)
    axis = np.array([700 - 200, 700 - 200], dtype=np.float32)
    axis /= np.linalg.norm(axis)
    across = quad[3] - quad[0]                    # bl - tl, the thickness edge
    assert abs(float(np.dot(across / np.linalg.norm(across), axis))) < 1e-5


def test_blit_clips_at_the_canvas_edge(m):
    """Rift slices deliberately hang past the canvas; both rects get trimmed
    to the overlap rather than raising."""
    canvas = np.zeros((100, 100, 3), dtype=np.uint8)
    src = np.full((40, 40, 3), 200, dtype=np.uint8)
    assert m.blit(canvas, src, -20, -20) == (0, 0, 20, 20)
    assert canvas[0, 0].tolist() == [200, 200, 200]
    assert canvas[25, 25].tolist() == [0, 0, 0]


def test_blit_takes_the_right_part_of_the_source(m):
    """Clipping the top-left corner must advance into the source, not just
    shrink the destination."""
    canvas = np.zeros((100, 100, 3), dtype=np.uint8)
    src = np.zeros((40, 40, 3), dtype=np.uint8)
    src[30, 30] = (10, 20, 30)
    m.blit(canvas, src, -20, -20)
    assert canvas[10, 10].tolist() == [10, 20, 30]


def test_blit_fully_offscreen_is_a_noop(m):
    canvas = np.zeros((100, 100, 3), dtype=np.uint8)
    src = np.full((10, 10, 3), 255, dtype=np.uint8)
    assert m.blit(canvas, src, 200, 5) is None
    assert canvas.max() == 0


def test_blit_dims_the_echo_slices(m):
    canvas = np.zeros((50, 50, 3), dtype=np.uint8)
    src = np.full((10, 10, 3), 200, dtype=np.uint8)
    m.blit(canvas, src, 0, 0, dim=0.5)
    assert canvas[0, 0].tolist() == [100, 100, 100]


def test_bracket_arms_point_into_the_box(m):
    """kind names which corner the bracket sits on; its arms run along that
    corner's two edges."""
    img = np.zeros((60, 60, 3), dtype=np.uint8)
    m._bracket(img, (20, 20), 10, 1, (255, 255, 255), "tl")
    assert img[20, 25].max() > 0        # arm runs right
    assert img[25, 20].max() > 0        # arm runs down
    assert img[20, 15].max() == 0
    assert img[15, 20].max() == 0
