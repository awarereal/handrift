"""Canonical-space transforms and the rift compositor's clipped blit."""
import numpy as np
import pytest

from arface.face import apply_affine, solve_affine


def test_apply_affine_matches_the_matrix_it_was_given():
    a = np.array([[2.0, 0.5, 100.0], [-0.25, 3.0, 40.0]], dtype=np.float32)
    got = apply_affine(a, [(1.0, 2.0), (-3.0, 0.5)])
    assert np.allclose(got[0], (2.0 + 1.0 + 100.0, -0.25 + 6.0 + 40.0))
    assert np.allclose(got[1], (-6.0 + 0.25 + 100.0, 0.75 + 1.5 + 40.0))


def test_apply_affine_takes_a_single_point():
    a = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 7.0]], dtype=np.float32)
    assert np.allclose(apply_affine(a, (2.0, 3.0))[0], (7.0, 10.0))


def test_solve_affine_inverts_apply_affine():
    """Round trip: push the fit anchors through a matrix, solve, get it back.
    Everything the mask draws hangs off this being exact."""
    from arface.face import CANON, FIT_POINTS

    want = np.array([[62.0, 7.0, 640.0], [-9.0, 71.0, 300.0]], dtype=np.float32)
    canon = np.array([CANON[name] for _, name in FIT_POINTS], dtype=np.float32)
    got = solve_affine(apply_affine(want, canon))
    assert np.allclose(got, want, atol=1e-3)


def test_solve_affine_averages_rather_than_interpolating():
    """Twelve correspondences, six unknowns: an over-determined fit must not
    pass exactly through points that disagree."""
    from arface.face import CANON, FIT_POINTS

    canon = np.array([CANON[name] for _, name in FIT_POINTS], dtype=np.float32)
    observed = apply_affine(np.array([[60.0, 0.0, 600.0], [0.0, 60.0, 300.0]],
                                     dtype=np.float32), canon)
    observed[0] += (50.0, 0.0)
    fitted = apply_affine(solve_affine(observed), canon)
    assert np.linalg.norm(fitted[0] - observed[0]) == pytest.approx(50.0, abs=25.0)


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
