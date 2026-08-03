"""Mask rendering: the ROI contract, the fade, the registry, and the
canonical-space helpers masks are built out of.

The look itself is not testable here. What is testable is that a mask only
touches the rectangle it declared, that it fades rather than blinks, and that
swapping one for another needs nothing outside masks/."""
import numpy as np
import pytest
from conftest import fake_face_landmarks, synth_frame

from arface import face as F
from arface import masks
from arface.anim import AnimationClock, ParticleField
from arface.masks.base import clip_slab, path_lengths, walk
from arface.render import MaskCanvas, mix, shade

W, H = 1280, 720
INK, PAPER = (92, 62, 10), (214, 240, 250)


def pose_for(**kw):
    tr = F.FaceTracker()
    lms = fake_face_landmarks(**kw)
    now = 0.0
    for _ in range(40):                      # let the fade-in finish
        now += 1 / 60
        pose = tr.update(lms, W, H, now, 1 / 60)
    return pose


def render(m, mask_name="cyberpunk", scale=1.0, pose=None, fade=None, t=1.3,
           frame=None):
    """Draw one mask over a synthetic frame; returns (frame, output)."""
    pose = pose or pose_for()
    if fade is not None:
        pose.alpha = fade
    frame = synth_frame(2) if frame is None else frame
    out = frame.copy()
    anim = AnimationClock().sample(t, 1 / 60, 0.3)
    motes = ParticleField().update(1 / 60, 0.3)
    m.draw_mask(frame, out, masks.create(mask_name), pose, anim, scale, motes,
                INK, PAPER, t)
    return frame, out


@pytest.mark.parametrize("name", masks.names())
def test_every_registered_mask_draws_something(m, name):
    frame, out = render(m, name)
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert not np.array_equal(frame, out)


@pytest.mark.parametrize("name", masks.names())
def test_a_mask_only_touches_its_declared_roi(m, name):
    """main.py sizes the ROI from the mask's own `extent`. A mask that draws
    outside it would be clipped in a way nothing else would catch."""
    pose = pose_for()
    frame, out = render(m, name, pose=pose)
    x0, y0, x1, y1 = m.mask_roi(pose, masks.create(name), 1.0, W, H)
    changed = np.any(frame != out, axis=2)
    changed[y0:y1, x0:x1] = False
    assert not changed.any()


def test_the_roi_tracks_the_scale(m):
    pose = pose_for()
    mask = masks.create("cyberpunk")
    small = m.mask_roi(pose, mask, 0.6, W, H)
    big = m.mask_roi(pose, mask, 2.0, W, H)
    assert (big[2] - big[0]) > (small[2] - small[0])
    assert (big[3] - big[1]) > (small[3] - small[1])


def test_a_fully_faded_mask_leaves_the_frame_alone(m):
    """The tracking-lost path ends here: alpha 0 must be a true no-op, not a
    dim ghost sitting on the face."""
    frame, out = render(m, fade=0.0)
    assert np.array_equal(frame, out)


def test_fading_scales_the_whole_mask_down(m):
    frame, full = render(m, fade=1.0)
    _, half = render(m, fade=0.35)
    delta_full = np.abs(full.astype(int) - frame.astype(int)).sum()
    delta_half = np.abs(half.astype(int) - frame.astype(int)).sum()
    assert 0 < delta_half < delta_full


def test_a_face_at_the_frame_edge_does_not_raise(m):
    for cx, cy in ((0.02, 0.5), (0.98, 0.5), (0.5, 0.03), (0.5, 0.97)):
        frame, out = render(m, pose=pose_for(cx=cx, cy=cy))
        assert out.shape == frame.shape


def test_a_face_entirely_off_frame_renders_nothing(m):
    pose = pose_for(cx=-3.0, cy=-3.0)
    frame, out = render(m, pose=pose)
    assert m.mask_roi(pose, masks.create("cyberpunk"), 1.0, W, H) is None
    assert np.array_equal(frame, out)


def test_the_geometry_is_deterministic(m):
    """Same pose, same time, same drawing -- otherwise the mask would shimmer
    while you hold still, whatever the tracking does.

    The texture is off for this one: it goes through `add_grain`, which draws
    fresh film grain every call on purpose, so the composited frame is
    deliberately not identical twice running.
    """
    m.TEXTURE_ON = False
    pose = pose_for()
    _, a = render(m, pose=pose)
    _, b = render(m, pose=pose)
    assert np.array_equal(a, b)


def test_the_mask_animates_over_time(m):
    pose = pose_for()
    _, a = render(m, pose=pose, t=1.0)
    _, b = render(m, pose=pose, t=1.4)
    assert not np.array_equal(a, b)


def test_the_mask_moves_with_the_head(m):
    _, left = render(m, pose=pose_for(cx=0.35))
    _, right = render(m, pose=pose_for(cx=0.65))
    assert not np.array_equal(left, right)


def test_turning_the_texture_off_changes_the_plates(m):
    pose = pose_for()
    _, textured = render(m, pose=pose)
    m.TEXTURE_ON = False
    _, flat = render(m, pose=pose)
    assert not np.array_equal(textured, flat)


def test_a_mask_without_a_texture_extent_asks_for_no_styling(m):
    """`texture_extent = None` has to actually skip the styling pass; it is
    the most expensive thing a frame does."""
    lattice = masks.create("lattice")
    assert lattice.texture_extent is None
    pose = pose_for()
    roi = m.mask_roi(pose, lattice, 1.0, W, H)
    assert m.mask_texture(synth_frame(2), lattice, pose, 1.0, roi,
                          INK, PAPER, 1.0) is None


def test_the_texture_box_sits_inside_the_mask_extent(m):
    """It indexes the ROI-sized buffer directly, so the styled box must never
    reach outside the extent the ROI is cut from."""
    pose = pose_for()
    mask = masks.create("cyberpunk")
    for scale in (0.55, 1.0, 2.2):
        x0, y0, x1, y1 = pose.bbox(mask.corners(), scale, pad=m.MASK_ROI_PAD)
        tx0, ty0, tx1, ty1 = pose.bbox(mask.texture_corners(), scale)
        assert x0 <= tx0 and y0 <= ty0 and tx1 <= x1 and ty1 <= y1


def test_the_texture_is_clipped_to_the_roi_at_the_frame_edge(m):
    """A head half out of frame clips the ROI but not the canonical texture
    box, so the write into the ROI-sized buffer has to be clamped."""
    for cx, cy in ((0.03, 0.5), (0.97, 0.5), (0.5, 0.05), (0.5, 0.95)):
        pose = pose_for(cx=cx, cy=cy)
        mask = masks.create("cyberpunk")
        roi = m.mask_roi(pose, mask, 1.6, W, H)
        texture = m.mask_texture(synth_frame(2), mask, pose, 1.6, roi,
                                 INK, PAPER, 1.0)
        assert texture.shape == (roi[3] - roi[1], roi[2] - roi[0], 3)


# --- registry ---------------------------------------------------------------
def test_the_registry_holds_the_masks_that_exist():
    assert "cyberpunk" in masks.names()
    assert isinstance(masks.create("cyberpunk"), masks.Mask)


def test_next_name_cycles_and_wraps():
    order = masks.names()
    seen = [order[0]]
    for _ in range(len(order)):
        seen.append(masks.next_name(seen[-1]))
    assert seen[-1] == order[0]
    assert set(seen) == set(order)


def test_next_name_recovers_from_an_unknown_name():
    assert masks.next_name("does-not-exist") == masks.names()[0]


def test_create_rejects_an_unknown_name():
    with pytest.raises(KeyError):
        masks.create("does-not-exist")


# --- canonical helpers ------------------------------------------------------
def test_clip_slab_keeps_only_the_band():
    square = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], dtype=np.float32)
    band = clip_slab(square, -0.5, 0.5)
    assert band[:, 1].min() >= -0.5 - 1e-5
    assert band[:, 1].max() <= 0.5 + 1e-5
    assert band[:, 0].min() == pytest.approx(-1.0)
    assert band[:, 0].max() == pytest.approx(1.0)


def test_clip_slab_outside_the_polygon_is_empty():
    square = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], dtype=np.float32)
    assert len(clip_slab(square, 5.0, 6.0)) == 0


def test_clip_slab_covering_everything_is_the_polygon():
    square = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], dtype=np.float32)
    assert len(clip_slab(square, -9.0, 9.0)) == 4


def test_walk_runs_the_length_of_the_path():
    path = np.array([(0, 0), (0, 2), (3, 2)], dtype=np.float32)
    cum, total = path_lengths(path)
    assert total == pytest.approx(5.0)
    assert np.allclose(walk(path, cum, total, 0.0), (0, 0))
    assert np.allclose(walk(path, cum, total, 1.0), (3, 2))
    assert np.allclose(walk(path, cum, total, 0.4), (0, 2))


def test_walk_clamps_outside_the_path():
    path = np.array([(0, 0), (1, 0)], dtype=np.float32)
    cum, total = path_lengths(path)
    assert np.allclose(walk(path, cum, total, -1.0), (0, 0))
    assert np.allclose(walk(path, cum, total, 3.0), (1, 0))


# --- render layer -----------------------------------------------------------
def test_the_emissive_layer_blooms_wider_than_it_draws():
    """A 1px stroke has to end up inside a soft halo; that is the difference
    between light and a sticker."""
    canvas = MaskCanvas(120, 120)
    canvas.line((60, 20), (60, 100), (255, 255, 255), 1)
    bloom = canvas.bloom(1.0)
    assert bloom[60, 60].max() > 0
    assert bloom[60, 70].max() > 0           # ten px off the stroke, still lit
    assert canvas.emis[60, 70].max() == 0    # ...but not in the crisp core


def test_compositing_only_touches_the_plated_area():
    canvas = MaskCanvas(200, 200)
    canvas.fill([(10, 10), (60, 10), (60, 60), (10, 60)], (255, 255, 255))
    dst = np.zeros((200, 200, 3), dtype=np.uint8)
    canvas.composite(dst, fade=1.0, bloom_strength=0.0)
    assert dst[30, 30].max() > 200
    assert dst[150, 150].max() == 0


def test_an_untouched_canvas_composites_to_nothing():
    canvas = MaskCanvas(64, 64)
    dst = np.full((64, 64, 3), 40, dtype=np.uint8)
    before = dst.copy()
    canvas.composite(dst, fade=1.0, bloom_strength=1.0)
    assert np.array_equal(dst, before)


def test_shade_and_mix_stay_in_range():
    assert shade((255, 255, 255), 4.0) == (255, 255, 255)
    assert shade((100, 100, 100), 0.0) == (0, 0, 0)
    assert mix((0, 0, 0), (200, 100, 50), 0.5) == (100, 50, 25)
    assert mix((10, 20, 30), (200, 100, 50), 5.0) == (200, 100, 50)


# --- particles --------------------------------------------------------------
def test_particles_respawn_instead_of_running_out():
    field = ParticleField(count=32)
    for _ in range(600):
        pos, alpha, kind = field.update(1 / 60, 0.5)
    assert np.isfinite(pos).all()
    assert len(pos) == 32
    assert (alpha > 0).any()
    assert abs(pos).max() < 30.0             # canonical units: still near a face


def test_particle_alpha_envelopes_never_pop():
    field = ParticleField(count=64)
    for _ in range(300):
        _, alpha, _ = field.update(1 / 60, 0.0)
        assert alpha.min() >= 0.0 and alpha.max() <= 1.0


def test_a_stalled_frame_does_not_teleport_the_particles():
    field = ParticleField(count=16)
    before = field.pos.copy()
    field.update(5.0, 0.0)                   # a five second hitch
    assert np.abs(field.pos - before).max() < 6.0
