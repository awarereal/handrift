"""Styling invariants, and guards on the three table-driven rewrites in the
render path. Each of those replaced straightforward per-pixel numpy with a
lookup that has to produce the identical image; these pin that down."""
import numpy as np

INK, PAPER = (92, 62, 10), (214, 240, 250)


def test_distance_field_slice_matches_one_built_at_that_size(m):
    """The cache holds one full-size field per (cell, angle) and slices it.
    That is only sound because every value comes from absolute pixel
    coordinates -- if that ever stops being true, the dot lattice shifts."""
    m._dist_cache.clear()
    full = m._dot_distance_field(m.FRAME_H, m.FRAME_W, 9).copy()
    m._dist_cache.clear()
    small = m._dot_distance_field(211, 307, 9)
    assert np.array_equal(small, full[:211, :307])


def test_distance_field_is_cached_per_pitch_not_per_size(m):
    """The old key included (h, w), so it missed on nearly every call as ROIs
    changed size with the hands."""
    m._dist_cache.clear()
    for size in ((211, 307), (640, 480), (99, 1280)):
        m._dot_distance_field(size[0], size[1], 9)
    assert len(m._dist_cache) == 1


def test_distance_field_is_a_rotated_lattice(m):
    """An axis-aligned grid is the main thing that makes generated halftone
    read as fake, so the screen angle must actually be applied."""
    m._dist_cache.clear()
    rotated = m._dot_distance_field(200, 200, 10, m.SCREEN_ANGLE_DEG).copy()
    aligned = m._dot_distance_field(200, 200, 10, 0.0)

    assert rotated.min() < 0.05                     # lattice points are hit
    assert not np.allclose(rotated, aligned)
    # an unrotated screen repeats every `cell` px along a row; a rotated one
    # does not, which is the whole point
    assert np.allclose(aligned[0, :50], aligned[0, 10:60])
    assert not np.allclose(rotated[0, :50], rotated[0, 10:60])


def test_thermal_tables_match_the_per_pixel_reference(m):
    """Contour quantization, the IR ramp and the scanline darkening were three
    full-frame float passes; they are now baked into two 256-entry tables."""
    values = np.arange(256, dtype=np.uint8)
    step = 255.0 / (m.THERMAL_LEVELS - 1)
    quantized = (np.round(values.astype(np.float32) / step) * step).astype(np.uint8)
    expect = m.THERMAL_LUT[quantized]
    assert np.array_equal(m.THERMAL_RAMP.reshape(256, 3), expect)
    assert np.array_equal(m.THERMAL_RAMP_DARK.reshape(256, 3),
                          (expect.astype(np.float32) * 0.88).astype(np.uint8))


def test_thermal_darkens_every_third_row(m):
    gray = np.full((30, 40), 200, dtype=np.uint8)
    out = m.thermal_style(gray, 1.0)                # t=1.0: outside the glitch phase
    assert out[0].mean() < out[1].mean()
    assert np.array_equal(out[1], out[2])


def test_thermal_quantizes_into_bands(m):
    """A smooth ramp in must come out as a small number of flat steps."""
    gray = np.tile(np.linspace(0, 255, 256, dtype=np.uint8), (6, 1))
    out = m.thermal_style(gray, 1.0)
    bands = len(np.unique(out[1].reshape(-1, 3), axis=0))
    assert bands <= m.THERMAL_LEVELS


def test_add_grain_matches_the_int16_reference(m):
    """cv2.add's saturating uint8 add replaced clipping an int16 sum."""
    img = np.tile(np.arange(80, dtype=np.uint8)[None, :, None], (60, 1, 3)) * 3
    img = img.astype(np.uint8)
    saved = m._rng.bit_generator.state
    got = m.add_grain(img)

    m._rng.bit_generator.state = saved
    h, w = img.shape[:2]
    oy = int(m._rng.integers(0, m._NOISE_BANK.shape[0] - h + 1))
    ox = int(m._rng.integers(0, m._NOISE_BANK.shape[1] - w + 1))
    noise = m._NOISE_BANK[oy:oy + h, ox:ox + w]
    expect = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    assert np.array_equal(got, expect)


def test_grain_bank_is_the_same_noise_in_every_channel(m):
    """It is monochrome grain; the 3-channel bank exists so the crop can go
    straight into cv2.add, not to tint anything."""
    assert np.array_equal(m._NOISE_BANK[..., 0], m._NOISE_BANK[..., 1])
    assert np.array_equal(m._NOISE_BANK[..., 0], m._NOISE_BANK[..., 2])


def test_halftone_uses_only_ink_paper_and_the_fringe_mix(m):
    """The LUT paint has to reproduce the three-colour result exactly: paper,
    ink, and the misregistration mix -- nothing interpolated."""
    gray = (np.mgrid[0:120, 0:160][1] * 1.6).astype(np.uint8)
    out = m.halftone_dots(gray, INK, PAPER, 9)
    mix = (0.55 * np.array(INK) + 0.45 * np.array(PAPER)).astype(np.uint8)
    present = {tuple(c) for c in np.unique(out.reshape(-1, 3), axis=0)}
    assert present <= {INK, PAPER, tuple(int(v) for v in mix)}
    assert INK in present and PAPER in present


def test_halftone_puts_more_ink_where_the_image_is_darker(m):
    dark = m.halftone_dots(np.full((90, 120), 40, dtype=np.uint8), INK, PAPER, 9)
    light = m.halftone_dots(np.full((90, 120), 210, dtype=np.uint8), INK, PAPER, 9)
    assert dark.mean() < light.mean()


def test_halftone_dot_area_tracks_ink_amount(m):
    """sqrt on the radius is what makes dot AREA linear in ink, like a real
    screen; without it midtones come out far too dark."""
    coverage = []
    for level in (60, 120, 180):
        out = m.halftone_dots(np.full((180, 240), level, dtype=np.uint8),
                              (0, 0, 0), (255, 255, 255), 9)
        coverage.append(float((out[:, :, 0] < 128).mean()))
    assert coverage[0] > coverage[1] > coverage[2]
    # halfway between the two extremes, coverage should be roughly halfway too
    midpoint = (coverage[0] + coverage[2]) / 2
    assert abs(coverage[1] - midpoint) < 0.15


def test_style_panel_leaves_the_two_treatments_alone_outside_the_seam(m):
    """Only the seam band is composited; everything else is a straight copy of
    one treatment or the other (plus grain)."""
    gray = (np.mgrid[0:400, 0:600][1] % 256).astype(np.uint8)
    top = m.thermal_style(gray, 1.0)
    bottom = m.halftone_dots(gray, INK, PAPER)
    out = m.style_panel(gray, INK, PAPER, 1.0)

    above = int(200 - m.SEAM_BLEND_PX) - 2
    below = int(200 + m.SEAM_BLEND_PX) + 2
    assert np.abs(out[:above].astype(int) - top[:above].astype(int)).mean() < 6
    assert np.abs(out[below:].astype(int) - bottom[below:].astype(int)).mean() < 6


def test_style_panel_handles_a_panel_smaller_than_the_seam(m):
    """A pinched slab or a tiny fist ROI can be shorter than the blend band."""
    gray = np.full((12, 20), 128, dtype=np.uint8)
    out = m.style_panel(gray, INK, PAPER, 1.0)
    assert out.shape == (12, 20, 3)


def test_style_panel_seam_actually_blends(m):
    """Mid-seam rows should be a mix, not a hard cut from one to the other."""
    gray = np.full((400, 600), 90, dtype=np.uint8)
    top = m.thermal_style(gray, 1.0).astype(int)
    bottom = m.halftone_dots(gray, INK, PAPER).astype(int)
    out = m.style_panel(gray, INK, PAPER, 1.0).astype(int)
    row = out[200].mean()
    assert min(top[200].mean(), bottom[200].mean()) - 8 < row
    assert row < max(top[200].mean(), bottom[200].mean()) + 8


def test_riso_palette_cycles_and_wraps(m):
    a = m.riso_colors(0.0)
    b = m.riso_colors(m.PALETTE_PERIOD * 0.5)
    wrapped = m.riso_colors(m.PALETTE_PERIOD * len(m.RISO_PALETTES))
    assert a != b
    assert wrapped == a
    for ink, paper in (a, b):
        assert all(0 <= c <= 255 for c in ink + paper)
