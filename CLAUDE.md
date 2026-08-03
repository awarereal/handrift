# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A live webcam AR filter: mediapipe FaceMesh drives a cyberpunk holographic
visor locked to the user's face, a two-hand pinch gesture resizes it, and the
whole thing is composited into a fractured "rift" interface on a 1600x920
canvas. There is no build step. Nothing is ever written to disk at runtime —
frames exist only in RAM (recording/export features were deliberately removed;
do not add disk writes back). Debug PNGs written to a scratch directory during
development are fine; writes from the frame loop are not.

`main.py` (~950 lines) owns capture, the frame loop, the thermal/halftone
styling engine and the rift interface. Everything about the mask lives in the
`arface/` package. `main.py` imports with no side effects: setup and the frame
loop live in `main()` behind an `if __name__ == "__main__"` guard, so tests and
REPL sessions can import it without opening the camera.

## Environment and commands

Use the project venv at `.venv` (Python 3.12) — **not** the system Python
(3.14, Homebrew), which has no compatible mediapipe wheel. Note `.venv` lives
in the main checkout only; from a worktree, invoke it by absolute path.

```sh
.venv/bin/python main.py                 # run (needs webcam + display; won't work headless)
.venv/bin/python -m pytest tests/ -q     # full suite, no camera or display needed
.venv/bin/python -m ruff check .         # lint (config in ruff.toml)
.venv/bin/python -m py_compile main.py   # quick syntax check
```

Dev tools are in `requirements-dev.txt` (pytest, ruff); `.github/workflows/ci.yml` runs lint + tests on Linux.

Recreate the environment if needed:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

### Version pins that matter

- `mediapipe==0.10.21` is pinned deliberately: 0.10.30+ and 1.0 removed the legacy `mp.solutions` API this project is built on (`mp.solutions.hands`, `mp.solutions.face_mesh`). Do not upgrade mediapipe without porting to the new Tasks API.
- mediapipe 0.10.21 itself pins `numpy<2` and pulls in `opencv-contrib-python`; expect numpy 1.26.x / opencv 4.x in the venv even though newer versions exist.
- `requirements.txt` is authoritative.

Running the script requires camera permission for the terminal (System Settings > Privacy & Security > Camera) — it exits with a clear message otherwise. Camera access cannot be granted to sandboxed/background shells, so live *visual* checks must happen from the user's own terminal.

Everything else is testable headlessly: `import main` is side-effect free, and
`tests/conftest.py` provides `run_headless()`, which stubs capture, display and
**both** mediapipe models (scripted fakes via `two_open_hands` / `one_fist` /
`two_pinching_hands`, and `face_still` / `face_moving` / `face_dropout` /
`no_face`) so the real frame loop runs against synthetic frames. Use it rather
than reaching for `runpy`.

**You can see the mask without a camera.** Render it over a synthetic face into
a PNG in a scratch directory and read the image back; that is the only visual
check available headlessly, and it catches what tests cannot — the first
version of the brow armour was drawn *before* the visor shell, so the shell
covered the overlap and the plates read as two detached wings floating above
the head. Nothing in the suite noticed.

**Render changes must be checked for pixel equivalence.** Much of the styling
path is table-driven precisely because it must reproduce an earlier per-pixel
implementation exactly; `tests/test_style.py` pins the tables against their
per-pixel references. If you touch styling, render fixed inputs before and
after and diff the arrays.

## Architecture

### `arface/` — the mask system

The split exists so that a new mask is one new file. Masks are authored in
**canonical face space** (eyes at (-1, 0) and (1, 0), chin near (0, 3.4), one
unit = half the inter-pupillary distance) and never see a landmark, a pixel
coordinate, a hand, or a mediapipe result — only a `RenderContext` carrying one
2x3 affine and the animation phases. Adding `arface/masks/foo.py` with a
`@register`ed subclass of `Mask` is the whole job; if a change needs to touch
anything outside `masks/`, the seam is in the wrong place.

- `filters.py` — `OneEuro` (shared by hand kinematics, face pose and gesture) and `ease()`. `main.py` re-exports `OneEuro`.
- `face.py` — `CANON` anchor table, `FIT_POINTS`, `solve_affine`, `FaceTracker`, `FacePose`.
- `gesture.py` — `PinchTracker` (per-hand pinch, Schmitt + hold), `TwoHandPinchScale` (span -> scale target).
- `scaling.py` — `ScaleController`, `MIN_SCALE`/`MAX_SCALE`.
- `anim.py` — `AnimationClock` -> `AnimFrame` (pulse, sweeps, glitch, flicker, spin, per-segment phases), `ParticleField`.
- `render.py` — `MaskCanvas` (plate + emissive layers, bloom, ROI composite), `shade`, `mix`.
- `masks/` — `base.py` (`Mask`, `RenderContext`, `clip_slab`, `path_lengths`/`walk`), the registry in `__init__.py`, `cyberpunk.py`, `lattice.py`.

### Frame flow

1. **Capture**: 1280x720 via AVFoundation, forced to MJPG (raw YUY2 caps at 5–10fps at HD).
2. **Detect**: FaceMesh and Hands both run on one 0.5-scaled `INTER_AREA` copy marked non-writeable (skips an internal copy in the legacy API). `refine_landmarks` stays off — the iris landmarks cost several ms and nothing reads them.
3. **Face pose** (`FaceTracker.update`): least-squares affine over 12 rigid landmarks, then One Euro on the translation and on the 2x2 linear part separately. Yaw/pitch hints come from raw landmark asymmetry, *not* from the affine — a least-squares fit maps canonical onto observed, so a turned head shows up as a shortened basis vector with no sign attached.
4. **Hand kinematics** (`HandTracker.update`): per-hand One Euro over the fingertip centroid; the smoothed derivative doubles as velocity. State is keyed by handedness label, *not* list index — mediapipe reorders hands between frames; `assign_labels` also resolves duplicate-label frames by proximity. A `HAND_GRACE_FRAMES` window rides out 1–2 frame dropouts.
5. **Gesture**: pinch ratio = thumb-index gap / palm size, Schmitt-triggered; both hands pinched -> `TwoHandPinchScale` latches a reference span and returns `latched_scale * span/ref_span`; `ScaleController` eases toward it.
6. **Mask** (`draw_mask`): ROI from the mask's declared `extent`, styled texture over its (smaller) `texture_extent`, plates + emissive into a `MaskCanvas`, bloom, composite at `pose.alpha`.
7. **Trails** (`apply_trails`): lighten-blend of the decayed previous frame, uint8-only through a preallocated ghost buffer.
8. **Rift compose** (`update_rift_state` + `compose_rift`): as before, plus a mask readout row and a rail scale gauge; with no hands but a face on screen the head drives the parallax instead of the idle drift. All eases are framerate-independent (`1 - exp(-dt/tau)`). Static chrome renders once into `BG_PLATE`.

### Things that bite

- **Plate draw order is the composition.** `_armour` draws back to front and the brow plates go on *after* the visor shell. Reorder them and the mask stops reading as a stack.
- `Mask.texture_extent` must cover every plate drawn with `texture=`. It is a separate, smaller box than `extent` purely for speed; the styled buffer is ROI-sized, so the box is clamped to the ROI before use. `None` means "no texture", and then no styling pass runs at all.
- `style_panel`'s thermal/halftone seam sits at the *styled box's* vertical middle, which over a face lands just below the eyes. Changing `texture_extent` moves the seam on the face.
- Rendering is **not** bit-identical frame to frame while the texture is on: `add_grain` draws fresh grain every call, by design. Determinism tests have to set `TEXTURE_ON = False`.
- Runtime keyboard controls mutate module-level config globals (`SIZE_MULT`, `DOT_CELL`, `TEXTURE_ON`, `MASK_NAME`, `SCALE_RESET`) — `handle_key` declares them `global`. Changing `DOT_CELL` must clear `_dist_cache` (the memoized halftone distance field).
- `_dist_cache` is keyed on `(cell, angle)` and holds one **full-frame** field that callers slice, *not* one entry per requested size. That is only valid because every value derives from absolute pixel coordinates. Keying it by `(h, w)` again would miss on nearly every call, since the mask ROI changes size every frame with the head and the scale gesture.
- `_NOISE_BANK` is stored 3-channel (identical grain per channel) so crops feed straight into `cv2.add`. It is not for tinting.
- `--hand-stride` defaults to 2. On a skipped frame *nothing* hand-related is touched — no tracker update, no pinch update — because feeding those an empty frame would advance grace counters and drop the latched pinch reference. Do not "fix" it by passing stale observations through.
- Mediapipe Hands costs ~17ms whenever no hand is in view (the palm detector re-runs on every frame it fails), against ~2ms for FaceMesh. Hands, not the mask, are the frame budget.
- Preallocated buffers (`_ghost_buf`, `RIFT_CANVAS`, `BG_PLATE`, `_NOISE_BANK`) assume `FRAME_W/H` and `CANVAS_W/H`; change those constants together.
- The window is created with `WINDOW_NORMAL` and resized to 1280x736; the composition buffer stays 1600x920 so halftone dots remain 1:1.
- The loop exits on `q`, on the window being closed from its title bar (`window_closed`, since the close button sends no key), or when the camera stops delivering frames. Cleanup sits in a `finally` — don't move it back out, or a crash leaves the camera claimed. Both mediapipe graphs get closed there.
- `PAUSED` holds the loop *before* capture and freezes the clock (`start_time` advances with the pause) so the palette and glitch phase don't jump when it resumes. The paused branch recomposes from the retained `output`, so it needs `output`/`t`/`ink_color`/`paper_color` to be seeded before the loop.
- A manual palette step (`p`) moves `PALETTE_TARGET`; `PALETTE_SHIFT` eases toward it in the loop and is added to `t` inside `riso_colors`, so the step runs through the existing crossfade instead of hard-cutting.

CLI: `--camera N`, `--no-mirror`, `--mask NAME`, `--hand-stride N`. `main(argv=None)` parses `sys.argv` when called with no argument, so tests must pass `main([])`.

Keyboard controls: `q`/`Esc` quit, `space` hold, `p` palette step, `m` cycle mask, `[`/`]` mask size, `r` reset scale, `-`/`=` halftone dot size, `t` plate texture toggle.
