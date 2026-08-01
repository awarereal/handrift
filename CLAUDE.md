# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A single-file interactive webcam art filter (`main.py`, ~950 lines): mediapipe hand tracking drives thermal/halftone styled regions over live video, embedded in a fractured "rift" interface composited on a 1600x920 canvas. There are no tests, no linter config, and no build step. Nothing is ever written to disk at runtime — frames exist only in RAM (recording/export features were deliberately removed; do not add disk writes back).

## Environment and commands

Use the project venv at `.venv` (Python 3.12) — **not** the system Python (3.14, Homebrew), which has no compatible mediapipe wheel.

```sh
.venv/bin/python main.py          # run (needs webcam + display; won't work headless)
.venv/bin/python -m py_compile main.py   # sanity check without a camera
```

Recreate the environment if needed:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

### Version pins that matter

- `mediapipe==0.10.21` is pinned deliberately: 0.10.30+ and 1.0 removed the legacy `mp.solutions` API this script is built on (`mp.solutions.hands`). Do not upgrade mediapipe without porting to the new Tasks API.
- mediapipe 0.10.21 itself pins `numpy<2` and pulls in `opencv-contrib-python`; expect numpy 1.26.x / opencv 4.x in the venv even though newer versions exist.
- `requirements.txt` is authoritative.

Running the script requires camera permission for the terminal (System Settings > Privacy & Security > Camera) — it exits with a clear message otherwise. Camera access cannot be granted to sandboxed/background shells, so live testing must happen from the user's own terminal; for headless verification, stub `cv2.VideoCapture`/`imshow`/`waitKey` and run the file with `runpy.run_path(..., run_name="__main__")` — the returned globals dict exposes every function for direct component tests.

## Architecture

Everything is in `main.py`, organized top-to-bottom: config constants → palettes/LUT → styling helpers → kinematics (One Euro filter, `HandState`, `HandTracker`) → the two effect renderers → rift interface → setup + main loop. Key flow per frame:

1. **Capture**: 1280x720 via AVFoundation, forced to MJPG (raw YUY2 caps at 5–10fps at HD).
2. **Tracking**: mediapipe Hands (full model, `model_complexity=1`) runs on a 0.5-scaled `INTER_AREA` copy marked non-writeable (skips an internal copy in the legacy API).
3. **Kinematics** (`HandTracker.update`): per-hand One Euro filters over fingertip centroid, index tip, and spread — heavy smoothing at rest, near-raw passthrough on fast moves; the filter's smoothed derivative doubles as the velocity estimate (`vel`/`speed`/`direction` on `HandState`). Gesture open/fist uses a Schmitt trigger (`OPEN_AT`/`CLOSE_AT` + hold frames). State is keyed by handedness label, *not* list index — mediapipe reorders hands between frames; `assign_labels` also resolves duplicate-label frames by proximity to previous position. A `HAND_GRACE_FRAMES` window keeps state alive through 1–2 frame dropouts so overlays don't pop on re-lock.
4. **Effect renderers**: both hands open → `draw_slab` (perspective quad between index tips: rectify with `warpPerspective`, style flat, warp back). Otherwise → `draw_spotlight` per hand (circle at filtered centroid, radius from filtered spread, tighter for a fist). Both consume `HandState`s.
5. **Styling** (`style_panel`): top half thermal LUT (quantized contour bands), bottom half true AM halftone (rotated dot grid), soft seam. Ink/paper colors cycle through `RISO_PALETTES`.
6. **Trails** (`apply_trails`): lighten-blend of the decayed previous frame, uint8-only through a preallocated ghost buffer.
7. **Rift compose** (`update_rift_state` + `compose_rift`): the styled feed lands off-center on a dark 1600x920 canvas; three edge slices are punched out and redrawn displaced (dark seams), two dimmed echo slices extend past boundaries, chrome is segmented/asymmetric. Motion: layers parallax with smoothed hand focus, seams breathe with movement energy, state changes flash the palette-keyed keyline, idle (no hands >1.2s) partially heals the rifts and drifts on a slow Lissajous. All eases are framerate-independent (`1 - exp(-dt/tau)`). Static chrome renders once into `BG_PLATE`; per frame is one memcpy + slice blits + a few dozen cv2 primitives (~1ms).

### Things that bite

- Runtime keyboard controls mutate module-level config globals (`SIZE_MULT`, `DOT_CELL`, `TILT_ON`). Changing `DOT_CELL` must clear `_dist_cache` (the memoized halftone distance field) — see the key handler.
- `draw_soft_outline` runs its glow blur inside the shape's bounding box; its `draw_fn` lambdas take an `(x, y)` offset argument and must draw shifted by it.
- The slab's rectified panel is clamped to `FRAME_W`/`FRAME_H` — don't "restore" the old larger clamp; it styled pixels that could never be displayed.
- The window is created with `WINDOW_NORMAL` and resized to 1280x736; the composition buffer stays 1600x920 so halftone dots remain 1:1.
- Preallocated buffers (`_ghost_buf`, `RIFT_CANVAS`, `BG_PLATE`, `_NOISE_BANK`) assume `FRAME_W/H` and `CANVAS_W/H`; change those constants together.

Keyboard controls: `q` quit, `[`/`]` overlay size, `-`/`=` halftone dot size, `t` tilt toggle.
