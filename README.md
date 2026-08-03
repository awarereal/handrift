# handrift

A live webcam AR filter. A cyberpunk holographic visor locks onto your face and
follows it; pinching both hands and moving them apart resizes it. The whole
thing sits inside a fractured "rift" interface: the feed is off-centre on a
dark canvas, slices are sheared out of it along visible seams, ghost echoes
hang past the edges, and the layers parallax with where you are and how fast
you move.

Everything happens in RAM. Nothing is written to disk — no recording, no
export, no frame dumps.

## The mask

Mediapipe FaceMesh drives a layered visor built out of armour plates, thermal
lenses, animated circuit traces, floating holographic segments, scan sweeps,
particles and bloom. It is deliberately asymmetric — heavy layered armour and a
full cheek plate on one side, a broken strut, a wireframe cage and a segmented
jaw bar on the other — because a mirrored mask reads as a prop rather than as
hardware bolted on.

The lenses are not a flat fill: they show the face underneath, run through the
same treatment the rest of this project is built on — thermal/IR contour bands
over the brow and eyes, a real AM halftone screen over the nose and jaw, in
riso ink/paper pairs that cycle over time.

If tracking drops for a frame or two the mask holds its pose; past that it
freezes and fades, and fades back in on re-acquisition. It never blinks out.

## Gestures

| Gesture | Effect |
| --- | --- |
| Pinch thumb + index on **both** hands, move hands apart | Grow the mask |
| ...and move them back together | Shrink it |
| Release either pinch | The size stays where you left it |

Scaling is relative: it latches the span between your two pinch points when
the gesture starts, so you can let go, move your hands anywhere, pinch again
and carry on from the size you already have. It is clamped to 0.55×–2.2×, and
hitting a limit re-latches there rather than winding up past it. The mask
scales about the centre of your face, so it stays centred as it grows.

`M` on the bottom-left readout shows the mask name, the live scale, whether
the face is `LOCK`ed or being `SEEK`ed, and a filled bar while a pinch is
driving the size. The rail carries a scale gauge with a tick at 1.0×.

## Requirements

macOS with a webcam, and **Python 3.12**. The version matters: `mediapipe` is
pinned to `0.10.21` because 0.10.30 and 1.0 removed the legacy `mp.solutions`
API this project is built on, and 0.10.21 has no wheel for 3.13+.

Grant camera access to whatever runs the script (System Settings → Privacy &
Security → Camera). Without it the program exits with a message saying so.

## Setup

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Run

```sh
.venv/bin/python main.py
.venv/bin/python main.py --camera 1          # a different capture device
.venv/bin/python main.py --no-mirror         # don't flip the feed horizontally
.venv/bin/python main.py --mask lattice      # start on a different mask
.venv/bin/python main.py --hand-stride 1     # lowest gesture latency, ~10fps slower
```

Needs a webcam and a display; it will not run headless.

## Controls

| Key | Action |
| --- | --- |
| `q`, `Esc` | quit |
| `space` | hold the current frame (the interface shows `HOLD`) |
| `p` | step to the next palette, crossfading rather than cutting |
| `m` | cycle to the next mask |
| `[` `]` | shrink / grow the mask by hand |
| `r` | reset the mask scale to 1.0× |
| `-` `=` | halftone dot size down / up |
| `t` | toggle the styled texture inside the plates (~4ms a frame) |

Closing the window from its title bar also quits. Live framerate is on the
left rail under the elapsed-time readout, measured from the unclamped frame
time so a stall actually shows.

## How it works

Per frame:

1. **Capture** 1280×720 over AVFoundation, forced to MJPG (raw YUY2 caps out
   around 5–10fps at HD).
2. **Detect** with mediapipe FaceMesh and Hands, both reading one half-res copy
   of the frame.
3. **Fit a pose.** Twelve rigid face landmarks — eye corners, nose bridge,
   nose, chin, temples, forehead, deliberately nothing that moves when you talk
   or blink — are fitted in a least-squares sense to a canonical face, giving
   one 2×3 affine per frame. Three points would be enough to define an affine,
   but each carries mediapipe's per-landmark noise straight into the mask;
   twelve averages it down. The affine gets roll, yaw, pitch and distance for
   free. Its six parameters then go through a One Euro filter — heavily damped
   at rest, nearly raw on a fast head turn.
4. **Read the gesture.** Thumb-to-index distance per hand, normalised by palm
   size so it survives moving toward the camera, through a Schmitt trigger with
   a frame hold. Both hands pinched → the span between the pinch points drives
   the scale, eased into place by a separate controller.
5. **Draw the mask** into an ROI cut from the extent the mask itself declares.
   Plates go into an occluding layer, neon into an additive one; the additive
   layer is blurred at two scales into a bloom that goes down *under* its own
   crisp core, which is the difference between light and a sticker.
6. **Trail** a lighten-blended, decayed copy of the previous frame.
7. **Compose** the rift: displaced slices, dimmed echoes, segmented chrome,
   telemetry. All easing is framerate-independent, so the motion feels the same
   whatever the frame rate.

### Architecture

`main.py` owns the camera, the frame loop, the styling engine and the rift
interface. Everything about the mask lives in `arface/`:

| Module | Job |
| --- | --- |
| `filters.py` | One Euro smoothing and framerate-independent easing |
| `face.py` | FaceMesh landmarks → a filtered canonical→frame affine, and the loss/fade behaviour |
| `gesture.py` | per-hand pinch recognition, and the two-hand span → a scale target |
| `scaling.py` | that target → a smooth, clamped mask scale |
| `anim.py` | every time-varying quantity a mask can read, plus the particle field |
| `render.py` | plate/emissive layers, bloom, ROI compositing |
| `masks/` | the drawable masks, behind a registry |

Masks are authored in **canonical face space** — eyes at (−1, 0) and (1, 0),
chin near (0, 3.4), one unit is half your inter-pupillary distance — and never
see a landmark, a pixel coordinate, a hand or a mediapipe result. They get one
affine and some animation phases. So a new mask is a new file in `arface/masks/`
and a `@register` decorator, with nothing upstream touched; `arface/masks/lattice.py`
is a 60-line wireframe mask that exists to prove it.

### Performance

Measured at 1280×720 on an M2, mask at 1.0×:

| Stage | ms |
| --- | --- |
| downscale + colour convert | 0.2 |
| mediapipe FaceMesh | 2.1 |
| mediapipe Hands | 17.0 |
| mask render (incl. texture and bloom) | 10.2 |
| trails | 0.8 |
| rift compose | 1.6 |

Hands are by far the most expensive thing here, and the 17ms is the *idle*
case: mediapipe re-runs its palm detector on every frame it fails to find a
hand, which is most of the time. So hand tracking runs every other frame by
default (`--hand-stride 2`) — the scale gesture is filtered and eased anyway,
so 30Hz of it is indistinguishable from 60, while the mask, which has to stay
welded to a moving head, still gets every frame. That is ~32fps → ~43fps.
Pressing `t` to drop the styled texture takes it to ~51fps.

The render path leans on lookup tables rather than per-pixel numpy — painting
the halftone through a single `cv2.LUT` instead of a boolean mask assignment is
worth about 20× on its own — and everything the mask does is confined to its
ROI, which at HD is about a fifth of the frame.

## Development

```sh
.venv/bin/python -m pytest tests/ -q     # no camera or display needed
.venv/bin/python -m ruff check .
.venv/bin/python -m py_compile main.py   # quick syntax check
```

The test suite stubs out capture, display and both mediapipe models, so it runs
the real frame loop against synthetic frames, scripted fake hand landmarks and
face landmarks generated by pushing the canonical anchors through a known
transform — which lets the pose tests assert that the tracker recovers exactly
the transform that made the frame. That covers the mask paths, the gesture, the
tracking-loss behaviour, the runtime controls, and exit and cleanup, without
any hardware.
