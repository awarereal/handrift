# handrift

A live webcam art filter driven by your hands. Hand tracking places thermal and
halftone treatments over the video, and the whole thing sits inside a fractured
"rift" interface: the feed is off-centre on a dark canvas, slices are sheared
out of it along visible seams, ghost echoes hang past the edges, and the layers
parallax with where your hands are and how fast they move.

Everything happens in RAM. Nothing is written to disk — no recording, no
export, no frame dumps.

## Gestures

| Hands | Effect |
| --- | --- |
| Two open hands | **Slab** — a perspective-warped plane stretched between your index fingertips |
| One hand, or a fist | **Spotlight** — a soft circle on your fingertips, scaling with finger spread and tightening when you curl |
| None | Plain feed; the interface drifts and the rifts partially heal |

Inside any treated region the top half is a thermal/IR ramp quantised into hard
contour bands, and the bottom half is a true AM halftone — a rotated dot screen
in riso ink/paper pairs that cycle over time — with a soft seam between them.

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
.venv/bin/python main.py --camera 1     # a different capture device
.venv/bin/python main.py --no-mirror    # don't flip the feed horizontally
```

Needs a webcam and a display; it will not run headless.

## Controls

| Key | Action |
| --- | --- |
| `q`, `Esc` | quit |
| `space` | hold the current frame (the interface shows `HOLD`) |
| `p` | step to the next palette, crossfading rather than cutting |
| `[` `]` | shrink / grow the hand overlay |
| `-` `=` | halftone dot size down / up |
| `t` | toggle the slab's perspective tilt |

Closing the window from its title bar also quits. Live framerate is on the
left rail under the elapsed-time readout, measured from the unclamped frame
time so a stall actually shows.

## How it works

One file, `main.py`, laid out top to bottom: config → palettes and lookup
tables → styling helpers → kinematics → the two effect renderers → the rift
interface → setup and the frame loop. Per frame:

1. **Capture** 1280×720 over AVFoundation, forced to MJPG (raw YUY2 caps out
   around 5–10fps at HD).
2. **Track** with mediapipe Hands on a half-resolution copy.
3. **Filter** each hand through a One Euro filter — heavy smoothing at rest,
   near-raw passthrough on fast moves — whose smoothed derivative doubles as
   the velocity estimate. State is keyed by handedness label rather than list
   index, because mediapipe reorders hands between frames, and a short grace
   window rides out one- or two-frame dropouts so the overlay doesn't pop.
   Open/fist uses a Schmitt trigger with a frame hold so hovering at the
   threshold can't make the design strobe.
4. **Style** the affected region: thermal on top, halftone below, soft seam.
5. **Trail** a lighten-blended, decayed copy of the previous frame.
6. **Compose** the rift: displaced slices, dimmed echoes, segmented chrome,
   telemetry. All easing is framerate-independent, so the motion feels the same
   whatever the frame rate.

The render path leans on lookup tables rather than per-pixel numpy — painting
the halftone through a single `cv2.LUT` instead of a boolean mask assignment is
worth about 20× on its own — which keeps the two-hand case inside a 30fps
budget.

## Development

```sh
.venv/bin/python -m pytest tests/ -q     # no camera or display needed
.venv/bin/python -m ruff check .
.venv/bin/python -m py_compile main.py   # quick syntax check
```

The test suite stubs out capture, display and mediapipe, so it runs the real
frame loop against synthetic frames and scripted fake landmarks. That covers
the effect paths, the runtime controls, and the exit and cleanup behaviour
without any hardware.
