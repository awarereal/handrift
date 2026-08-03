"""AR face mask system.

Five independent pieces, wired together by main.py and by nothing else:

    filters   speed-adaptive smoothing shared by everything below
    face      mediapipe FaceMesh -> a stable canonical->frame affine
    gesture   two-hand thumb+index pinch recognition
    scaling   the pinch span turned into a smoothed, clamped mask scale
    anim      time-driven phases: pulses, sweeps, glitch bursts, particles
    render    layered plate/emissive buffers, bloom, ROI compositing
    masks     the drawable masks themselves, behind a registry

Masks are authored in *canonical face space* -- eyes at (-1, 0) and (1, 0),
chin near (0, 3.4) -- and never see a pixel coordinate or a landmark. The
tracker hands them one 2x3 affine per frame, so a new mask is a new file in
masks/ and a `@register` decorator; the tracking, gesture and scaling code
does not change.
"""
