"""Face pose: the affine fit, its filtering, and what happens when tracking
drops. The loss behaviour is the part that shows on screen -- a mask that
blinks out on a single dropped mediapipe frame is unusable -- so it gets the
most tests here."""
import numpy as np
import pytest
from conftest import fake_face_landmarks

from arface import face as F

W, H = 1280, 720


def track(landmark_frames, dt=1 / 60):
    """Run a list of per-frame landmark lists through a fresh tracker."""
    tr = F.FaceTracker()
    now, poses = 0.0, []
    for lms in landmark_frames:
        now += dt
        poses.append(tr.update(lms, W, H, now, dt))
    return tr, poses


def settled(lms, frames=40):
    """A pose with the filters converged, for geometry assertions."""
    return track([lms] * frames)[1][-1]


def test_affine_recovers_the_transform_that_made_the_frame():
    """The whole design rests on this: canonical anchors pushed through a
    known similarity must come back as that similarity."""
    lms = fake_face_landmarks(cx=0.42, cy=0.38, scale=0.06, roll=0.0)
    pose = settled(lms)
    assert pose.scale == pytest.approx(0.06 * W, rel=1e-3)
    eye_mid = pose.to_frame([F.CANON["eye_mid"]])[0]
    assert eye_mid[0] == pytest.approx(0.42 * W, abs=1.0)
    assert eye_mid[1] == pytest.approx(0.38 * H, abs=1.0)


def test_roll_comes_back_as_roll():
    pose = settled(fake_face_landmarks(roll=0.35))
    assert pose.roll == pytest.approx(0.35, abs=1e-3)
    assert pose.scale == pytest.approx(0.055 * W, rel=1e-3)


def test_anchors_land_on_the_landmarks_they_name():
    """Masks build geometry out of named anchors, so the anchors have to map
    back onto the landmarks they were derived from."""
    lms = fake_face_landmarks(cx=0.5, cy=0.4, roll=0.2)
    pose = settled(lms)
    for idx, name in F.FIT_POINTS:
        want = np.array([lms[idx].x * W, lms[idx].y * H])
        got = pose.to_frame([F.CANON[name]])[0]
        assert np.allclose(got, want, atol=1.0), name


def test_scaling_keeps_the_face_centred():
    """'Perfectly centred while resizing': the scale pivot must not drift."""
    pose = settled(fake_face_landmarks())
    centre = pose.to_frame([F.CANON_CENTER])[0]
    for scale in (0.55, 1.0, 1.7, 2.2):
        assert np.allclose(pose.to_frame([F.CANON_CENTER], scale)[0], centre, atol=1e-3)


def test_scaling_grows_the_mask_about_that_centre():
    pose = settled(fake_face_landmarks())
    pts = [F.CANON["chin"], F.CANON["forehead"], F.CANON["side_a"]]
    centre = pose.to_frame([F.CANON_CENTER])[0]
    near = np.linalg.norm(pose.to_frame(pts, 1.0) - centre, axis=1)
    far = np.linalg.norm(pose.to_frame(pts, 2.0) - centre, axis=1)
    assert np.allclose(far, near * 2.0, rtol=1e-4)


def test_filtering_damps_landmark_jitter():
    """One Euro over the affine parameters, not the landmarks: noise on twelve
    correspondences has to come out smaller than it went in."""
    frames = [fake_face_landmarks(jitter=2.5, seed=i) for i in range(120)]
    _, poses = track(frames)
    centres = np.array([p.to_frame([F.CANON_CENTER])[0] for p in poses[40:]])
    raw = np.array([[frames[i][F.NOSE_TIP].x * W, frames[i][F.NOSE_TIP].y * H]
                    for i in range(40, 120)])
    assert centres.std(axis=0).mean() < raw.std(axis=0).mean() * 0.5


def test_a_short_dropout_holds_the_pose_instead_of_fading():
    """mediapipe drops the odd frame with a face sitting still in view."""
    lms = fake_face_landmarks()
    tr, _ = track([lms] * 30)
    held = tr.update(lms, W, H, 1.0, 1 / 60)
    now = 1.0
    for _ in range(F.FACE_GRACE_FRAMES):
        now += 1 / 60
        pose = tr.update(None, W, H, now, 1 / 60)
        assert pose is not None
        assert pose.alpha == pytest.approx(held.alpha)
        assert pose.tracked is False
        assert np.array_equal(pose.affine, held.affine)


def test_a_long_loss_fades_and_then_drops():
    tr, _ = track([fake_face_landmarks()] * 30)
    now, alphas = 1.0, []
    for _ in range(200):
        now += 1 / 60
        pose = tr.update(None, W, H, now, 1 / 60)
        if pose is None:
            break
        alphas.append(pose.alpha)
    else:
        pytest.fail("the pose never dropped")
    tail = alphas[F.FACE_GRACE_FRAMES:]
    assert all(b <= a + 1e-6 for a, b in zip(tail, tail[1:], strict=False))
    assert alphas[-1] < 0.1


def test_reacquiring_seeds_rather_than_sweeping():
    """Coming back from a full loss must put the mask on the face, not fly it
    in from where the face used to be."""
    tr, _ = track([fake_face_landmarks(cx=0.25)] * 30)
    now = 1.0
    while tr.update(None, W, H, now, 1 / 60) is not None:
        now += 1 / 60
    now += 1 / 60
    pose = tr.update(fake_face_landmarks(cx=0.75), W, H, now, 1 / 60)
    assert pose.to_frame([F.CANON["eye_mid"]])[0][0] == pytest.approx(0.75 * W, abs=1.0)


def test_the_mask_fades_back_in_rather_than_popping():
    tr, _ = track([fake_face_landmarks()] * 30)
    now = 1.0
    while tr.update(None, W, H, now, 1 / 60) is not None:
        now += 1 / 60
    alphas = []
    for _ in range(6):
        now += 1 / 60
        alphas.append(tr.update(fake_face_landmarks(), W, H, now, 1 / 60).alpha)
    assert alphas[0] < 0.5
    assert alphas[-1] > alphas[0]


def test_no_face_at_all_gives_no_pose():
    tr = F.FaceTracker()
    assert tr.update(None, W, H, 0.1, 1 / 60) is None


def test_a_truncated_landmark_list_is_treated_as_no_face():
    """A short list would index out of the fit set; better to read as absent
    than to raise inside the frame loop."""
    tr = F.FaceTracker()
    assert tr.update(fake_face_landmarks()[:100], W, H, 0.1, 1 / 60) is None


def test_yaw_is_signed_by_which_way_the_head_turned():
    """The affine cannot carry the sign -- a turned head just shortens a basis
    vector -- so it comes from landmark asymmetry, and the sign has to be
    right or the floating segments parallax the wrong way.

    Positive means turned toward image right: the nose has swung toward the
    larger-x eye.
    """
    from conftest import _Landmark

    lms = fake_face_landmarks()
    assert _hint_yaw(lms) == pytest.approx(0.0, abs=1e-3)
    turned = list(lms)
    nose = turned[F.NOSE_TIP]
    turned[F.NOSE_TIP] = _Landmark(nose.x + 0.03, nose.y)
    assert _hint_yaw(turned) > 0.1
    turned[F.NOSE_TIP] = _Landmark(nose.x - 0.03, nose.y)
    assert _hint_yaw(turned) < -0.1


def test_pitch_is_signed_by_the_nose_riding_up_or_down_the_face():
    from conftest import _Landmark

    lms = fake_face_landmarks()
    assert _hint_pitch(lms) == pytest.approx(0.0, abs=1e-3)
    tipped = list(lms)
    nose = tipped[F.NOSE_TIP]
    tipped[F.NOSE_TIP] = _Landmark(nose.x, nose.y + 0.04)
    assert _hint_pitch(tipped) > 0.1
    tipped[F.NOSE_TIP] = _Landmark(nose.x, nose.y - 0.04)
    assert _hint_pitch(tipped) < -0.1


def _hint_pitch(lms):
    return F._pose_hints(F.landmark_array(lms, W, H))[1]


def _hint_yaw(lms):
    return F._pose_hints(F.landmark_array(lms, W, H))[0]


def test_solve_affine_is_least_squares_not_three_point():
    """With one landmark corrupted, an exact three-point fit would follow it
    all the way; a least-squares fit over twelve spreads the error out. The
    chin still moves a fair way -- it sits at the end of the longest lever on
    the face -- but the rest of the mask barely notices."""
    lms = fake_face_landmarks()
    pts = F.landmark_array(lms, W, H)
    clean = F.solve_affine(pts[F._FIT_IDS])
    bad = np.array([60.0, 60.0])
    pts[F.CHIN] += bad
    dirty = F.solve_affine(pts[F._FIT_IDS])

    def moved(name):
        return float(np.linalg.norm(F.apply_affine(dirty, [F.CANON[name]])[0]
                                    - F.apply_affine(clean, [F.CANON[name]])[0]))

    assert 0.0 < moved("chin") < 0.6 * np.linalg.norm(bad)
    assert moved("eye_mid") < 0.2 * np.linalg.norm(bad)
