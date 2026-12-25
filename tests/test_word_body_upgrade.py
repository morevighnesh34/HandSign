"""Automated tests for full hand, face, and upper-body Word Mode recognition."""

import json
import logging
from itertools import count
from math import hypot
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import cv2
import numpy as np
import pytest

from hand_tracking.body import BodyReference, UpperBodyLandmarks
from hand_tracking.face import FaceAnchors, FaceLandmarks
from hand_tracking.holistic import MAX_ANCHOR_HOLD_MS, AnchorStabilizer
from hand_tracking.landmarks import HandObservation, Landmark, TrackedHand
from hand_tracking.visualization import draw_holistic_overlay
from recognition import live_recognition as live
from recognition.word_body_features import (
    BODY_FEATURE_NAMES, BODY_V2_FEATURES, FACE_FEATURE_NAMES, FACE_V2_FEATURES, FACE_V3_FEATURES,
    HAND_ACTIVE_V2_FEATURES, HAND_ACTIVE_V3_FEATURES, HAND_ACTIVE_V4_FEATURES, HAND_FEATURE_NAMES,
    HAND_PAIR_V2_FEATURES, BodyAwareFeatures, extract_body_aware_features,
)
from recognition.word_body_model import (
    BODY_AWARE_WORD_PROFILE, DEFAULT_BODY_V2_MODEL, DEFAULT_BODY_V3_MODEL, DEFAULT_BODY_V5_MODEL,
    DEFAULT_BODY_V6_MODEL, DEFAULT_BODY_V7_MODEL, DEFAULT_BODY_V8_MODEL, DEFAULT_BODY_WORD_MODEL, HAND_ACTIVE_FEATURES, HAND_PAIR_FEATURES,
    BodyAwareWordModel, BodyWordDecision, ChannelExpert, default_body_word_model,
)
from recognition.word_recognition import DEFAULT_WORD_MODEL, WordModel, WordSegmenter, trim_active_word_bounds


def _make_hand(
    palm_xy: tuple[float, float],
    *,
    handedness: str = "Right",
    track_id: int = 1,
    palm_size: float = 0.08,
    openness: float = 1.85,
    roll_sign: float = 1.0,
) -> TrackedHand:
    px, py = palm_xy
    wrist = (px, py + palm_size * 0.55)
    pts = [wrist] * 21
    pts[0] = wrist
    for idx, x_off in ((1, -0.30), (2, -0.45), (5, -0.25), (9, 0.0), (13, 0.25), (17, 0.45)):
        pts[idx] = (px + roll_sign * x_off * palm_size, py + 0.15 * palm_size)
    # Place PIP / DIP / tip proportionally to openness (closed fist ~0.9 vs flat open palm ~2.1).
    spread = max(0.25, openness - 0.55)
    for finger, base_x in enumerate((-0.35, -0.20, 0.0, 0.22, 0.40)):
        base = 1 + finger * 4
        for step in range(4):
            pts[base + step] = (
                px + roll_sign * base_x * palm_size * (1.0 + 0.25 * step),
                py - spread * palm_size * (0.2 + 0.22 * step),
            )
    lms = tuple(Landmark(idx, float(x), float(y), 0.0) for idx, (x, y) in enumerate(pts))
    return TrackedHand(track_id=track_id, observation=HandObservation(lms, handedness, 0.96))


def _make_face(cx: float = 0.50, cy: float = 0.26, eye_span: float = 0.08) -> FaceLandmarks:
    eye_a = (cx - eye_span * 0.5, cy - eye_span * 0.15)
    eye_b = (cx + eye_span * 0.5, cy - eye_span * 0.15)
    nose = (cx, cy + eye_span * 0.25)
    mouth = (cx, cy + eye_span * 0.68)
    chin = (cx, cy + eye_span * 1.15)
    return FaceLandmarks(
        anchors=FaceAnchors(eye_a, eye_b, nose, mouth, chin),
        mouth_left=(cx - eye_span * 0.28, mouth[1]),
        mouth_right=(cx + eye_span * 0.28, mouth[1]),
        forehead=(cx, cy - eye_span * 0.65),
        left_cheek=(cx - eye_span * 0.85, nose[1]),
        right_cheek=(cx + eye_span * 0.85, nose[1]),
        contour=(eye_a, nose, chin, eye_b),
    )


def _make_body(
    cx: float = 0.50,
    sh_y: float = 0.48,
    sh_span: float = 0.28,
    *,
    aspect: float = 0.75,
    with_elbows: bool = True,
    with_hips: bool = False,
) -> UpperBodyLandmarks:
    l_sh = (cx + sh_span * 0.5, sh_y)
    r_sh = (cx - sh_span * 0.5, sh_y)
    mid = (cx, sh_y)
    dx, dy = r_sh[0] - l_sh[0], aspect * (r_sh[1] - l_sh[1])
    span = hypot(dx, dy)
    origin = (cx, aspect * sh_y)
    across = (-dx / span, -dy / span)
    chest_y_torso = 0.50
    chest_source = "estimated_from_shoulders"
    l_hip = r_hip = hip_mid = None
    if with_hips:
        hip_y = sh_y + 1.50 * span / aspect
        l_hip = (cx + sh_span * 0.35, hip_y)
        r_hip = (cx - sh_span * 0.35, hip_y)
        hip_mid = (cx, hip_y)
        chest_y_torso = 0.50
        chest_source = "hips_and_shoulders"
    ref = BodyReference(origin, across, span, (0.0, chest_y_torso))
    chest = ref.unproject((0.0, chest_y_torso), aspect)
    return UpperBodyLandmarks(
        left_shoulder=l_sh,
        right_shoulder=r_sh,
        shoulder_midpoint=mid,
        left_elbow=(cx + sh_span * 0.65, sh_y + 0.22) if with_elbows else None,
        right_elbow=(cx - sh_span * 0.65, sh_y + 0.22) if with_elbows else None,
        left_wrist=None,
        right_wrist=None,
        left_hip=l_hip,
        right_hip=r_hip,
        hip_midpoint=hip_mid,
        chest=chest,
        chest_source=chest_source,
        reference=ref,
        shoulder_confidence=0.92,
        elbows_available=with_elbows,
    )


def _mirror_face(face: FaceLandmarks) -> FaceLandmarks:
    def mx(pt):
        return (1.0 - pt[0], pt[1])

    return FaceLandmarks(
        anchors=FaceAnchors(mx(face.eye_b), mx(face.eye_a), mx(face.nose), mx(face.mouth), mx(face.chin)),
        mouth_left=mx(face.mouth_right),
        mouth_right=mx(face.mouth_left),
        forehead=mx(face.forehead),
        left_cheek=mx(face.right_cheek),
        right_cheek=mx(face.left_cheek),
        contour=tuple(mx(p) for p in face.contour),
    )


def _mirror_body(body: UpperBodyLandmarks, aspect: float) -> UpperBodyLandmarks:
    def mx(pt):
        return (1.0 - pt[0], pt[1]) if pt is not None else None

    l_sh = mx(body.right_shoulder)
    r_sh = mx(body.left_shoulder)
    mid = ((l_sh[0] + r_sh[0]) / 2, (l_sh[1] + r_sh[1]) / 2)
    dx, dy = r_sh[0] - l_sh[0], aspect * (r_sh[1] - l_sh[1])
    span = hypot(dx, dy)
    sign = 1 if dx > 0 else -1
    across = (sign * dx / span, sign * dy / span)
    chest_torso = (-body.reference.chest[0], body.reference.chest[1]) if body.reference.chest else None
    ref = BodyReference((mid[0], aspect * mid[1]), across, span, chest_torso)
    return UpperBodyLandmarks(
        left_shoulder=l_sh,
        right_shoulder=r_sh,
        shoulder_midpoint=mid,
        left_elbow=mx(body.right_elbow),
        right_elbow=mx(body.left_elbow),
        left_wrist=mx(body.right_wrist),
        right_wrist=mx(body.left_wrist),
        left_hip=mx(body.right_hip),
        right_hip=mx(body.left_hip),
        hip_midpoint=mx(body.hip_midpoint),
        chest=mx(body.chest),
        chest_source=body.chest_source,
        reference=ref,
        shoulder_confidence=body.shoulder_confidence,
        elbows_available=body.elbows_available,
    )


def _mirror_hand(hand: TrackedHand) -> TrackedHand:
    mirrored = tuple(Landmark(p.id, 1.0 - p.x, p.y, p.z) for p in hand.observation.landmarks)
    swapped = "Left" if hand.observation.handedness == "Right" else "Right"
    return TrackedHand(
        track_id=hand.track_id,
        observation=HandObservation(mirrored, swapped, hand.observation.handedness_confidence),
    )


def _make_sign_sequence(word: str, *, idle_second_hand: bool = False):
    face = _make_face()
    body = _make_body()
    frames = []
    for idx in range(30):
        t = idx * 40
        p = idx / 29.0
        if word == "THANK YOU":
            hand_pos = (0.50, 0.34 + 0.08 * p)
            h1 = _make_hand(hand_pos, openness=1.95)
            hands = (h1, _make_hand((0.68, 0.90), handedness="Left", track_id=2, openness=1.1)) if idle_second_hand else (h1,)
        elif word == "SORRY":
            angle = p * 2.0 * np.pi
            hand_pos = (0.50 + 0.04 * np.cos(angle), 0.67 + 0.03 * np.sin(angle))
            hands = (_make_hand(hand_pos, openness=0.92),)
        elif word == "HELLO":
            hand_pos = (0.34 + 0.06 * np.sin(p * 3.0 * np.pi), 0.25)
            hands = (_make_hand(hand_pos, openness=1.88),)
        elif word == "HELP":
            lift = 0.09 * p
            top_fist = _make_hand((0.50, 0.62 - lift), handedness="Right", track_id=1, openness=0.95)
            base_palm = _make_hand((0.50, 0.72 - lift), handedness="Left", track_id=2, openness=2.15)
            hands = (top_fist, base_palm)
        else:
            raise ValueError(word)
        frames.append((t, hands, face, body, True))
    return frames


def test_scale_normalization_and_mirror_invariance():
    frames = _make_sign_sequence("THANK YOU")
    base = extract_body_aware_features(frames, aspect=0.75)
    assert base is not None
    assert base.face_vector is not None and base.body_vector is not None

    # Mirror image left-right: X -> 1 - X with swapped left/right annotations.
    mirrored_frames = [
        (t, tuple(_mirror_hand(h) for h in hands), _mirror_face(face), _mirror_body(body, 0.75), v)
        for t, hands, face, body, v in frames
    ]
    mirrored = extract_body_aware_features(mirrored_frames, aspect=0.75)
    assert mirrored is not None and mirrored.face_vector is not None and mirrored.body_vector is not None
    assert np.allclose(base.hand_vector, mirrored.hand_vector, atol=1e-3)
    assert np.allclose(base.face_vector, mirrored.face_vector, atol=1e-3)
    assert np.allclose(base.body_vector, mirrored.body_vector, atol=1e-3)

    # Shift + scale camera zoom to test body-scale normalization stability.
    def scale_pt(pt, scale=0.72, ox=0.14, oy=0.09):
        return (ox + scale * pt[0], oy + scale * pt[1])

    scaled_frames = []
    for t, hands, face, body, v in frames:
        sh = tuple(
            TrackedHand(
                h.track_id,
                HandObservation(
                    tuple(Landmark(p.id, scale_pt((p.x, p.y))[0], scale_pt((p.x, p.y))[1], p.z)
                          for p in h.observation.landmarks),
                    h.observation.handedness, h.observation.handedness_confidence,
                ),
            )
            for h in hands
        )
        sf = FaceLandmarks(
            anchors=FaceAnchors(scale_pt(face.eye_a), scale_pt(face.eye_b), scale_pt(face.nose),
                                scale_pt(face.mouth), scale_pt(face.chin)),
            mouth_left=scale_pt(face.mouth_left),
            mouth_right=scale_pt(face.mouth_right),
            forehead=scale_pt(face.forehead),
            left_cheek=scale_pt(face.left_cheek),
            right_cheek=scale_pt(face.right_cheek),
            contour=(),
        )
        sb = _make_body(
            cx=scale_pt((0.50, 0.48))[0], sh_y=scale_pt((0.50, 0.48))[1],
            sh_span=0.28 * 0.72, aspect=0.75,
        )
        scaled_frames.append((t, sh, sf, sb, v))
    scaled = extract_body_aware_features(scaled_frames, aspect=0.75)
    assert scaled is not None and scaled.face_vector is not None and scaled.body_vector is not None
    assert np.allclose(base.face_vector[:16], scaled.face_vector[:16], atol=0.08)
    assert np.allclose(base.body_vector[:16], scaled.body_vector[:16], atol=0.08)


def test_missing_landmarks_brief_recovery_and_pose_estimation_safety():
    # Pose estimation without hips/elbows uses CHEST_SHOULDER_OFFSET cleanly.
    mesh = [SimpleNamespace(x=0.0, y=0.0, visibility=0.0, presence=0.0) for _ in range(13)]
    mesh[11] = SimpleNamespace(x=0.64, y=0.45, visibility=0.95, presence=0.95)
    mesh[12] = SimpleNamespace(x=0.36, y=0.45, visibility=0.95, presence=0.95)
    upper = UpperBodyLandmarks.from_mesh(mesh, aspect=0.75)
    assert upper is not None
    assert upper.chest_source == "estimated_from_shoulders"
    assert not upper.elbows_available
    assert upper.chest[1] > upper.shoulder_midpoint[1]

    # Missing face & pose frames must remain finite without crashes.
    frames = [(t, hands, None, None, valid) for t, hands, _, _, valid in _make_sign_sequence("HELLO")]
    feat = extract_body_aware_features(frames, aspect=0.75)
    assert feat is not None
    assert np.isfinite(feat.hand_vector).all()
    assert feat.face_vector is None and feat.body_vector is None

    # AnchorStabilizer recovers brief drops (<= MAX_ANCHOR_HOLD_MS) and clears on longer/ambiguous frames.
    stabilizer = AnchorStabilizer()
    face = _make_face()
    assert stabilizer.stabilize_face(face, "detected", 100, (480, 640, 3), valid=True) == (face, "detected", False)
    held_face, f_status, f_held = stabilizer.stabilize_face(None, "no_face", 100 + MAX_ANCHOR_HOLD_MS - 50, (480, 640, 3), valid=True)
    assert held_face == face and f_status == "held_brief_gap" and f_held
    expired_face, f_status2, f_held2 = stabilizer.stabilize_face(None, "no_face", 100 + MAX_ANCHOR_HOLD_MS + 50, (480, 640, 3), valid=True)
    assert expired_face is None and f_status2 == "no_face" and not f_held2

    assert stabilizer.stabilize_body(upper, "shoulders_and_estimated_chest", 100, (480, 640, 3), valid=True)[0] == upper
    assert stabilizer.stabilize_body(None, "multiple_people", 140, (480, 640, 3), valid=True) == (None, "multiple_people", False)


def test_word_geometry_dwell_and_two_hand_gating_distinguish_signs():
    ty = extract_body_aware_features(_make_sign_sequence("THANK YOU"), aspect=0.75)
    ty_idle = extract_body_aware_features(_make_sign_sequence("THANK YOU", idle_second_hand=True), aspect=0.75)
    sr = extract_body_aware_features(_make_sign_sequence("SORRY"), aspect=0.75)
    hl = extract_body_aware_features(_make_sign_sequence("HELLO"), aspect=0.75)
    hp = extract_body_aware_features(_make_sign_sequence("HELP"), aspect=0.75)
    assert all(x is not None for x in (ty, ty_idle, sr, hl, hp))

    f_idx = {name: i for i, name in enumerate(FACE_FEATURE_NAMES)}
    b_idx = {name: i for i, name in enumerate(BODY_FEATURE_NAMES)}
    h_idx = {name: i for i, name in enumerate(HAND_FEATURE_NAMES)}

    # Idle motionless second hand below waist must NOT count as active 2-hand sign.
    assert ty_idle.active_hand_count == 1
    assert hp.active_hand_count == 2

    # THANK YOU sits closest to chin/mouth; HELLO sits highest above shoulders; SORRY sits directly on chest;
    # HELP shows 2 active hands stacked with open vs closed hand gap.
    assert ty.face_vector[f_idx["dwell_near_chin_mouth"]] > sr.face_vector[f_idx["dwell_near_chin_mouth"]]
    assert hl.body_vector[b_idx["dwell_above_shoulders"]] > sr.body_vector[b_idx["dwell_above_shoulders"]]
    assert sr.body_vector[b_idx["palm_chest_dist_p10"]] < hl.body_vector[b_idx["palm_chest_dist_p10"]]
    assert sr.body_vector[b_idx["dwell_near_chest"]] > ty.body_vector[b_idx["dwell_near_chest"]]
    assert hp.hand_vector[h_idx["two_open_gap"]] > 0.50


def test_body_end_pose_hold_completes_two_hand_sign_despite_entry_motion_and_flicker():
    seg = WordSegmenter(profile=BODY_AWARE_WORD_PROFILE, end_hold=True)
    aspect = 0.75
    completed = []
    for step in range(36):
        t = step * 40
        # Move rapidly during first 14 frames, drop secondary hand briefly at frame 10, then hold steady 14..35.
        lift = 0.14 * min(1.0, step / 13.0)
        h1 = _make_hand((0.50, 0.68 - lift), handedness="Right", track_id=1, openness=1.0)
        h2 = _make_hand((0.50, 0.78 - lift), handedness="Left", track_id=2 if step < 10 else 5, openness=2.1)
        hands = (h1,) if step == 10 else (h1, h2)
        clip = seg.update(t, hands, aspect=aspect, valid=True)
        if clip is not None:
            completed.append((seg.boundary, clip))
            seg.confirm_end_hold()
    assert completed and completed[0][0] == "held_after_motion"


def _dummy_body_model(*, label: str = "THANK YOU", reject_reason: str | None = None) -> BodyAwareWordModel:
    n_ha = len(HAND_ACTIVE_FEATURES)
    classes = ("HELLO", "THANK YOU", "HELP", "SORRY", "OTHER")
    coef = np.zeros((len(classes), n_ha), dtype=float)
    intercept = np.full(len(classes), -4.0, dtype=float)
    target_idx = classes.index("OTHER" if reject_reason == "word_control_match" else label)
    intercept[target_idx] = 4.0
    protos = {w: np.zeros((1, n_ha), dtype=float) for w in ("HELLO", "THANK YOU", "HELP", "SORRY")}
    if reject_reason == "word_unknown":
        protos = {w: np.full((1, n_ha), 8.0, dtype=float) for w in ("HELLO", "THANK YOU", "HELP", "SORRY")}
    expert = ChannelExpert(
        name="hands",
        feature_names=HAND_ACTIVE_FEATURES,
        classes=classes,
        mean=np.zeros(n_ha, dtype=float),
        scale=np.ones(n_ha, dtype=float),
        coef=coef,
        intercept=intercept,
        prototypes=protos,
        weight=1.0,
    )
    return BodyAwareWordModel(
        labels=("HELLO", "THANK YOU", "HELP", "SORRY"),
        hand_active_expert=expert,
        hand_pair_expert=None,
        face_expert=None,
        body_expert=None,
        min_confidence={w: 0.55 for w in ("HELLO", "THANK YOU", "HELP", "SORRY")},
        max_ood={w: 2.2 for w in ("HELLO", "THANK YOU", "HELP", "SORRY")},
        word_margin=0.05 if reject_reason != "word_ambiguous" else 0.99,
        other_margin=0.05,
        min_duration_ms=200,
        min_excursion_palm=0.0,
    )


def test_holistic_overlay_visualization_and_live_toggle_preserve_tracking(tmp_path, monkeypatch, caplog):
    # Overlay renders distinguishable hand + face + upper-body + hand-body links safely.
    canvas = np.zeros((120, 160, 3), dtype=np.uint8)
    face = _make_face()
    body = _make_body()
    hands = (_make_hand((0.45, 0.36)),)
    draw_holistic_overlay(canvas, hands=hands, face=face, upper_body=body, show_links=True)
    assert canvas.sum() > 0

    model = _dummy_body_model(label="THANK YOU")
    monkeypatch.setattr(live.WordModel, "load", lambda _: model)

    face_tracker = MagicMock()
    face_tracker.__enter__.return_value = face_tracker
    face_tracker.status = "detected"
    face_tracker.observe_landmarks.return_value = face

    body_tracker = MagicMock()
    body_tracker.__enter__.return_value = body_tracker
    body_tracker.status = "shoulders_and_estimated_chest"
    body_tracker.observe.return_value = body

    seq = _make_sign_sequence("THANK YOU")
    release_frames = [(1300 + i * 50, ()) for i in range(14)]
    all_hands = [row[1] for row in seq] + [h for _, h in release_frames]

    camera, detector = MagicMock(), MagicMock()
    camera.__enter__.return_value = camera
    camera.read.side_effect = [np.zeros((120, 160, 3), dtype=np.uint8) for _ in all_hands]
    detector.__enter__.return_value = detector
    detector.detect.side_effect = all_hands

    face_file = tmp_path / "face.task"
    pose_file = tmp_path / "pose.task"
    face_file.write_bytes(b"f")
    pose_file.write_bytes(b"p")
    monkeypatch.setattr(live, "Webcam", Mock(return_value=camera))
    monkeypatch.setattr(live, "HandDetector", Mock(return_value=detector))
    monkeypatch.setattr(live, "FaceTracker", Mock(return_value=face_tracker))
    monkeypatch.setattr(live, "UpperBodyTracker", Mock(return_value=body_tracker))
    monkeypatch.setattr(live, "FACE_MODEL", face_file)
    monkeypatch.setattr(live, "POSE_MODEL", pose_file)
    monkeypatch.setattr(live, "file_digest", lambda p: live.FACE_MODEL_SHA256 if p == face_file else live.POSE_SHA256)
    monkeypatch.setattr(live, "monotonic_ns", lambda ticks=count(step=50_000_000): next(ticks))

    from threading import Event
    stop, overlay_visible = Event(), Event()
    overlay_visible.clear()  # Start hidden; enable on frame 10 to prove live toggling without restarting tracking.
    updates = []

    def publish(upd):
        updates.append(upd)
        if len(updates) == 10:
            overlay_visible.set()
        if len(updates) == len(all_hands):
            stop.set()

    caplog.set_level(logging.INFO, logger=live.__name__)
    live.run_live_camera(
        live.LiveCameraSettings(
            mode=live.LiveMode.WORD, diagnostics=True, show_landmarks=False, overlay_visible=overlay_visible,
        ),
        stop, publish,
    )

    assert face_tracker.observe_landmarks.call_count == len(all_hands)
    assert body_tracker.observe.call_count == len(all_hands)
    assert all(int(upd.image.sum()) == 0 for upd in updates[:10] if upd.image is not None)
    assert any(int(upd.image.sum()) > 0 for upd in updates[10:] if upd.image is not None)
    assert [e.label for u in updates for e in u.accepted_events] == ["THANK YOU"]
    assert updates[-1].body_aware_active is True
    diag = updates[-1].word_diagnostics
    assert diag is not None and diag["anchors"]["chin"] and diag["anchors"]["chest"]
    assert "hand_ms" in diag["stage_ms"] and "face_ms" in diag["stage_ms"] and "pose_ms" in diag["stage_ms"]
    assert any(r.message.startswith("live_word ") for r in caplog.records)


def test_degraded_tracking_reports_non_body_aware_status_honestly(tmp_path, monkeypatch):
    model = _dummy_body_model(label="HELLO")
    monkeypatch.setattr(live.WordModel, "load", lambda _: model)

    face_tracker = MagicMock()
    face_tracker.__enter__.return_value = face_tracker
    face_tracker.status = "detected"
    face_tracker.observe_landmarks.return_value = _make_face()

    camera, detector = MagicMock(), MagicMock()
    camera.__enter__.return_value = camera
    camera.read.return_value = np.zeros((120, 160, 3), dtype=np.uint8)
    detector.__enter__.return_value = detector
    detector.detect.return_value = (_make_hand((0.4, 0.25)),)

    face_file = tmp_path / "face.task"
    pose_file = tmp_path / "pose.task"
    face_file.write_bytes(b"f")
    pose_file.write_bytes(b"p")
    monkeypatch.setattr(live, "Webcam", Mock(return_value=camera))
    monkeypatch.setattr(live, "HandDetector", Mock(return_value=detector))
    monkeypatch.setattr(live, "FaceTracker", Mock(return_value=face_tracker))
    monkeypatch.setattr(live, "UpperBodyTracker", Mock(side_effect=RuntimeError("pose model failed")))
    monkeypatch.setattr(live, "FACE_MODEL", face_file)
    monkeypatch.setattr(live, "POSE_MODEL", pose_file)
    monkeypatch.setattr(live, "file_digest", lambda p: live.FACE_MODEL_SHA256 if p == face_file else live.POSE_SHA256)

    from threading import Event
    stop, updates = Event(), []
    live.run_live_camera(live.LiveCameraSettings(mode=live.LiveMode.WORD), stop, lambda u: (updates.append(u), stop.set()))

    assert updates[0].body_aware_active is False
    assert updates[0].model_warning and "degraded" in updates[0].model_warning.lower()
    assert updates[0].word_diagnostics["pose_status"] == "unavailable"


def test_published_body_aware_artifact_round_trip_and_heldout_metrics():
    if not (DEFAULT_BODY_WORD_MODEL / "model.json").is_file():
        pytest.skip("Fitted body-aware Word Mode artifact is optional.")
    loaded = WordModel.load(DEFAULT_BODY_WORD_MODEL)
    assert isinstance(loaded, BodyAwareWordModel)
    reloaded = BodyAwareWordModel.from_document(json.loads(json.dumps(loaded.document())))
    assert reloaded.labels == ("HELLO", "THANK YOU", "HELP", "SORRY")
    report = json.loads((DEFAULT_BODY_WORD_MODEL / "evaluation.json").read_text(encoding="utf-8"))
    # Strict disjointness: no test video SHA may appear in validation or vice versa.
    test_ids = {t["id"] for t in report["testing_videos"]}
    val_ids = {t["take_id"] for t in report["validation_isolated"]["trials"]}
    assert not (test_ids & val_ids)
    assert report["testing_isolated"]["false_accepts_other"] == 0
    assert report["testing_live_replay"]["false_accepts_other"] == 0
    assert report["testing_isolated"]["target_accuracy"] >= 0.85
    assert report["testing_live_replay"]["target_accuracy"] >= 0.75


def test_live_window_landmark_toggle_body_status_and_rejection_details(monkeypatch):
    from tests.test_recorded_video_window import wait_until
    from video_processing import desktop, live_window
    from PySide6.QtWidgets import QApplication
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qapp = QApplication.instance() or QApplication([])

    seen_overlay_events = []

    def fake_run(settings, stop, publish):
        seen_overlay_events.append(settings.overlay_visible)
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        publish(live.LiveUpdate(
            image, 300, 1, None, None, "word_unknown", 22.5, 44.0,
            supported_labels=("HELLO", "THANK YOU", "HELP", "SORRY"),
            body_aware_active=True,
            tracking_summary="Body-aware active · Hands 1 · Face detected · Body shoulders_and_estimated_chest",
            word_diagnostics={
                "rejection_reason": "word_unknown", "candidate": "THANK YOU", "confidence": 0.44,
                "modalities_used": ["hands", "face", "body"],
                "stage_ms": {"hand_ms": 28.0, "face_ms": 4.0, "pose_ms": 9.0, "total_ms": 42.0},
            },
            confidence=0.44,
        ))
        stop.wait(2.0)

    monkeypatch.setattr(live_window, "run_live_camera", fake_run)
    win = desktop.HandSignWindow(live.LiveCameraSettings(mode=live.LiveMode.WORD), start_live=True)
    win.show()
    try:
        page = win.live
        assert page.toggle_landmarks.text() == "Hide Landmarks"
        page.start.click()
        wait_until(lambda: "Body-aware active" in page.word_mode_status.text())
        assert "Confidence 0.44" in page.gesture_details.text()
        assert "THANK YOU 0.44" in page.recognition_status.text()
        assert seen_overlay_events[0].is_set()
        page.toggle_landmarks.click()
        assert page.toggle_landmarks.text() == "Show Landmarks"
        assert not seen_overlay_events[0].is_set()
        page.stop.click()
        wait_until(lambda: not page.busy)
    finally:
        win.close()
        wait_until(lambda: not win.live.busy)
        win.deleteLater()
        qapp.processEvents()


def test_kinematic_gate_blocks_spatial_hallucinations_like_food():
    from recognition.word_body_model import BodyAwareWordModel, default_body_word_model

    model = BodyAwareWordModel.load(default_body_word_model())
    if not model.face_expert or not model.body_expert:
        pytest.skip("Word model missing face/body experts")

    # Feed near-face resting/unrelated single-hand gesture while varying face & body prototypes toward FOOD/SCHOOL:
    # Even if face+body match FOOD location, kinematic hands gate must block false positive prediction.
    frames = _make_sign_sequence("SORRY")
    feat = extract_body_aware_features(frames, aspect=0.75)
    assert feat is not None
    # Override ONLY hands summary vector with unrelated random noise (zero FOOD hand kinematics) while keeping SORRY face/body
    from dataclasses import replace

    bad_named = dict(feat.named_features or {})
    for k in list(bad_named):
        if k.startswith("hand_") or k.startswith("active_"):
            bad_named[k] = -4.5 if ("bend" in k or "open" in k or "spread" in k or "vel" in k or "acc" in k) else 3.5
    noisy_feat = replace(
        feat,
        hand_vector=np.full_like(feat.hand_vector, 2.5),
        named_features=bad_named,
    )
    decision = model.predict_features(noisy_feat)
    assert decision.label is None
    assert decision.reason in ("word_modality_disagreement", "word_unknown", "word_control_match", "word_ambiguous")


def test_v2_schema_mirror_invariance_and_idle_offhand_filtering():
    def mirror_hand(hand: TrackedHand) -> TrackedHand:
        flipped = tuple(Landmark(p.id, 1.0 - p.x, p.y, p.z) for p in hand.observation.landmarks)
        side = "Left" if hand.observation.handedness == "Right" else "Right"
        return TrackedHand(hand.track_id, HandObservation(flipped, side, hand.observation.handedness_confidence))

    def mirror_face(face: FaceLandmarks) -> FaceLandmarks:
        flip = lambda pt: (1.0 - pt[0], pt[1])
        a = face.anchors
        return FaceLandmarks(
            anchors=FaceAnchors(flip(a.eye_b), flip(a.eye_a), flip(a.nose), flip(a.mouth), flip(a.chin)),
            mouth_left=flip(face.mouth_right),
            mouth_right=flip(face.mouth_left),
            forehead=flip(face.forehead),
            left_cheek=flip(face.right_cheek),
            right_cheek=flip(face.left_cheek),
            contour=tuple(flip(pt) for pt in face.contour),
        )

    face = _make_face()
    body = _make_body(aspect=0.75)
    body_mirror = _make_body(aspect=0.75)
    # 12 frames simulating chin -> outward THANK YOU on Right hand plus a stationary resting Left off-hand below waist.
    rows, rows_mirror = [], []
    idle_left = _make_hand((0.86, 0.86), handedness="Left", track_id=2, openness=1.05, roll_sign=-1.0)
    for step in range(12):
        ts = step * 80
        frac = step / 11.0
        # Move right hand smoothly from near chin outward/down slightly.
        rx = 0.50 + 0.06 * frac
        ry = 0.34 + 0.14 * frac
        active_right = _make_hand((rx, ry), handedness="Right", track_id=1, openness=1.95)
        rows.append((ts, (active_right, idle_left), face, body, True))
        rows_mirror.append((ts, (mirror_hand(active_right), mirror_hand(idle_left)), mirror_face(face), body_mirror, True))

    feat = extract_body_aware_features(rows, aspect=0.75)
    feat_m = extract_body_aware_features(rows_mirror, aspect=0.75)
    assert feat is not None and feat_m is not None
    assert feat.hand_count == 2
    assert feat.active_hand_count == 1
    assert np.allclose(feat.vector_for(HAND_ACTIVE_V2_FEATURES), feat_m.vector_for(HAND_ACTIVE_V2_FEATURES), atol=1e-4)
    assert np.allclose(feat.vector_for(FACE_V2_FEATURES), feat_m.vector_for(FACE_V2_FEATURES), atol=1e-4)
    assert np.allclose(feat.vector_for(BODY_V2_FEATURES), feat_m.vector_for(BODY_V2_FEATURES), atol=1e-4)

    # Active 2-hand WELCOME interaction keeps active_hand_count == 2 and mirror-invariant pair features.
    rows_2h, rows_2h_m = [], []
    for step in range(12):
        ts = step * 80
        frac = step / 11.0
        rh = _make_hand((0.46 - 0.14 * frac, 0.62 - 0.08 * frac), handedness="Right", track_id=1, openness=2.0)
        lh = _make_hand((0.54 + 0.14 * frac, 0.62 - 0.08 * frac), handedness="Left", track_id=2, openness=2.0, roll_sign=-1.0)
        rows_2h.append((ts, (rh, lh), face, body, True))
        rows_2h_m.append((ts, (mirror_hand(rh), mirror_hand(lh)), mirror_face(face), body_mirror, True))
    feat_2h = extract_body_aware_features(rows_2h, aspect=0.75)
    feat_2h_m = extract_body_aware_features(rows_2h_m, aspect=0.75)
    assert feat_2h is not None and feat_2h_m is not None
    assert feat_2h.active_hand_count == 2
    assert np.allclose(feat_2h.vector_for(HAND_PAIR_V2_FEATURES), feat_2h_m.vector_for(HAND_PAIR_V2_FEATURES), atol=1e-4)


def test_body_aware_word_model_scales_and_rejects_modality_conflict(tmp_path, monkeypatch):
    labels = ("HELLO", "THANK YOU", "HELP", "SORRY", "GOOD MORNING", "WELCOME")

    def make_expert(
        name: str, feature_names: tuple[str, ...], prototypes_by_cls: dict[str, np.ndarray], weight: float = 1.0,
    ) -> ChannelExpert:
        classes = (*labels, "OTHER")
        n = len(feature_names)
        coef = np.zeros((len(classes), n), dtype=float)
        intercept = np.zeros(len(classes), dtype=float)
        for idx, cls in enumerate(labels):
            vec = np.zeros(n, dtype=float)
            vec[idx % n] = 3.0
            coef[idx] = vec
        return ChannelExpert(
            name=name,
            feature_names=feature_names,
            classes=classes,
            mean=np.zeros(n, dtype=float),
            scale=np.ones(n, dtype=float),
            coef=coef,
            intercept=intercept,
            prototypes=prototypes_by_cls,
            weight=weight,
        )

    ha_protos = {cls: np.eye(len(HAND_ACTIVE_V2_FEATURES))[i % len(HAND_ACTIVE_V2_FEATURES)][None, :] for i, cls in enumerate(labels)}
    fa_protos = {cls: np.eye(len(FACE_V2_FEATURES))[i % len(FACE_V2_FEATURES)][None, :] for i, cls in enumerate(labels)}
    bo_protos = {cls: np.eye(len(BODY_V2_FEATURES))[i % len(BODY_V2_FEATURES)][None, :] for i, cls in enumerate(labels)}

    model = BodyAwareWordModel(
        labels=labels,
        hand_active_expert=make_expert("hands", HAND_ACTIVE_V2_FEATURES, ha_protos, weight=2.5),
        hand_pair_expert=None,
        face_expert=make_expert("face", FACE_V2_FEATURES, fa_protos, weight=1.0),
        body_expert=make_expert("body", BODY_V2_FEATURES, bo_protos, weight=1.0),
        min_confidence=dict.fromkeys(labels, 0.50),
        max_ood=dict.fromkeys(labels, 3.0),
    )
    assert model.labels == labels

    # Agreeing modalities accept arbitrary expanded label (GOOD MORNING).
    agree = {name: 0.0 for name in (*HAND_ACTIVE_V2_FEATURES, *FACE_V2_FEATURES, *BODY_V2_FEATURES)}
    agree["excursion_palm"] = 1.5
    agree[HAND_ACTIVE_V2_FEATURES[labels.index("GOOD MORNING")]] = 2.5
    agree[FACE_V2_FEATURES[labels.index("GOOD MORNING")]] = 2.5
    agree[BODY_V2_FEATURES[labels.index("GOOD MORNING")]] = 2.5
    agree_feat = BodyAwareFeatures(
        start_ms=0, end_ms=900, duration_ms=900, hand_count=1, active_hand_count=1, frames=20,
        hand_coverage=1.0, face_coverage=1.0, body_coverage=1.0,
        chest_coverage=1.0, two_hand_coverage=0.0, elbows_coverage=1.0,
        hand_vector=np.array([agree[k] for k in HAND_ACTIVE_V2_FEATURES], dtype=float),
        face_vector=None, body_vector=None,
        named_features=agree,
    )
    assert model.predict_features(agree_feat).label == "GOOD MORNING"

    # Conflicting confident signals (hands -> THANK YOU vs face -> GOOD MORNING) trigger general disagreement guard.
    named = {name: 0.0 for name in (*HAND_ACTIVE_V2_FEATURES, *FACE_V2_FEATURES, *BODY_V2_FEATURES)}
    named["excursion_palm"] = 1.5
    named[HAND_ACTIVE_V2_FEATURES[labels.index("THANK YOU")]] = 4.0
    named[FACE_V2_FEATURES[labels.index("GOOD MORNING")]] = 4.0
    named[BODY_V2_FEATURES[labels.index("GOOD MORNING")]] = 4.0
    conflict_feat = BodyAwareFeatures(
        start_ms=0, end_ms=900, duration_ms=900, hand_count=1, active_hand_count=1, frames=20,
        hand_coverage=1.0, face_coverage=1.0, body_coverage=1.0,
        chest_coverage=1.0, two_hand_coverage=0.0, elbows_coverage=1.0,
        hand_vector=np.array([named[k] for k in HAND_ACTIVE_V2_FEATURES], dtype=float),
        face_vector=None, body_vector=None,
        named_features=named,
    )
    decision = model.predict_features(conflict_feat)
    assert decision.label is None and decision.reason == "word_modality_disagreement"

    # default_body_word_model prefers v8 -> v7 -> v6 -> v5 -> v3 -> v2 -> v1 rollback chain.
    v1_dir = tmp_path / "v1"
    v2_dir = tmp_path / "v2"
    v3_dir = tmp_path / "v3"
    v5_dir = tmp_path / "v5"
    v6_dir = tmp_path / "v6"
    v7_dir = tmp_path / "v7"
    v8_dir = tmp_path / "v8"
    v1_dir.mkdir()
    (v1_dir / "model.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr("recognition.word_body_model.DEFAULT_BODY_WORD_MODEL", v1_dir)
    monkeypatch.setattr("recognition.word_body_model.DEFAULT_BODY_V2_MODEL", v2_dir)
    monkeypatch.setattr("recognition.word_body_model.DEFAULT_BODY_V3_MODEL", v3_dir)
    monkeypatch.setattr("recognition.word_body_model.DEFAULT_BODY_V5_MODEL", v5_dir)
    monkeypatch.setattr("recognition.word_body_model.DEFAULT_BODY_V6_MODEL", v6_dir)
    monkeypatch.setattr("recognition.word_body_model.DEFAULT_BODY_V7_MODEL", v7_dir)
    monkeypatch.setattr("recognition.word_body_model.DEFAULT_BODY_V8_MODEL", v8_dir)
    assert default_body_word_model() == v1_dir
    v2_dir.mkdir()
    (v2_dir / "model.json").write_text("{}", encoding="utf-8")
    assert default_body_word_model() == v2_dir
    v3_dir.mkdir()
    (v3_dir / "model.json").write_text("{}", encoding="utf-8")
    assert default_body_word_model() == v3_dir
    v5_dir.mkdir()
    (v5_dir / "model.json").write_text("{}", encoding="utf-8")
    assert default_body_word_model() == v5_dir
    v6_dir.mkdir()
    (v6_dir / "model.json").write_text("{}", encoding="utf-8")
    assert default_body_word_model() == v6_dir
    v7_dir.mkdir()
    (v7_dir / "model.json").write_text("{}", encoding="utf-8")
    assert default_body_word_model() == v7_dir
    v8_dir.mkdir()
    (v8_dir / "model.json").write_text("{}", encoding="utf-8")
    assert default_body_word_model() == v8_dir


def test_published_body_v2_artifact_metrics_and_rollback_models():
    if not (DEFAULT_BODY_V2_MODEL / "model.json").is_file():
        pytest.skip("Fitted body-aware v2 Word Mode artifact is optional.")
    loaded = WordModel.load(DEFAULT_BODY_V2_MODEL)
    assert isinstance(loaded, BodyAwareWordModel)
    assert loaded.labels == ("HELLO", "THANK YOU", "HELP", "SORRY", "GOOD MORNING", "WELCOME")
    reloaded = BodyAwareWordModel.from_document(json.loads(json.dumps(loaded.document())))
    assert reloaded.labels == loaded.labels
    report = json.loads((DEFAULT_BODY_V2_MODEL / "evaluation.json").read_text(encoding="utf-8"))
    assert report["feature_set"] == "v2"
    test_ids = {t["id"] for t in report["testing_videos"]}
    val_ids = {t["take_id"] for t in report["validation_isolated"]["trials"]}
    assert not (test_ids & val_ids)
    assert report["testing_isolated"]["false_accepts_other"] == 0
    assert report["testing_live_replay"]["false_accepts_other"] == 0
    assert report["testing_isolated"]["target_accuracy"] >= 0.90
    assert report["testing_live_replay"]["target_accuracy"] >= 0.80
    # Zero THANK YOU <-> HELP confusion in both isolated and live replay testing matrices.
    cm_labels = report["testing_isolated"]["confusion_labels"]
    ty_i, help_i = cm_labels.index("THANK YOU"), cm_labels.index("HELP")
    for block in (report["testing_isolated"], report["testing_live_replay"]):
        cm = block["confusion_matrix"]
        assert cm[ty_i][help_i] == 0 and cm[help_i][ty_i] == 0
    # Prior rollback models (body v1 and v5) remain intact and loadable.
    assert isinstance(WordModel.load(DEFAULT_BODY_WORD_MODEL), BodyAwareWordModel)
    v5_path = Path("model/trained/word_signs_online_v5")
    if (v5_path / "model.json").is_file():
        assert set(WordModel.load(v5_path).labels) == {"HELLO", "THANK YOU", "HELP", "SORRY"}


def test_live_window_prints_multiword_accepted_labels(monkeypatch):
    from tests.test_recorded_video_window import wait_until
    from recognition.sign_events import SignEvent
    from video_processing import desktop, live_window
    from PySide6.QtWidgets import QApplication
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qapp = QApplication.instance() or QApplication([])

    def fake_run(_settings, stop, publish):
        events = (
            SignEvent("GOOD MORNING", 0, 800, 800, 12, 800, 0.92, 2),
            SignEvent("WELCOME", 1_000, 1_800, 800, 12, 800, 0.94, 2),
            SignEvent("THANK YOU", 2_000, 2_800, 800, 12, 800, 0.96, 1),
        )
        for ev in events:
            publish(live.LiveUpdate(
                None, ev.end_ms, ev.detected_hands, ev.label, ev, "stable", 30.0, 25.0,
                emitted_events=(ev,),
                supported_labels=("HELLO", "THANK YOU", "HELP", "SORRY", "GOOD MORNING", "WELCOME"),
                body_aware_active=True,
                confidence=0.92,
                word_diagnostics={"modalities_used": ["hands", "face", "body"]},
            ))
        stop.wait(2.0)

    monkeypatch.setattr(live_window, "run_live_camera", fake_run)
    win = desktop.HandSignWindow(live.LiveCameraSettings(mode=live.LiveMode.WORD), start_live=True)
    win.show()
    try:
        page = win.live
        page.start.click()
        wait_until(lambda: "THANK YOU" in page.text_output.editor.toPlainText())
        assert page.text_output.editor.toPlainText() == "GOOD MORNING WELCOME THANK YOU"
        assert page.sequence.toPlainText() == "GOOD MORNING → WELCOME → THANK YOU"
        page.stop.click()
        wait_until(lambda: not page.busy)
    finally:
        win.close()
        wait_until(lambda: not win.live.busy)
        win.deleteLater()
        qapp.processEvents()


def test_kinematic_gate_blocks_spatial_hallucinations_like_food():
    from recognition.word_body_model import BodyAwareWordModel, default_body_word_model

    model = BodyAwareWordModel.load(default_body_word_model())
    if not model.face_expert or not model.body_expert:
        pytest.skip("Word model missing face/body experts")

    # Feed near-face resting/unrelated single-hand gesture while varying face & body prototypes toward FOOD/SCHOOL:
    # Even if face+body match FOOD location, kinematic hands gate must block false positive prediction.
    frames = _make_sign_sequence("SORRY")
    feat = extract_body_aware_features(frames, aspect=0.75)
    assert feat is not None
    # Override ONLY hands summary vector with unrelated random noise (zero FOOD hand kinematics) while keeping SORRY face/body
    from dataclasses import replace

    bad_named = dict(feat.named_features or {})
    for k in list(bad_named):
        if k.startswith("hand_") or k.startswith("active_"):
            bad_named[k] = -4.5 if ("bend" in k or "open" in k or "spread" in k or "vel" in k or "acc" in k) else 3.5
    noisy_feat = replace(
        feat,
        hand_vector=np.full_like(feat.hand_vector, 2.5),
        named_features=bad_named,
    )
    decision = model.predict_features(noisy_feat)
    assert decision.label is None
    assert decision.reason in ("word_modality_disagreement", "word_unknown", "word_control_match", "word_ambiguous")


def test_body_v5_pointing_features_and_promoted_word_model():
    seq = _make_sign_sequence("THANK YOU")
    feat = extract_body_aware_features(seq, aspect=0.75)
    assert feat is not None and feat.named_features is not None
    for col in HAND_ACTIVE_V3_FEATURES:
        assert col in feat.named_features
        assert np.isfinite(feat.named_features[col])

    if not (DEFAULT_BODY_V5_MODEL / "model.json").is_file():
        pytest.skip("Fitted body-aware v5 Word Mode artifact is optional.")
    v5_model = WordModel.load(DEFAULT_BODY_V5_MODEL)
    assert isinstance(v5_model, BodyAwareWordModel)
    assert len(v5_model.labels) == 17
    assert {"HELLO", "THANK YOU", "HELP", "SORRY", "GOOD MORNING", "WELCOME", "I", "YOU", "LOVE"} <= set(v5_model.labels)
    assert "YESTERDAY" not in v5_model.labels
    assert tuple(v5_model.hand_active_expert.feature_names) == tuple(HAND_ACTIVE_V3_FEATURES)
    decision = v5_model.predict_features(feat)
    assert decision.candidate in v5_model.labels
    assert decision.confidence is not None and 0.0 <= decision.confidence <= 1.0


def test_body_v6_model_restores_yesterday_and_supports_all_18_words():
    seq = _make_sign_sequence("THANK YOU")
    feat = extract_body_aware_features(seq, aspect=0.75)
    assert feat is not None and feat.named_features is not None
    for col in (*HAND_ACTIVE_V4_FEATURES, *FACE_V3_FEATURES):
        assert col in feat.named_features
        assert np.isfinite(feat.named_features[col])

    if not (DEFAULT_BODY_V6_MODEL / "model.json").is_file():
        pytest.skip("Fitted body-aware v6 Word Mode artifact is optional.")
    expected_default = (
        DEFAULT_BODY_V8_MODEL if (DEFAULT_BODY_V8_MODEL / "model.json").is_file() else
        DEFAULT_BODY_V7_MODEL if (DEFAULT_BODY_V7_MODEL / "model.json").is_file() else
        DEFAULT_BODY_V6_MODEL
    )
    assert default_body_word_model() == expected_default
    v6_model = WordModel.load(DEFAULT_BODY_V6_MODEL)
    assert isinstance(v6_model, BodyAwareWordModel)
    assert len(v6_model.labels) == 18
    assert {"HELLO", "THANK YOU", "HELP", "SORRY", "GOOD MORNING", "WELCOME", "YESTERDAY", "NIGHT", "I", "YOU", "LOVE"} <= set(v6_model.labels)
    assert tuple(v6_model.hand_active_expert.feature_names) == tuple(HAND_ACTIVE_V4_FEATURES)
    assert v6_model.face_expert is not None
    assert tuple(v6_model.face_expert.feature_names) == tuple(FACE_V3_FEATURES)
    assert isinstance(WordModel.load(DEFAULT_BODY_V5_MODEL), BodyAwareWordModel)
    assert isinstance(WordModel.load(DEFAULT_BODY_V3_MODEL), BodyAwareWordModel)

    eval_path = DEFAULT_BODY_V6_MODEL / "evaluation.json"
    if eval_path.is_file():
        report = json.loads(eval_path.read_text(encoding="utf-8"))
        assert report["dataset_stats"]["vocabulary_size"] == 18
        assert "YESTERDAY" in report["target_words"]
        assert report["testing_isolated"]["target_accuracy"] >= 0.78
        assert report["testing_live_replay"]["target_accuracy"] >= 0.75


def test_body_v7_model_multi_signer_metrics_and_rollbacks():
    if not (DEFAULT_BODY_V7_MODEL / "model.json").is_file():
        pytest.skip("Fitted body-aware v7 Word Mode artifact is optional.")
    expected_default = DEFAULT_BODY_V8_MODEL if (DEFAULT_BODY_V8_MODEL / "model.json").is_file() else DEFAULT_BODY_V7_MODEL
    assert default_body_word_model() == expected_default
    v7_model = WordModel.load(DEFAULT_BODY_V7_MODEL)
    assert isinstance(v7_model, BodyAwareWordModel)
    assert len(v7_model.labels) == 18
    assert {"HELLO", "THANK YOU", "HELP", "SORRY", "GOOD MORNING", "WELCOME", "YESTERDAY", "NIGHT", "I", "YOU", "LOVE"} <= set(v7_model.labels)
    assert tuple(v7_model.hand_active_expert.feature_names) == tuple(HAND_ACTIVE_V4_FEATURES)
    assert v7_model.face_expert is not None
    assert tuple(v7_model.face_expert.feature_names) == tuple(FACE_V3_FEATURES)
    assert isinstance(WordModel.load(DEFAULT_BODY_V6_MODEL), BodyAwareWordModel)
    assert isinstance(WordModel.load(DEFAULT_BODY_V5_MODEL), BodyAwareWordModel)

    eval_path = DEFAULT_BODY_V7_MODEL / "evaluation.json"
    assert eval_path.is_file()
    report = json.loads(eval_path.read_text(encoding="utf-8"))
    assert report["dataset_stats"]["vocabulary_size"] == 18
    test_ids = {t["id"] for t in report["testing_videos"]}
    val_ids = {t["take_id"] for t in report["validation_isolated"]["trials"]}
    assert not (test_ids & val_ids)
    assert report["testing_isolated"]["target_accuracy"] >= 0.75
    assert report["testing_live_replay"]["target_accuracy"] >= 0.74
    assert report["testing_isolated"]["false_accepts_other"] <= 6
    assert report["testing_live_replay"]["false_accepts_other"] <= 6
    assert report["testing_isolated"]["by_source"]["isl500"]["target_correct"] >= 24


def test_body_v8_model_and_channel_expert_extensions():
    # Neutral unseen classes prevent pair expert from penalizing 1-hand signs it never saw.
    exp_pen = ChannelExpert(
        name="hand_pair",
        feature_names=("f0", "f1"),
        classes=("WELCOME", "HELP"),
        mean=np.zeros(2),
        scale=np.ones(2),
        coef=np.array([[2.0, 0.0], [0.0, 2.0]]),
        intercept=np.zeros(2),
        prototypes={"WELCOME": np.array([[0.0, 0.0], [2.0, 0.0]]), "HELP": np.array([[0.0, 0.0], [0.0, 2.0]])},
        proto_weight=1.0,
        proto_gamma=1.0,
        proto_k=2,
        neutral_unseen=False,
    )
    exp_neu = ChannelExpert.from_document({**exp_pen.document(), "neutral_unseen": True})
    lp_pen, _ = exp_pen.evaluate(np.array([1.0, 0.0]), ("WELCOME", "HELP", "YESTERDAY"))
    lp_neu, ood_neu = exp_neu.evaluate(np.array([1.0, 0.0]), ("WELCOME", "HELP", "YESTERDAY"))
    assert lp_neu["YESTERDAY"] > lp_pen["YESTERDAY"]
    assert "YESTERDAY" not in ood_neu
    assert exp_neu.document()["proto_k"] == 2
    assert exp_neu.document()["neutral_unseen"] is True

    if not (DEFAULT_BODY_V8_MODEL / "model.json").is_file():
        pytest.skip("Fitted body-aware v8 Word Mode artifact is optional.")
    assert default_body_word_model() == DEFAULT_BODY_V8_MODEL
    v8_model = WordModel.load(DEFAULT_BODY_V8_MODEL)
    assert isinstance(v8_model, BodyAwareWordModel)
    assert len(v8_model.labels) == 18
    assert v8_model.hand_pair_expert is not None and v8_model.hand_pair_expert.neutral_unseen is True
    assert isinstance(WordModel.load(DEFAULT_BODY_V7_MODEL), BodyAwareWordModel)
    assert isinstance(WordModel.load(DEFAULT_BODY_V6_MODEL), BodyAwareWordModel)

    eval_doc = json.loads((DEFAULT_BODY_V8_MODEL / "evaluation.json").read_text(encoding="utf-8"))
    assert eval_doc["dataset_stats"]["vocabulary_size"] == 18
    test_ids = {t["id"] for t in eval_doc["testing_videos"]}
    val_ids = {t["take_id"] for t in eval_doc["validation_isolated"]["trials"]}
    assert not (test_ids & val_ids)
    assert eval_doc["testing_isolated"]["target_accuracy"] >= 0.77
    assert eval_doc["testing_live_replay"]["target_accuracy"] >= 0.77
    assert eval_doc["testing_isolated"]["false_accepts_other"] <= 5
    assert eval_doc["testing_live_replay"]["false_accepts_other"] <= 5
    assert eval_doc["testing_isolated"]["per_word"]["GOOD MORNING"]["correct"] >= 12
    assert eval_doc["testing_live_replay"]["per_word"]["GOOD MORNING"]["correct"] >= 11


def test_continuous_lower_completion_waits_for_both_hands_and_occlusion_then_rearms_on_lift():
    aspect = 0.75
    face = _make_face()
    body = _make_body(aspect=aspect, with_hips=True)
    # Shoulder y = 0.48, span = 0.28 -> chest ty=0.50 (~py=0.62), rest ty>=1.15 (~py>=0.80).
    model = MagicMock(spec=BodyAwareWordModel)
    model.min_duration_ms = 320
    model.min_excursion_palm = 0.25
    model.word_margin = 0.06
    model.other_margin = 0.06
    model.min_confidence = {"YESTERDAY": 0.50, "GOOD MORNING": 0.50}
    model.default_min_confidence = 0.52
    model.max_ood = {"YESTERDAY": 2.1, "GOOD MORNING": 2.1}
    model.default_max_ood = 2.1

    live._LOG  # verify live module ready
    words = live._LiveWords(model, diagnostics=False, end_hold=False, continuous=True)
    emitted: list[str] = []
    candidate_seen = False

    def feed(t_ms: int, hands: tuple[TrackedHand, ...], word_lbl: str, conf: float = 0.82):
        nonlocal candidate_seen
        model.predict_features.return_value = BodyWordDecision(
            word_lbl, word_lbl, round(1.0 - conf, 4), "HELLO", 0.75, "recognized",
            "hands+face+body", confidence=conf, ood_distance=0.45,
        )
        _, ev, status, _ = words.update(
            t_ms, hands, aspect, valid=True, face_landmarks=face, upper_body=body,
        )
        if ev is None and words.lifecycle_state == "CANDIDATE" and words.last_predicted_word == word_lbl:
            candidate_seen = True
        if ev is not None:
            emitted.append(ev.label)
        return ev, status

    t = 0
    # Gesture 1: YESTERDAY/GOOD MORNING multi-phase stroke with mid-air pause AND brief chin occlusion.
    for step in range(8):
        x_act = 0.44 + 0.08 * (step / 7.0)
        y_act = 0.58 - 0.14 * np.sin(np.pi * step / 7.0)
        feed(t, (_make_hand((x_act, y_act), track_id=1), _make_hand((0.62, 0.90), handedness="Left", track_id=2)), "YESTERDAY")
        t += 40
    # Mid-air pause (must NOT fire held_after_motion early!).
    for _ in range(10):
        feed(t, (_make_hand((0.52, 0.46), track_id=1), _make_hand((0.62, 0.90), handedness="Left", track_id=2)), "YESTERDAY")
        t += 40
    assert emitted == []
    # Brief 160ms face occlusion of raised hand leaving only waist idle hand (must NOT chop mid-sign!).
    for _ in range(4):
        feed(t, (_make_hand((0.62, 0.90), handedness="Left", track_id=2),), "YESTERDAY")
        t += 40
    assert emitted == []
    # Resume raised second phase, then lower BOTH hands cleanly through mid-torso to settled waist rest.
    for step in range(6):
        feed(t, (_make_hand((0.46 + 0.02 * step, 0.44), track_id=1), _make_hand((0.56, 0.52), handedness="Left", track_id=2)), "YESTERDAY")
        t += 40
    for step in range(15):
        y_drop = min(0.96, 0.56 + 0.042 * step)
        feed(t, (_make_hand((0.54, y_drop), track_id=1), _make_hand((0.60, min(0.97, y_drop + 0.02)), handedness="Left", track_id=2)), "YESTERDAY")
        t += 40
    assert emitted == ["YESTERDAY"]
    assert candidate_seen

    # Hands stay lowered at waist/lap for 440ms -> segmenter must stay waiting (not start ghost stroke!).
    for _ in range(11):
        ev, _ = feed(t, (_make_hand((0.54, 0.96), track_id=1), _make_hand((0.60, 0.97), handedness="Left", track_id=2)), "YESTERDAY")
        assert ev is None
        assert words._segmenter.status == "word_wait_lift"
        assert words._segmenter._awaiting_lift
        t += 40

    # Lift hands back up for GOOD MORNING, perform full gesture, then lower both hands -> emits once.
    for step in range(12):
        y_gm = 0.52 - 0.08 * np.sin(np.pi * step / 11.0)
        feed(t, (_make_hand((0.45 + 0.015 * step, y_gm), track_id=1, openness=1.1 + 0.08 * step), _make_hand((0.58, y_gm), handedness="Left", track_id=2)), "GOOD MORNING")
        t += 40
    for step in range(15):
        y_drop = min(0.96, 0.56 + 0.044 * step)
        feed(t, (_make_hand((0.54, y_drop), track_id=1), _make_hand((0.59, y_drop), handedness="Left", track_id=2)), "GOOD MORNING")
        t += 40
    assert emitted == ["YESTERDAY", "GOOD MORNING"]


def test_calibrated_recognized_candidate_promotes_to_confirmed_on_lowering():
    from recognition.confidence_state import RecognitionState
    from recognition.live_confidence import word_confidence_decision

    aspect = 0.75
    face = _make_face()
    body = _make_body(aspect=aspect, with_hips=True)
    model = MagicMock(spec=BodyAwareWordModel)
    model.min_duration_ms = 320
    model.min_excursion_palm = 0.25
    model.word_margin = 0.06
    model.other_margin = 0.06
    model.min_confidence = {"GOOD MORNING": 0.50}
    model.default_min_confidence = 0.50
    model.max_ood = {"GOOD MORNING": 2.05}
    model.default_max_ood = 2.05

    # Recognized candidate slightly below 0.55 global floor & 0.12 global margin, but above model's calibrated 0.50/0.06:
    dec = BodyWordDecision(
        "GOOD MORNING", "GOOD MORNING", 0.48, "THANK YOU", 0.56, "recognized",
        "hands+face+body", confidence=0.52, ood_distance=0.65,
    )
    conf_dec = word_confidence_decision(dec, model)
    assert conf_dec.state is RecognitionState.CONFIRMED
    assert conf_dec.label == "GOOD MORNING"

    model.predict_features.return_value = dec
    words = live._LiveWords(model, diagnostics=False, end_hold=False, continuous=True)
    emitted = []
    t = 0
    for step in range(12):
        _, ev, _, _ = words.update(
            t, (_make_hand((0.40 + 0.018 * step, 0.45), track_id=1),),
            aspect, valid=True, face_landmarks=face, upper_body=body,
        )
        assert ev is None
        t += 40
    for step in range(15):
        _, ev, _, _ = words.update(
            t, (_make_hand((0.55, min(0.96, 0.56 + 0.044 * step)), track_id=1),),
            aspect, valid=True, face_landmarks=face, upper_body=body,
        )
        if ev is not None:
            emitted.append(ev.label)
        t += 40
    assert emitted == ["GOOD MORNING"]


def test_trim_active_word_bounds_removes_waist_hang_and_return_to_lap_tail():
    aspect = 0.75
    face = _make_face()
    body = _make_body(aspect=aspect, with_hips=True)
    rows = []
    t = 0
    # 720ms idle waist rest
    for _ in range(18):
        rows.append((t, (_make_hand((0.54, 0.96), track_id=1),), face, body, True))
        t += 40
    active_start = t
    # 800ms raised signing above chest
    for step in range(20):
        rows.append((t, (_make_hand((0.44 + 0.01 * step, 0.44), track_id=1),), face, body, True))
        t += 40
    active_end = t
    # 920ms downward return + idle waist rest
    for step in range(23):
        rows.append((t, (_make_hand((0.54, min(0.96, 0.56 + 0.045 * step)), track_id=1),), face, body, True))
        t += 40
    s_trim, e_trim = trim_active_word_bounds(rows, aspect, 0, rows[-1][0], min_duration_ms=420)
    assert s_trim >= active_start - 160
    assert e_trim <= active_end + 240
    assert e_trim - s_trim >= 420
