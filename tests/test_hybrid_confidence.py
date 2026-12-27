"""Comprehensive Iteration 7 tests for Hybrid Landmarks, 4-State Confidence, 0-9 Numbers, Image & Video Analysis."""

from __future__ import annotations

import json
from dataclasses import replace
from math import isfinite
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock, Mock

import av
import cv2
import numpy as np
import pytest

from config.settings import HAND_MODEL_PATH
from hand_features import FeatureExtractor
from hand_tracking.body import BodyReference, UpperBodyLandmarks, elbow_angle_deg
from hand_tracking.face import FaceAnchors, FaceLandmarks
from hand_tracking.landmarks import HandObservation, Landmark, TrackedHand
from recognition import hybrid_video_analysis as hva, image_analysis as ia
from recognition.classifier import StaticClassifier
from recognition.confidence_state import (
    DEFAULT_DYNAMIC_JZ_PROFILE,
    DEFAULT_NUMBER_PROFILE,
    DEFAULT_STATIC_ALPHABET_PROFILE,
    DEFAULT_WORD_PROFILE,
    CalibrationProfile,
    ConfidenceCalibration,
    ConfidenceDecision,
    RecognitionState,
    TemporalConfidenceAccumulator,
    classify_confidence_state,
    distance_to_confidence,
    fit_platt_calibrator,
)
from recognition.dynamic_jz import DEFAULT_MODEL as DYNAMIC_MODEL_PATH, DynamicModel, MotionDecision
from recognition.hybrid_features import (
    HYBRID_BODY_COLUMNS,
    HYBRID_FACE_COLUMNS,
    HYBRID_HAND_COLUMNS,
    HYBRID_HAND_SUMMARY_COLUMNS,
    HYBRID_SCHEMA_VERSION,
    HYBRID_TEMPORAL_COLUMNS,
    TemporalHybridTracker,
    extract_hybrid_observation,
)
from recognition.live_confidence import (
    DIGITS_0_9,
    dynamic_motion_confidence,
    load_numbers_v1_model,
    static_pose_confidence,
    word_confidence_decision,
)
from recognition.live_models import LiveVocabulary, classify_live_pose, load_alphabet_model, vocabulary_hand_counts
from recognition.live_recognition import LiveCameraSettings, LiveMode, LiveUpdate
from recognition.prediction import PoseDecision, Prediction
from recognition.sign_events import ALPHABET_LABELS, SignEvent
from recognition.static_features import TWO_HAND_COLUMNS
from recognition.word_body_model import BodyAwareWordModel, BodyWordDecision, default_body_word_model
from tests.pose_fixtures import digit_one, shaped_hand
from tests.test_hand_features import make_hand
from tests.test_recorded_video_window import app, wait_until  # noqa: F401
from tests.test_text_output import SpeechStub
from video_processing import live_window, recorded_video_window as rvw, text_output as text_output_mod
from video_processing.live_window import LiveRecognitionWindow
from video_processing.recorded_video_window import RecordedVideoWindow


def _body(cx: float = 0.50, sh_y: float = 0.48, span_x: float = 0.30, *, with_elbows: bool = True) -> UpperBodyLandmarks:
    aspect = 0.75
    l_sh = (cx - span_x * 0.5, sh_y)
    r_sh = (cx + span_x * 0.5, sh_y)
    dx, dy = r_sh[0] - l_sh[0], aspect * (r_sh[1] - l_sh[1])
    span = float(np.hypot(dx, dy))
    ref = BodyReference((cx, aspect * sh_y), (dx / span, dy / span), span, (0.0, 0.50))
    chest = ref.unproject((0.0, 0.50), aspect)
    return UpperBodyLandmarks(
        left_shoulder=l_sh,
        right_shoulder=r_sh,
        shoulder_midpoint=(cx, sh_y),
        left_elbow=(l_sh[0] - 0.04, sh_y + 0.20) if with_elbows else None,
        right_elbow=(r_sh[0] + 0.04, sh_y + 0.20) if with_elbows else None,
        left_wrist=(l_sh[0] - 0.01, sh_y + 0.35) if with_elbows else None,
        right_wrist=(r_sh[0] + 0.01, sh_y + 0.35) if with_elbows else None,
        left_hip=None,
        right_hip=None,
        hip_midpoint=None,
        chest=chest,
        chest_source="estimated_from_shoulders",
        reference=ref,
        shoulder_confidence=0.92,
        elbows_available=with_elbows,
    )


def _face(cx: float = 0.50, cy: float = 0.24, eye_span: float = 0.08) -> FaceLandmarks:
    eye_a = (cx - eye_span * 0.5, cy)
    eye_b = (cx + eye_span * 0.5, cy)
    nose = (cx, cy + eye_span * 0.3)
    mouth = (cx, cy + eye_span * 0.75)
    chin = (cx, cy + eye_span * 1.2)
    return FaceLandmarks(
        anchors=FaceAnchors(eye_a, eye_b, nose, mouth, chin),
        mouth_left=(cx - 0.02, mouth[1]),
        mouth_right=(cx + 0.02, mouth[1]),
        forehead=(cx, cy - eye_span * 0.6),
        left_cheek=(cx - eye_span * 0.8, nose[1]),
        right_cheek=(cx + eye_span * 0.8, nose[1]),
        contour=(eye_a, nose, chin, eye_b),
    )


def test_elbow_angles_and_hybrid_feature_groups_with_temporal_tracking():
    # Orthogonal bend at (0.3, 0.6): shoulder above at (0.3, 0.3), wrist right at (0.6, 0.6) on square aspect=1.0
    ang = elbow_angle_deg((0.3, 0.3), (0.3, 0.6), (0.6, 0.6), aspect=1.0)
    assert ang == pytest.approx(90.0, abs=0.5)

    body = _body(with_elbows=True)
    assert abs(body.shoulder_tilt_deg) < 1.0
    assert body.left_elbow_angle_deg(0.75) is not None and body.right_elbow_angle_deg(0.75) is not None

    face = _face()
    assert abs(face.head_tilt_deg) < 1.0

    fe = FeatureExtractor()
    tt = TemporalHybridTracker()
    aspect = 0.75
    hy = None
    for idx in range(4):
        ts = idx * 100
        h1 = make_hand(1, x=0.42 + idx * 0.03, y=0.52 - idx * 0.02)
        h2 = make_hand(2, x=0.60 - idx * 0.01, y=0.54)
        ff = fe.extract((h1, h2), frame_width=640, frame_height=480, timestamp_ms=ts)
        tg = tt.update(ts, (h1, h2), body=body, face=face, aspect=aspect)
        hy = extract_hybrid_observation(ff, (h1, h2), face=face, upper_body=body, aspect=aspect, temporal=tg)

    assert hy is not None and hy.schema_version == HYBRID_SCHEMA_VERSION
    assert hy.modalities_used == ("hands", "body", "face", "temporal")
    assert hy.missing_modalities == ()
    assert len(hy.hands.static_vector) == len(HYBRID_HAND_COLUMNS)
    assert len(hy.hands.summary_vector) == len(HYBRID_HAND_SUMMARY_COLUMNS)
    assert len(hy.body.values) == len(HYBRID_BODY_COLUMNS)
    assert len(hy.face.values) == len(HYBRID_FACE_COLUMNS)
    assert len(hy.temporal.values) == len(HYBRID_TEMPORAL_COLUMNS)
    vec = hy.vector_for((*HYBRID_HAND_SUMMARY_COLUMNS, *HYBRID_BODY_COLUMNS, *HYBRID_FACE_COLUMNS, *HYBRID_TEMPORAL_COLUMNS))
    assert vec is not None and np.isfinite(vec).all()


def test_missing_body_and_missing_face_fallback_cleanly():
    fe = FeatureExtractor()
    hand = shaped_hand(straight=(1,), x=0.5, y=0.5)
    ff = fe.extract((hand,), frame_width=640, frame_height=480, timestamp_ms=0)

    # Hand-only fallback when both body and face are absent
    hy_hand_only = extract_hybrid_observation(ff, (hand,), face=None, upper_body=None, aspect=0.75)
    assert hy_hand_only.modalities_used == ("hands",)
    assert hy_hand_only.missing_modalities == ("body", "face", "temporal")
    assert len(hy_hand_only.limitations()) >= 2
    vec_padded = hy_hand_only.vector_for((*HYBRID_BODY_COLUMNS, *HYBRID_FACE_COLUMNS), fill_missing=True)
    assert vec_padded is not None and np.isfinite(vec_padded).all() and vec_padded.sum() == 0.0

    # Body present without elbows, face missing
    body_no_elbows = _body(with_elbows=False)
    hy_hb = extract_hybrid_observation(ff, (hand,), face=None, upper_body=body_no_elbows, aspect=0.75)
    assert hy_hb.modalities_used == ("hands", "body")
    assert not hy_hb.body.elbows_available
    assert hy_hb.vector_for(HYBRID_BODY_COLUMNS) is not None and hy_hb.vector_for(HYBRID_FACE_COLUMNS) is None


def test_four_state_confidence_calibration_ambiguity_and_rejection():
    rng = np.random.default_rng(7)
    raw = np.linspace(0.25, 0.98, 80)
    correct = (raw > 0.58).astype(int)
    cal = fit_platt_calibrator(raw, correct)
    assert not cal.passthrough and cal.calibrate(0.9) > cal.calibrate(0.5) > cal.calibrate(0.2)

    prof = CalibrationProfile("test", confirm_confidence=0.68, tentative_confidence=0.45, confirm_margin=0.14, tentative_margin=0.10, calibrator=cal)
    # 1. CONFIRMED
    c_ok = classify_confidence_state({"HELLO": 0.85, "HELP": 0.10, "SORRY": 0.05}, profile=prof)
    assert c_ok.state is RecognitionState.CONFIRMED and c_ok.label == "HELLO" and c_ok.candidate == "HELLO"

    # 2. TENTATIVE (bounded below confirm_floor, clear margin)
    c_tent = classify_confidence_state({"HELLO": 0.56, "HELP": 0.20, "SORRY": 0.24}, profile=prof)
    assert c_tent.state is RecognitionState.TENTATIVE and c_tent.label is None and c_tent.candidate == "HELLO"
    assert c_tent.margin == pytest.approx(0.32)

    # 3. UNCERTAIN via top-two candidate ambiguity (too close!)
    c_amb = classify_confidence_state({"HELLO": 0.52, "HELP": 0.46, "SORRY": 0.02}, profile=prof)
    assert c_amb.state is RecognitionState.UNCERTAIN and c_amb.label is None and c_amb.display_label == "Uncertain sign"

    # 4. UNKNOWN via hard OOD / incompatible / control match
    c_unk = classify_confidence_state({"HELLO": 0.90, "HELP": 0.10}, profile=prof, ood_rejected=True)
    assert c_unk.state is RecognitionState.UNKNOWN and c_unk.label is None and c_unk.display_label == "Unknown sign"


def test_temporal_confidence_accumulator_promotion_interruptions_resets_and_repeats():
    acc = TemporalConfidenceAccumulator(
        promote_min_frames=4, promote_min_ms=150, promote_min_avg_confidence=0.50,
        max_gap_ms=120, release_ms=150,
    )
    tent_a = ConfidenceDecision(RecognitionState.TENTATIVE, None, "HELLO", 0.60, 0.60, "HELP", 0.20, 0.40, "tentative_candidate", 0.4)
    unc = ConfidenceDecision(RecognitionState.UNCERTAIN, None, None, 0.2, 0.2, None, None, 0.0, "no_hands", 0.0)
    tent_b = ConfidenceDecision(RecognitionState.TENTATIVE, None, "SORRY", 0.62, 0.62, "HELP", 0.20, 0.42, "tentative_candidate", 0.4)
    unk = ConfidenceDecision(RecognitionState.UNKNOWN, None, None, None, None, None, None, 0.0, "unsupported_pose", 0.0)

    # Accumulate with a brief 60ms tracking interruption inside max_gap_ms=120 -> should still promote!
    d1, e1 = acc.update(0, tent_a)
    assert d1.state is RecognitionState.TENTATIVE and e1 is None
    acc.update(50, tent_a)
    acc.update(100, unc)  # brief tracking gap (< 120ms)
    acc.update(140, tent_a)
    d4, e4 = acc.update(190, tent_a)
    assert d4.state is RecognitionState.CONFIRMED and e4 is not None and e4.label == "HELLO"

    # Switching sign or receiving UNKNOWN resets immediately; intentional repeat after pause > release_ms works
    acc.update(220, unk)
    acc.update(250, tent_b)
    d_sw, e_sw = acc.update(300, tent_a)  # switched from B back to A -> count restarted at 1
    assert d_sw.state is RecognitionState.TENTATIVE and e_sw is None

    # Wait > release_ms (150ms) and repeat HELLO cleanly
    events = []
    for ts in (500, 560, 620, 680):
        _, ev = acc.update(ts, tent_a)
        if ev is not None:
            events.append(ev.label)
    assert events == ["HELLO"]


def test_real_models_numbers_0_9_alphabet_a_z_dynamic_jz_and_word_v3():
    # Numbers 0-9 trained artifact & live routing
    num_model = load_numbers_v1_model()
    if num_model is not None:
        assert set(num_model.classes) == DIGITS_0_9
        counts = vocabulary_hand_counts(LiveVocabulary.NUMBERS, alphabet_ready=True, numbers_0_9_ready=True)
        assert set(counts) == DIGITS_0_9
        pose = FeatureExtractor().extract((digit_one(),), frame_width=640, frame_height=480, timestamp_ms=0)
        pdec = classify_live_pose(
            pose, legacy=StaticClassifier.load(Path("model/trained/static_signs")),
            alphabet=None, vocabulary=LiveVocabulary.NUMBERS, minimum_score=0.3, numbers_v1=num_model,
        )
        assert pdec.vote.label in DIGITS_0_9
        cdec = static_pose_confidence(pdec, vocabulary=LiveVocabulary.NUMBERS)
        assert isinstance(cdec.state, RecognitionState)

    # Alphabet A-Z
    alpha = load_alphabet_model(Path("model/trained/static_alphabet_v2"))
    assert alpha.classes == ALPHABET_LABELS

    # Dynamic J/Z distance calibration maps recognized distances cleanly into CONFIRMED
    if (DYNAMIC_MODEL_PATH / "model.json").is_file():
        dyn = DynamicModel.load(DYNAMIC_MODEL_PATH)
        c_ok = dynamic_motion_confidence(MotionDecision("J", "J", 0.35, None, None, "recognized"), dyn)
        c_other = dynamic_motion_confidence(MotionDecision(None, "Z", 0.90, None, None, "unrelated_motion"), dyn)
        assert c_ok.state is RecognitionState.CONFIRMED and c_ok.label == "J"
        assert c_other.state is RecognitionState.UNKNOWN

    # Word Mode v3/v2
    wdir = default_body_word_model()
    if not (wdir / "model.json").is_file():
        pytest.skip("Local body-aware Word Mode artifact is unavailable.")
    wmodel = BodyAwareWordModel.load(wdir)
    w_tent = BodyWordDecision(None, "HELLO", 0.30, "WELCOME", 0.85, "word_unknown", "hands+face+body", confidence=0.62, modalities_used=("hands", "face", "body"), ood_distance=1.5)
    c_word = word_confidence_decision(w_tent, wmodel)
    assert c_word.state is RecognitionState.TENTATIVE and c_word.candidate == "HELLO" and c_word.label is None


def test_sentence_builder_tentative_manual_accept_digits_and_tts(app, monkeypatch):  # noqa: F811
    speech = SpeechStub()
    monkeypatch.setattr(text_output_mod, "_windows_speech", lambda _: speech)
    win = LiveRecognitionWindow(LiveCameraSettings())
    win.show()
    try:
        ready_confirmed = Event()
        ready_digits = Event()

        def run(settings, stop, publish):
            img = np.full((48, 64, 3), 70, dtype=np.uint8)
            if settings.mode is LiveMode.WORD:
                # 1. Publish TENTATIVE HELLO -> must NOT append to Sentence Builder
                publish(LiveUpdate(
                    img, 100, 1, None, None, "word_unknown", 28.0, 8.0,
                    confidence_state="TENTATIVE", confidence_score=0.68, candidate_label="HELLO",
                ))
                if ready_confirmed.wait(3):
                    ev = SignEvent("SORRY", 200, 1_100, 900, 18, 900, None, 1)
                    publish(LiveUpdate(
                        img, 1_100, 1, "SORRY", ev, "stable", 29.0, 9.0,
                        confidence=0.88, confidence_state="CONFIRMED", confidence_score=0.88, candidate_label="SORRY",
                    ))
            else:
                if ready_digits.wait(3):
                    evd = SignEvent("7", 100, 400, 300, 8, 300, 0.93, 1)
                    publish(LiveUpdate(
                        img, 400, 1, "7", evd, "stable", 28.0, 8.0,
                        confidence_state="CONFIRMED", confidence_score=0.93, candidate_label="7",
                    ))
            stop.wait(3)

        monkeypatch.setattr(live_window, "run_live_camera", run)
        win.mode_selector.setCurrentIndex(win.mode_selector.findData("word"))
        win.start.click()
        wait_until(lambda: win.accept_tentative.isEnabled() and "HELLO" in win.accept_tentative.text())
        assert "TENTATIVE" in win.confidence_badge.text()
        assert win.text_output.editor.toPlainText() == ""  # Never auto-appended!

        # Manual user click promotes into Sentence Builder
        win.accept_tentative.click()
        assert win.text_output.editor.toPlainText() == "HELLO"

        ready_confirmed.set()
        wait_until(lambda: win.text_output.editor.toPlainText() == "HELLO SORRY")
        win.stop.click()
        wait_until(lambda: not win.busy)

        # Switch to Numbers mode cleanly & confirm digit 7
        win.mode_selector.setCurrentIndex(win.mode_selector.findData("alphabet"))
        win.vocabulary.setCurrentIndex(win.vocabulary.findData(LiveVocabulary.NUMBERS.value))
        win.start.click()
        ready_digits.set()
        wait_until(lambda: win.text_output.editor.toPlainText() == "HELLO SORRY7")
        win.text_output.speak_button.click()
        assert speech.spoken == ["HELLO SORRY7"]
        win.text_output.stop_button.click()
        speech.finish()
        win.stop.click()
        wait_until(lambda: not win.busy)
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()


def test_uploaded_image_and_hybrid_video_analysis_and_ui(app, tmp_path, monkeypatch):  # noqa: F811
    # 1. Image analysis with mocked HolisticTracker returning J (dynamic-only notice + cropped body/face limitation)
    img_path = tmp_path / "sample.png"
    cv2.imwrite(str(img_path), np.full((120, 160, 3), 128, dtype=np.uint8))

    fake_tracker = MagicMock()
    fake_tracker.observe.return_value = MagicMock(
        hands=(make_hand(1, x=0.5, y=0.5),),
        face=None,
        upper_body=None,
        face_held=False,
        pose_held=False,
    )
    fake_alpha = Mock()
    fake_alpha.predict.return_value = ia.load_alphabet_model(Path("model/trained/static_alphabet_v1")).predict(TWO_HAND_COLUMNS, [0.0] * len(TWO_HAND_COLUMNS))
    # Force top vote to 'J'
    fake_alpha.predict.return_value = Prediction("J", {"J": 0.85, "I": 0.15})
    monkeypatch.setattr(ia, "load_alphabet_model", Mock(return_value=fake_alpha))
    img_res = ia.analyze_image(img_path, route="alphabet", tracker=fake_tracker)
    assert img_res.decision.state is RecognitionState.UNCERTAIN
    assert img_res.dynamic_gesture_notice is not None and "J and Z" in img_res.dynamic_gesture_notice
    assert img_res.annotated_bgr is not None and len(img_res.context_limitations) >= 2

    # 2. Hybrid streaming video analysis on tiny MP4 using mocked HolisticTracker + static classifier
    vid_path = tmp_path / "stream.mp4"
    with av.open(str(vid_path), "w") as container:
        stream = container.add_stream("mpeg4", rate=25)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(10):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), i * 15, dtype=np.uint8), format="bgr24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())

    monkeypatch.setattr(hva, "load_alphabet_model", Mock(return_value=Mock(
        predict=Mock(return_value=Prediction("K", {"K": 0.56, "V": 0.18})),
    )))
    vtracker = MagicMock()
    vtracker.observe.return_value = MagicMock(hands=(shaped_hand(straight=(1, 2), x=0.5, y=0.5),), face=_face(), upper_body=_body(), face_held=False, pose_held=False)
    vid_res = hva.analyze_hybrid_video(vid_path, route="alphabet", tracker=vtracker)
    assert vid_res.complete and vid_res.decoded_frames == 10 and vid_res.frames_with_body == 10 and vid_res.frames_with_face == 10
    assert any(ev.state in (RecognitionState.CONFIRMED, RecognitionState.TENTATIVE) for ev in vid_res.events)

    # 3. RecordedVideoWindow accepts uploaded images and displays results cleanly
    rw = RecordedVideoWindow()
    rw.show()
    try:
        monkeypatch.setattr(rvw, "analyze_image", lambda p, **_: img_res)
        rw.select_image(img_path)
        assert rw.analyse.isEnabled() and "Analyse Image" in rw.analyse.text()
        rw.analyse.click()
        wait_until(lambda: not rw.busy and rw.results.isVisible())
        assert "UNCERTAIN" in rw.sequence.text()
    finally:
        rw.close()
        rw.deleteLater()
        app.processEvents()


def test_temporal_video_analysis_completes_on_lower_without_duplicates(tmp_path, monkeypatch):
    # Sign A held ~2s (60 frames @ 30fps -> stay CANDIDATE, NOT emitted), lowered -> confirms A once;
    # Sign B held cleanly -> EOF -> confirms B once with accurate segment bounds.
    vid_path = tmp_path / "ab_sequence.mp4"
    fps = 30
    total_frames = 105
    with av.open(str(vid_path), "w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(total_frames):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), (i * 3) % 240, dtype=np.uint8), format="bgr24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())

    # Route mock predictions by frame call index cleanly
    state = {"idx": 0}
    monkeypatch.setattr(hva, "load_alphabet_model", Mock(return_value=Mock(
        predict=Mock(side_effect=lambda *_a, **_kw: (
            Prediction("C", {"C": 0.90, "O": 0.10})
            if state["idx"] < 55
            else Prediction("L", {"L": 0.90, "V": 0.10})
        )),
    )))
    h_high = (shaped_hand(straight=(1,), x=0.5, y=0.35),)
    h_low = (shaped_hand(straight=(1,), x=0.5, y=0.82),)

    class _SeqTracker:
        def observe(self, _bgr, _ts):
            i = state["idx"]
            state["idx"] += 1
            if i < 50:
                return MagicMock(hands=h_high, face=_face(), upper_body=None, face_held=False, pose_held=False)
            if i < 60:
                return MagicMock(hands=h_low, face=_face(), upper_body=None, face_held=False, pose_held=False)
            if i < 65:
                return MagicMock(hands=(), face=_face(), upper_body=None, face_held=False, pose_held=False)
            return MagicMock(hands=h_high, face=_face(), upper_body=None, face_held=False, pose_held=False)

    res = hva.analyze_hybrid_video(vid_path, route="alphabet", tracker=_SeqTracker())
    assert res.complete
    assert res.confirmed_sequence == ("C", "L")
    confirmed_events = [ev for ev in res.events if ev.state is RecognitionState.CONFIRMED]
    assert len(confirmed_events) == 2
    ev_c, ev_l = confirmed_events
    assert ev_c.start_ms < ev_c.end_ms <= ev_l.start_ms < ev_l.end_ms
