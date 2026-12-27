"""Numerical fixtures exercise the workflow without adding any training data."""

import json
from collections import Counter
from itertools import count
from threading import Event
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

import main
from dataset import dynamic_webcam as capture
from recognition import live_recognition as live
from recognition.__main__ import main as recognition_cli
from recognition.dynamic_jz import DynamicModel, MotionSegmenter, Template
from recognition.dynamic_training import train_dynamic
from recognition.live_models import LiveVocabulary
from recognition.prediction import Prediction
from recognition.sign_events import SignEvent
from tests.test_hand_features import make_hand

_DIMENSIONS = (640, 480)


def _take(label, *, scale=1.0, motion_ms=680, step=40, partial=False, lost=(), hand_count=1,
          form=None, translate=0.0):
    """Generate numerical trajectories only for pytest inputs."""
    form = form or label
    frames = []
    start = 240
    for timestamp in range(0, start + motion_ms + 620, step):
        progress = min(1.0, max(0.0, (timestamp - start) / motion_ms))
        p = progress * 0.36 if partial else progress
        if form == "J":
            dx, dy = 0.19 * p ** 2, 0.15 * p
        elif form == "Z":
            dx, dy = 0.21 * p, -0.17 * np.sin(p * np.pi)
        else:
            dx, dy = -0.23 * p, 0.02 * p
        hands = (make_hand(x=0.43 + scale * dx + translate, y=0.4 + scale * dy,
                           scale=scale, rotation=10),)
        if hand_count == 2:
            hands += (make_hand(2, x=0.62, y=0.68),)
        if timestamp in lost:
            hands = ()
        frames.append(capture.Frame(timestamp, hands))
    return capture.Take(label, "2026-12-11T00:00:00+00:00", *_DIMENSIONS, tuple(frames))


def _model(max_distance=0.28, name="J"):
    raw = (_take(name), _take("Z"))
    entries = tuple(Template(label, 1, capture.segments(take)[0].trajectory)
                    for label, take in zip(("J", "Z"), raw, strict=True))
    return DynamicModel(entries, max_distance)


@pytest.mark.parametrize("label", ["J", "Z"])
def test_complete_motion_is_classified_once_after_rest_with_short_tracking_gap(label):
    take = _take(label, lost=(480, 520, 560))
    segmenter = MotionSegmenter()
    events = []
    for frame in take.frames:
        segment = segmenter.update(frame.timestamp_ms, frame.hands, aspect=take.height / take.width)
        if segment:
            events.append((frame.timestamp_ms, segment))
    emitted_at, segment = events[0]
    assert len(events) == 1 and emitted_at - segment.end_ms >= 300
    decision = _model().predict(segment)
    assert decision.label == label and decision.distance < 0.28
    assert decision.runner_up != label


def test_location_hand_size_and_recording_speed_do_not_define_the_label():
    model = _model()
    for label in ("J", "Z"):
        attempt, = capture.segments(_take(label, scale=0.8, translate=-0.05, motion_ms=840, step=30))
        assert model.predict(attempt).label == label


def test_withholds_partial_unrelated_and_ambiguous_motion():
    model = _model()
    unrelated, = capture.segments(_take("OTHER"))
    assert model.predict(unrelated).reason == "trajectory_too_far"
    partial = capture.segments(_take("OTHER", form="J", partial=True))
    assert all(model.predict(motion).label is None for motion in partial)
    motion, = capture.segments(_take("Z"))
    assert _model(name="Z").predict(motion).reason == "ambiguous_trajectory"
    two_hands, = capture.segments(_take("J", hand_count=2))
    assert two_hands.hand_count == 2
    assert model.predict(two_hands).reason == "incompatible_hand_count"
    two_hand_model = DynamicModel(model.templates + (Template("J", 2, two_hands.trajectory),), model.max_distance)
    assert two_hand_model.predict(two_hands).label == "J"


def test_no_event_if_hands_disappear_before_the_final_pause():
    complete = _take("J")
    frames = complete.frames[:19] + tuple(capture.Frame(f.timestamp_ms, ()) for f in complete.frames[19:])
    take = capture.Take("J", complete.recorded_at_utc, *_DIMENSIONS, frames)
    assert capture.segments(take) == ()


def test_release_and_repeat_emits_two_events_for_two_completed_movements():
    source = _take("Z")
    segmenter = MotionSegmenter()
    gap_start = source.frames[-1].timestamp_ms + 40
    gap = tuple(capture.Frame(gap_start + offset, ()) for offset in range(0, 320, 40))
    repeated = tuple(capture.Frame(gap_start + 320 + frame.timestamp_ms, frame.hands) for frame in source.frames)
    model = _model()
    labels = [model.predict(motion).label for frame in source.frames + gap + repeated
              if (motion := segmenter.update(frame.timestamp_ms, frame.hands, aspect=0.75)) is not None]
    assert labels == ["Z", "Z"]


def test_timestamped_storage_session_separation_and_deleting_one_take(tmp_path):
    session = capture.open_session(tmp_path, "P1", "s1", split="training", consent_ref="p1-local")
    with pytest.raises(ValueError, match="different split"):
        capture.open_session(tmp_path, "P1", "s1", split="testing", consent_ref="p1-local")
    take = _take("Z", lost=(500,))
    first = capture.save_take(session, take)
    second = capture.save_take(session, _take("J"))
    assert capture.load_take(session, first) == take
    data = [(item.split, take_id) for item, take_id, _ in capture.confirmed_takes(tmp_path)]
    assert sorted(data) == [("training", id_) for id_ in sorted((first, second))]
    with pytest.raises(ValueError, match="Choose a take ID"):
        capture.delete_take(session, "../session.json")
    capture.delete_take(session, first)
    assert [take_id for take_id, _ in capture.session_takes(session)] == [second]


def test_record_command_loop_reviews_and_saves_landmarks(tmp_path, monkeypatch):
    source = _take("J")
    monkeypatch.setattr(capture, "_now_ms", lambda ticks=count(step=40): next(ticks))
    session = capture.open_session(tmp_path, "p1", "s1", split="training", consent_ref="p1")
    camera, detector = MagicMock(), MagicMock()
    camera.__enter__.return_value = camera
    detector.__enter__.return_value = detector
    camera.read.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
    detector.detect.side_effect = [*(frame.hands for frame in source.frames), ()]
    monkeypatch.setattr(capture, "HandDetector", lambda _: detector)
    for name in ("namedWindow", "imshow", "destroyWindow", "putText"):
        monkeypatch.setattr(capture.cv2, name, Mock())
    monkeypatch.setattr(capture.cv2, "getWindowProperty", lambda *_: 1)
    keys = iter([32, *([-1] * (len(source.frames) - 2)), 32, 13, 27])
    monkeypatch.setattr(capture.cv2, "waitKey", lambda *_: next(keys))

    assert capture.capture_dynamic(camera, session, tmp_path / "ignored.task", ("J",)) == Counter({"J": 1})
    (_, stored), = list(capture.session_takes(session))
    assert stored.frames == source.frames
    assert len(capture.segments(stored)) == 1
    assert {p.name for p in session.path.rglob("*") if p.is_file()} == {"session.json", "take.json"}
    detector.__exit__.assert_called_once()


def test_trainer_reports_held_out_trials_and_preserves_saved_outputs(tmp_path, capsys):
    data_root = tmp_path / "recordings"
    output = tmp_path / "model"
    train = capture.open_session(data_root, "p1", "s1", split="training", consent_ref="p1")
    for letter in ("J", "Z"):
        for pace in (620, 680, 780):
            capture.save_take(train, _take(letter, motion_ms=pace))
    for split in ("validation", "testing"):
        session = capture.open_session(data_root, "p1", split, split=split, consent_ref="p1")
        for label in ("J", "Z", "OTHER"):
            capture.save_take(session, _take(label, motion_ms=700, translate=0.02))
        capture.save_take(session, _take("OTHER", form="Z", partial=True))
    assert recognition_cli(["train-dynamic", "--raw", str(data_root), "--output", str(output)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["training_templates"] == {"J": 3, "Z": 3}
    assert report["signer_disjoint_splits"] is False
    for split in ("validation", "testing"):
        result = report[split]
        assert result["recordings"] == 4 and result["false_accepts_other"] == 0
        assert result["classification_report"]["J"]["recall"] == 1
        assert result["classification_report"]["Z"]["precision"] == 1
        assert result["confusion_matrix"][2][2] == 2
    assert DynamicModel.load(output).predict(capture.segments(_take("J"))[0]).label == "J"
    with pytest.raises(FileExistsError):
        train_dynamic(data_root, output)


def test_training_without_real_take_files_fails_without_publishing(tmp_path):
    output = tmp_path / "model"
    with pytest.raises(ValueError, match="training session"):
        train_dynamic(tmp_path / "recordings", output)
    assert not output.exists()


def test_live_uses_one_detector_and_preserves_surrounding_static_events(tmp_path, monkeypatch, caplog):
    model_path = tmp_path / "dynamic"
    model_path.mkdir()
    (model_path / "model.json").write_text(json.dumps(_model().document()))
    alphabet, legacy = Mock(), Mock()
    alphabet.predict.return_value = Prediction("K", {"K": 0.90, "A": 0.10})
    legacy.predict.return_value = Prediction("1", {"1": 0.95, "2": 0.05})
    monkeypatch.setattr(live, "load_alphabet_model", lambda _: alphabet)
    monkeypatch.setattr(live, "load_static_sign_model", lambda _: legacy)
    camera, detector = MagicMock(), MagicMock()
    camera.__enter__.return_value = camera
    camera.read.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
    detector.__enter__.return_value = detector
    prelude = [(make_hand(),)] * 12 + [()] * 12
    trail = [()] * 14 + [(make_hand(),)] * 12
    detections = prelude + [f.hands for f in _take("J").frames[3:]] + trail
    detector.detect.side_effect = detections
    monkeypatch.setattr(live, "Webcam", Mock(return_value=camera))
    monkeypatch.setattr(live, "HandDetector", Mock(return_value=detector))
    monkeypatch.setattr(live, "monotonic_ns", lambda ticks=count(step=40_000_000): next(ticks))
    caplog.set_level("INFO", logger=live.__name__)
    stop, updates = Event(), []

    def publish(update):
        updates.append(update)
        if len(updates) == len(detections):
            stop.set()

    live.run_live_camera(live.LiveCameraSettings(vocabulary=LiveVocabulary.LETTERS, dynamic_model=model_path,
                                                diagnostics=True), stop, publish)
    assert [label for update in updates for label in update.sequence_additions] == ["K", "J", "K"]
    assert any(update.current_label == "J" and update.motion_distance is not None for update in updates)
    assert any(record.message.startswith("live_motion ") and '"label":"J"' in record.message for record in caplog.records)
    live.HandDetector.assert_called_once()
    assert detector.detect.call_count == len(detections)


def test_withheld_motion_releases_deferred_static_event():
    recognizer = live._LiveMotion(_model(max_distance=0.04), False)
    static = SignEvent("K", 260, 570, 310, 8, 310, 0.86, 1)
    emitted = []
    for frame in _take("OTHER").frames:
        current = static if frame.timestamp_ms >= 600 else None
        _, events = recognizer.update(frame.timestamp_ms, frame.hands, 0.75, current,
                                      static if frame.timestamp_ms == 600 else None)
        if frame.timestamp_ms == 600:
            assert events == ()
        emitted.extend(events)
    assert emitted == [static]


def test_live_mode_accepts_the_motion_model_argument(monkeypatch, tmp_path):
    seen = []
    from video_processing import desktop

    monkeypatch.setattr(desktop, "show_desktop", lambda *, start_live, settings: seen.append(settings) or 0)
    assert main.main(["--live-recognition", "--live-dynamic-model", str(tmp_path)]) == 0
    assert seen[0].dynamic_model == tmp_path


def test_live_mode_defaults_to_trained_dynamic_model_when_available(monkeypatch, tmp_path):
    seen = []
    from recognition import dynamic_jz
    from video_processing import desktop

    fake_dyn = tmp_path / "dynamic_jz_v1"
    fake_dyn.mkdir()
    (fake_dyn / "model.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(dynamic_jz, "DEFAULT_MODEL", fake_dyn)
    monkeypatch.setattr(desktop, "show_desktop", lambda *, start_live, settings: seen.append(settings) or 0)
    assert main.main(["--live-recognition"]) == 0
    assert seen[0].dynamic_model == fake_dyn


def test_other_control_templates_veto_unrelated_motion(tmp_path):
    base = _model(max_distance=0.70)
    z_seg, = capture.segments(_take("Z"))
    # Construct a confounding motion closer than 0.70 to J that should still be vetoed by an OTHER control template.
    j_seg, = capture.segments(_take("J"))
    confounder_traj = 0.85 * j_seg.trajectory + 0.15 * z_seg.trajectory
    from recognition.dynamic_jz import Motion

    confounder = Motion(j_seg.start_ms, j_seg.end_ms, j_seg.frames, j_seg.hand_count, confounder_traj)
    assert base.predict(confounder).label == "J"

    controlled = DynamicModel(
        base.templates,
        base.max_distance,
        other_templates=(Template("OTHER", confounder.hand_count, confounder.trajectory),),
        other_margin=0.06,
    )
    assert controlled.predict(z_seg).label == "Z"
    unrelated = controlled.predict(confounder)
    assert unrelated.label is None and unrelated.reason == "unrelated_motion"

    model_dir = tmp_path / "dyn_ctrl"
    model_dir.mkdir()
    (model_dir / "model.json").write_text(json.dumps(controlled.document()), encoding="utf-8")
    reloaded = DynamicModel.load(model_dir)
    assert len(reloaded.other_templates) == 1 and reloaded.other_margin == pytest.approx(0.06)
    assert reloaded.predict(confounder).reason == "unrelated_motion"


def test_dynamic_jz_switching_duplicate_suppression_and_text_output():
    import os
    from PySide6.QtWidgets import QApplication
    from video_processing.text_output import TextOutput

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qapp = QApplication.instance() or QApplication([])
    model = _model()
    motion_rec = live._LiveMotion(model, diagnostics=False)
    output = TextOutput()
    try:
        t_offset = 0
        emitted_labels = []
        for label in ("J", "Z", "OTHER", "J"):
            take = _take(label)
            for frame in take.frames:
                cur, emitted = motion_rec.update(t_offset + frame.timestamp_ms, frame.hands, 0.75, None, None)
                if cur is not None:
                    assert cur.label in ("J", "Z")
                for event in emitted:
                    emitted_labels.append(event.label)
                    output.append_letters([event.label])
            t_offset += take.frames[-1].timestamp_ms + 700
        assert emitted_labels == ["J", "Z", "J"]
        assert output.editor.toPlainText() == "JZJ"
        output.backspace.click()
        assert output.editor.toPlainText() == "JZ"
        output.clear.click()
        assert output.editor.toPlainText() == ""
    finally:
        output.deleteLater()
        qapp.processEvents()


def test_live_motion_clears_stale_prediction_after_feedback_window():
    model = _model()
    motion_rec = live._LiveMotion(model, diagnostics=False)
    emitted_all = []
    j_take = _take("J")
    for frame in j_take.frames:
        _, emitted = motion_rec.update(frame.timestamp_ms, frame.hands, 0.75, None, None)
        emitted_all.extend(emitted)
    assert [e.label for e in emitted_all] == ["J"]

    t_last = j_take.frames[-1].timestamp_ms
    assert motion_rec.is_feedback_active(t_last + 100) is True
    # Well after feedback window expires, subsequent idle/static frames must NOT emit stale J prediction.
    cur_after, _ = motion_rec.update(t_last + 3000, (), 0.75, None, None)
    assert cur_after is None
    assert motion_rec.is_feedback_active(t_last + 3000) is False


def test_single_finger_motion_and_default_v2_dynamic_model_support_both_hand_counts():
    from recognition.dynamic_jz import DEFAULT_V2_MODEL, DEFAULT_V3_MODEL, default_dynamic_model_path

    # Single-finger tracing (wrist stationary, index tip moving >= 0.42 tip speed) still triggers segmentation.
    seg = MotionSegmenter(rest_ms=220)
    frames_idx = []
    for i in range(25):
        ts = i * 40
        p = min(1.0, max(0.0, (i - 2) / 10.0))
        pts = list(make_hand(x=0.5, y=0.5).observation.landmarks)
        pts[8] = type(pts[8])(8, pts[8].x + 0.24 * p, pts[8].y + 0.24 * p, pts[8].z)
        from hand_tracking.landmarks import HandObservation, TrackedHand

        frames_idx.append((ts, (TrackedHand(1, HandObservation(tuple(pts), "Right", 0.95)),)))
    found = [seg.update(ts, hs, aspect=0.75) for ts, hs in frames_idx]
    assert any(m is not None for m in found)

    if (DEFAULT_V3_MODEL / "model.json").is_file():
        assert default_dynamic_model_path() == DEFAULT_V3_MODEL
    elif (DEFAULT_V2_MODEL / "model.json").is_file():
        assert default_dynamic_model_path() == DEFAULT_V2_MODEL
    if not (DEFAULT_V2_MODEL / "model.json").is_file():
        pytest.skip("Fitted dynamic_jz_v2 artifact is optional.")
    v2 = DynamicModel.load(DEFAULT_V2_MODEL)
    assert {(t.label, t.hand_count) for t in v2.templates} >= {("J", 1), ("J", 2), ("Z", 1), ("Z", 2)}
    assert not v2.max_shape_distance  # backwards compatibility with v2 schema


def test_dynamic_jz_v3_gates_reject_false_positives_and_tighten_preview():
    from recognition.dynamic_jz import DEFAULT_V3_MODEL, Motion, _POINT_COUNT, _STEPS
    import numpy as np

    if not (DEFAULT_V3_MODEL / "model.json").is_file():
        pytest.skip("Fitted dynamic_jz_v3 artifact is optional.")
    v3 = DynamicModel.load(DEFAULT_V3_MODEL)
    assert {(t.label, t.hand_count) for t in v3.templates} == {("J", 2), ("Z", 1)}
    assert v3.max_shape_distance and v3.min_tip_path and v3.min_duration_ms

    # Wrong hand count: 1H J motion must be rejected instead of matching a fake clone.
    j_tpl = next(t for t in v3.templates if t.label == "J")
    d_1h_j = v3.predict(Motion(0, 1000, 25, 1, j_tpl.trajectory.copy()))
    assert d_1h_j.label is None and d_1h_j.reason != "recognized"

    # Too short duration: J template compressed to 300ms is rejected as motion_too_short.
    d_short = v3.predict(Motion(0, 300, 12, 2, j_tpl.trajectory.copy()))
    assert d_short.label is None and d_short.reason == "motion_too_short"

    # Corrupted finger handshape on identical J trajectory is rejected as handshape_mismatch.
    bad_shape = j_tpl.trajectory.copy()
    bad_shape[:, 2 * _POINT_COUNT :] += 0.55
    d_bad_shape = v3.predict(Motion(0, 1000, 25, 2, bad_shape))
    assert d_bad_shape.label is None and d_bad_shape.reason == "handshape_mismatch"

    # Straight-line raise/lower using actual J handshape must not be accepted.
    t_axis = np.linspace(0.0, 1.0, _STEPS)[:, None, None]
    for dx, dy in ((0.0, -1.5), (0.0, 1.5), (1.5, 0.0)):
        disp = np.broadcast_to(t_axis * np.array([dx, dy])[None, None, :], (_STEPS, _POINT_COUNT, 2))
        line_traj = np.concatenate((disp.reshape(_STEPS, 2 * _POINT_COUNT), j_tpl.trajectory[:, 2 * _POINT_COUNT :]), axis=1)
        assert v3.predict(Motion(0, 900, 24, 2, line_traj)).label is None

    # Preview candidate must NOT flash grey J/Z when predict() rejects the stroke.
    motion_rec = live._LiveMotion(v3, diagnostics=False)
    motion_rec.segmenter._track = 1
    motion_rec.segmenter.preview_motion = lambda: Motion(0, 1000, 25, 2, bad_shape)  # type: ignore[method-assign]
    assert motion_rec.preview_candidate() is None
    motion_rec.segmenter.preview_motion = lambda: Motion(0, 1000, 25, 2, j_tpl.trajectory.copy())  # type: ignore[method-assign]
    assert motion_rec.preview_candidate() == "J"
