"""Tests for the expanded 15-word CC-BY-4.0 body-aware Word Mode vocabulary (word_signs_body_v3)."""

import json
from dataclasses import replace
from pathlib import Path
from threading import Event
from zipfile import ZipFile

import numpy as np
import pytest

from dataset.word_expanded_catalog import (
    BODY_V3_WORDS,
    CANDIDATE_EXPANDED_WORDS,
    EXCLUDED_CANDIDATE_WORDS,
    EXISTING_SIX_WORDS,
    V3_LABEL_PROMOTIONS,
    expanded_include_annotations,
)
from dataset.word_holistic import HOLISTIC_CACHE
from dataset.word_sources import _amrita_annotation
from recognition.dynamic_jz import DEFAULT_MODEL as DEFAULT_DYNAMIC_MODEL, LETTERS as DYNAMIC_LETTERS
from recognition.live_models import LiveVocabulary, load_alphabet_model
from recognition.live_recognition import ALPHABET_MODEL_PATH, LiveCameraSettings, LiveMode, LiveUpdate
from recognition.sign_events import ALPHABET_LABELS, SignEvent
from recognition.word_body_features import (
    BODY_V2_FEATURES,
    BodyAwareFeatures,
    FACE_V2_FEATURES,
    HAND_ACTIVE_V2_FEATURES,
)
from recognition.word_body_model import (
    BodyAwareWordModel,
    ChannelExpert,
    DEFAULT_BODY_V2_MODEL,
    DEFAULT_BODY_V3_MODEL,
    DEFAULT_BODY_V5_MODEL,
    DEFAULT_BODY_V6_MODEL,
    DEFAULT_BODY_V7_MODEL,
    DEFAULT_BODY_V8_MODEL,
    DEFAULT_BODY_WORD_MODEL,
    default_body_word_model,
)
from recognition.word_expanded_training import OUTPUT as V5_WORD_MODEL
from recognition.word_recognition import WordModel
from tests.test_live_window import window  # noqa: F401
from tests.test_recorded_video_window import app, wait_until  # noqa: F401
from tests.test_text_output import SpeechStub
from video_processing import live_window
from video_processing import text_output as text_output_mod


def _make_synthetic_expanded_model(labels: tuple[str, ...]) -> BodyAwareWordModel:
    def expert(name: str, feature_names: tuple[str, ...], weight: float) -> ChannelExpert:
        classes = (*labels, "OTHER")
        n = len(feature_names)
        coef = np.zeros((len(classes), n), dtype=float)
        intercept = np.zeros(len(classes), dtype=float)
        protos = {}
        for i, lbl in enumerate(labels):
            v = np.zeros(n, dtype=float)
            v[i % n] = 3.5
            v[(i + 3) % n] = 2.0
            coef[i] = v
            protos[lbl] = (v / 3.5)[None, :]
        coef[-1, -1] = 3.0
        return ChannelExpert(
            name=name,
            feature_names=feature_names,
            classes=classes,
            mean=np.zeros(n, dtype=float),
            scale=np.ones(n, dtype=float),
            coef=coef,
            intercept=intercept,
            prototypes=protos,
            weight=weight,
        )

    return BodyAwareWordModel(
        labels=labels,
        hand_active_expert=expert("hands", HAND_ACTIVE_V2_FEATURES, 2.5),
        hand_pair_expert=None,
        face_expert=expert("face", FACE_V2_FEATURES, 1.0),
        body_expert=expert("body", BODY_V2_FEATURES, 1.0),
        min_confidence=dict.fromkeys(labels, 0.45),
        max_ood=dict.fromkeys(labels, 3.0),
        word_margin=0.06,
        other_margin=0.06,
    )


def _feature_for(named: dict[str, float]) -> BodyAwareFeatures:
    return BodyAwareFeatures(
        start_ms=0,
        end_ms=950,
        duration_ms=950,
        hand_count=1,
        active_hand_count=1,
        frames=24,
        hand_coverage=1.0,
        face_coverage=1.0,
        body_coverage=1.0,
        chest_coverage=1.0,
        two_hand_coverage=0.0,
        elbows_coverage=1.0,
        hand_vector=np.array([named[k] for k in HAND_ACTIVE_V2_FEATURES], dtype=float),
        face_vector=None,
        body_vector=None,
        named_features=named,
    )


def test_expanded_vocabulary_mapping_and_amrita_signer_annotations(tmp_path):
    assert len(BODY_V3_WORDS) == 15
    assert set(EXISTING_SIX_WORDS) <= set(BODY_V3_WORDS)
    assert set(BODY_V3_WORDS) < set(CANDIDATE_EXPANDED_WORDS)
    assert set(CANDIDATE_EXPANDED_WORDS) - set(BODY_V3_WORDS) == set(EXCLUDED_CANDIDATE_WORDS)
    assert V3_LABEL_PROMOTIONS[("include", "goodmorning")] == "GOOD MORNING"
    assert V3_LABEL_PROMOTIONS[("amrita", "welcome")] == "WELCOME"

    # Explicit Amrita signer handles must map consistently into source-specific group hashes.
    m1 = _amrita_annotation("sign project/18.drinking/krishnarajdrink1.mp4", {"18.drinking": "DRINK"})
    m2 = _amrita_annotation("sign project/7.goodmorning/krish3narajgm1.mp4", {"7.goodmorning": "GOOD MORNING"})
    m3 = _amrita_annotation("sign project/40.tommorow/manideeptomorrow2.mp4", {"40.tommorow": "TOMORROW"})
    m4 = _amrita_annotation("sign project/7.goodmorning/nachikethgoodmorn1.mp4", {"7.goodmorning": "GOOD MORNING"})
    m5 = _amrita_annotation("sign project/16.eat/0403eat1.mp4", {"16.eat": "FOOD"})
    assert all(m is not None and m.official_split is None for m in (m1, m2, m3, m4, m5))
    assert m1.recording_group == m2.recording_group  # krishnaraj == krish3naraj alias
    assert len({m1.recording_group, m3.recording_group, m4.recording_group, m5.recording_group}) == 4

    idx = tmp_path / "indexes"
    idx.mkdir()
    (idx / "label_map_include.json").write_text(json.dumps({
        "howareyou": 49, "goodafternoon": 52, "goodnight": 54, "family": 68,
        "house": 19, "school": 24, "hospital": 30, "doctor": 87,
    }), encoding="utf-8")
    (idx / "include_train.txt").write_text("People/68. Family/MVI_0001.MOV\n", encoding="utf-8")
    (idx / "include_val.txt").write_text("Places/24. School/MVI_0002.MOV\n", encoding="utf-8")
    (idx / "include_test.txt").write_text("Jobs/87. Doctor/MVI_0003.MOV\n", encoding="utf-8")
    ann_map = expanded_include_annotations(tmp_path, indexes=idx)
    assert ann_map["People/68. Family/MVI_0001.MOV"].label == "FAMILY"
    assert ann_map["Places/24. School/MVI_0002.MOV"].official_split == "validation"
    assert ann_map["Jobs/87. Doctor/MVI_0003.MOV"].official_split == "testing"


def test_body_v3_predictions_rejections_and_existing_six_words():
    model = _make_synthetic_expanded_model(BODY_V3_WORDS)
    all_cols = (*HAND_ACTIVE_V2_FEATURES, *FACE_V2_FEATURES, *BODY_V2_FEATURES)

    # New everyday class and preserved starter word both classify cleanly when modalities agree.
    for word in ("HELLO", "THANK YOU", "HELP", "SORRY", "WELCOME", "FAMILY", "STUDENT", "WORK", "FOOD", "DRINK", "NIGHT"):
        i = BODY_V3_WORDS.index(word)
        named = dict.fromkeys(all_cols, 0.0) | {"excursion_palm": 1.6}
        for cols in (HAND_ACTIVE_V2_FEATURES, FACE_V2_FEATURES, BODY_V2_FEATURES):
            named[cols[i % len(cols)]] = 2.6
            named[cols[(i + 3) % len(cols)]] = 1.6
        dec = model.predict_features(_feature_for(named))
        assert dec.label == word and dec.reason == "recognized"

    # Unknown pose / control vector must be rejected.
    ctrl = dict.fromkeys(all_cols, 0.0) | {"excursion_palm": 1.6}
    for cols in (HAND_ACTIVE_V2_FEATURES, FACE_V2_FEATURES, BODY_V2_FEATURES):
        ctrl[cols[-1]] = 3.5
    unk = model.predict_features(_feature_for(ctrl))
    assert unk.label is None and unk.reason in {"word_control_match", "word_unknown", "word_modality_disagreement"}

    # Modality disagreement between hands and face/body rejects ambiguous overlap.
    conflict = dict.fromkeys(all_cols, 0.0) | {"excursion_palm": 1.6}
    conflict[HAND_ACTIVE_V2_FEATURES[BODY_V3_WORDS.index("SCHOOL")]] = 3.5
    conflict[FACE_V2_FEATURES[BODY_V3_WORDS.index("THANK YOU")]] = 3.5
    conflict[BODY_V2_FEATURES[BODY_V3_WORDS.index("THANK YOU")]] = 3.5
    amb = model.predict_features(_feature_for(conflict))
    assert amb.label is None and amb.reason in {"word_modality_disagreement", "word_ambiguous", "word_unknown"}


def test_published_body_v3_model_artifacts_evaluation_and_rollbacks():
    if not (DEFAULT_BODY_V3_MODEL / "model.json").is_file():
        pytest.skip("Local word_signs_body_v3 model artifact is not fitted in this workspace.")

    expected_default = (
        DEFAULT_BODY_V8_MODEL if (DEFAULT_BODY_V8_MODEL / "model.json").is_file() else
        DEFAULT_BODY_V7_MODEL if (DEFAULT_BODY_V7_MODEL / "model.json").is_file() else
        DEFAULT_BODY_V6_MODEL if (DEFAULT_BODY_V6_MODEL / "model.json").is_file() else
        DEFAULT_BODY_V5_MODEL if (DEFAULT_BODY_V5_MODEL / "model.json").is_file() else
        DEFAULT_BODY_V3_MODEL
    )
    assert default_body_word_model() == expected_default
    if (DEFAULT_BODY_V5_MODEL / "model.json").is_file():
        assert len(WordModel.load(DEFAULT_BODY_V5_MODEL).labels) == 17
    loaded_v3 = WordModel.load(DEFAULT_BODY_V3_MODEL)
    assert isinstance(loaded_v3, BodyAwareWordModel)
    assert loaded_v3.labels == BODY_V3_WORDS
    assert set(EXISTING_SIX_WORDS) <= set(loaded_v3.labels)

    # All previous rollback models remain loadable and intact.
    assert WordModel.load(DEFAULT_BODY_V2_MODEL).labels == EXISTING_SIX_WORDS
    assert len(WordModel.load(DEFAULT_BODY_WORD_MODEL).labels) == 4
    if (V5_WORD_MODEL / "model.json").is_file():
        assert len(WordModel.load(V5_WORD_MODEL).labels) == 4

    ev = json.loads((DEFAULT_BODY_V3_MODEL / "evaluation.json").read_text(encoding="utf-8"))
    assert ev["dataset_stats"]["vocabulary_size"] == 15
    assert ev["testing_isolated"]["false_accepts_other"] == 0
    assert ev["testing_live_replay"]["false_accepts_other"] == 0
    assert ev["testing_isolated"]["macro_f1"] >= 0.75
    for expected_word in ("SORRY", "WELCOME", "FAMILY", "STUDENT", "WORK", "FOOD", "DRINK", "NIGHT"):
        assert ev["testing_isolated"]["per_word"][expected_word]["correct"] >= 2
    assert "body_v2_comparison_shared_6words" in ev
    assert ev["body_v2_comparison_shared_6words"]["v2_isolated"]["false_accepts_other"] == 0


def test_sentence_builder_duplicate_suppression_alphabet_jz_and_tts_with_expanded_words(window, monkeypatch):  # noqa: F811
    # Verify alphabet A-Z static and J/Z dynamic models stay completely untouched.
    if (ALPHABET_MODEL_PATH / "model.json").is_file():
        static_alpha = load_alphabet_model(ALPHABET_MODEL_PATH)
        assert static_alpha.classes == ALPHABET_LABELS
    if (DEFAULT_DYNAMIC_MODEL / "model.json").is_file():
        assert DYNAMIC_LETTERS == ("J", "Z")

    speech = SpeechStub()
    monkeypatch.setattr(text_output_mod, "_windows_speech", lambda _: speech)
    second_word = Event()

    def run(settings, stop, publish):
        img = np.full((48, 64, 3), 90, dtype=np.uint8)
        if settings.mode is LiveMode.ALPHABET:
            for i, letter in enumerate(("H", "I")):
                ev = SignEvent(letter, i * 400, i * 400 + 250, 250, 7, 250, 0.92, 1)
                publish(LiveUpdate(img, ev.end_ms, 1, letter, ev, "stable", 29.0, 8.0, current_model_score=0.92))
        else:
            e1 = SignEvent("FAMILY", 200, 1_100, 900, 18, 900, None, 2)
            publish(LiveUpdate(img, 1_120, 2, "FAMILY", e1, "stable", 30.0, 10.0, confidence=0.84,
                               supported_labels=BODY_V3_WORDS, body_aware_active=True))
            # Duplicate continuous frame of the same confirmed event must not double-append.
            publish(LiveUpdate(img, 1_160, 2, "FAMILY", e1, "stable", 30.0, 10.0, confidence=0.84,
                               supported_labels=BODY_V3_WORDS, body_aware_active=True))
            if second_word.wait(3):
                e2 = SignEvent("FOOD", 2_000, 2_850, 850, 17, 850, None, 1)
                publish(LiveUpdate(img, 2_900, 1, "FOOD", e2, "stable", 30.0, 10.0, confidence=0.81,
                                   supported_labels=BODY_V3_WORDS, body_aware_active=True))
        stop.wait(3)

    monkeypatch.setattr(live_window, "run_live_camera", run)
    page = window.live
    assert page.vocabulary.findData(LiveVocabulary.LETTERS.value) >= 0

    page.start.click()
    wait_until(lambda: page.text_output.editor.toPlainText() == "HI")
    page.stop.click()
    wait_until(lambda: not page.busy)

    page.mode_selector.setCurrentIndex(page.mode_selector.findData("word"))
    page.start.click()
    wait_until(lambda: page.text_output.editor.toPlainText() == "HI FAMILY")
    assert "Fitted words (15)" in page.motion_status.text() and "FOOD" in page.motion_status.text()
    second_word.set()
    wait_until(lambda: page.text_output.editor.toPlainText() == "HI FAMILY FOOD")

    page.text_output.speak_button.click()
    assert speech.spoken[-1] == "HI FAMILY FOOD"
    assert not page.text_output.speak_button.isEnabled() and page.text_output.stop_button.isEnabled()
    page.text_output.stop_button.click()
    speech.finish()
    assert page.text_output.speak_button.isEnabled()
    page.stop.click()
    wait_until(lambda: not page.busy)
