"""Regression checks for the strict 15-word curated dataset, hybrid model extensions, and word_signs_body_v4."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dataset.word_curated_v3 import (
    CURATED_V3_PROMOTIONS,
    CURATED_WHITELIST,
    _OMKAR_EQUIVALENT_MAP,
    _validate_whitelist_label,
    collect_curated_videos,
)
from dataset.word_expanded_catalog import BODY_V3_WORDS, EXPANDED_V2_DATASET
from dataset.word_import import load_entries
from recognition.word_body_features import (
    BODY_V2_FEATURES,
    FACE_V2_FEATURES,
    HAND_ACTIVE_V2_FEATURES,
    HAND_FEATURE_NAMES,
    BodyAwareFeatures,
)
from recognition.word_body_model import (
    DEFAULT_BODY_V3_MODEL,
    DEFAULT_BODY_V5_MODEL,
    DEFAULT_BODY_V6_MODEL,
    DEFAULT_BODY_V7_MODEL,
    DEFAULT_BODY_V8_MODEL,
    BodyAwareWordModel,
    ChannelExpert,
    default_body_word_model,
)
from recognition.word_body_training import _augment_training_live_windows


def test_curated_v3_strictly_locks_existing_15_word_whitelist() -> None:
    assert CURATED_WHITELIST == BODY_V3_WORDS
    assert len(CURATED_WHITELIST) == 15
    assert set(CURATED_V3_PROMOTIONS.values()) <= set(CURATED_WHITELIST) | {"OTHER"}
    assert set(_OMKAR_EQUIVALENT_MAP.values()) <= set(CURATED_WHITELIST)
    for forbidden in ("PLEASE", "YES", "NO", "WATER", "FATHER", "TEACHER"):
        with pytest.raises(ValueError, match="prohibited"):
            _validate_whitelist_label(forbidden)


def test_collect_curated_videos_excludes_unverified_omkar_folders_and_preserves_splits(tmp_path: Path) -> None:
    parent_dir = tmp_path / "parent"
    parent_dir.mkdir()
    (parent_dir / "inventory.json").write_text('{"version": 1, "entries": []}', encoding="utf-8")

    cache = tmp_path / "cache"
    for rel, content in (
        ("include_curated/Jobs/85. Student/MVI_8868.MOV", b"student-val"),
        ("include_curated/Days_and_Time/75. Yesterday/MVI_9172.MOV", b"yest-train"),
        ("omkar/HELLO_HI/hello.mp4", b"omkar-hello"),
        ("omkar/NAME/name.mp4", b"excluded-name-sign"),
        ("omkar/SORRY/sorry.mp4", b"excluded-sorry-sign"),
        ("omkar/COLLEGE_SCHOOL/school.mp4", b"excluded-class-sign"),
        ("biswajit/thank you/ty_001.mp4", b"bis-ty-1"),
        ("biswajit/yes/yes_001.mp4", b"bis-yes-other"),
    ):
        target = cache / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    # Duplicate content should be deduplicated automatically
    dup = cache / "biswajit/thank you/ty_dup.mp4"
    dup.write_bytes(b"bis-ty-1")

    collected = collect_curated_videos(cache, parent=parent_dir)
    labels = [v.annotation.label for v in collected]
    sources = {v.source for v in collected}
    assert set(labels) <= set(CURATED_WHITELIST) | {"OTHER"}
    members = {v.annotation.video_id for v in collected}
    assert "NAME/name.mp4" not in members
    assert "SORRY/sorry.mp4" not in members
    assert "COLLEGE_SCHOOL/school.mp4" not in members
    assert "HELLO_HI/hello.mp4" in members
    assert len([v for v in collected if v.source == "biswajit_isl" and v.annotation.label == "THANK YOU"]) == 1
    assert any(v.annotation.label == "OTHER" and v.source == "biswajit_isl" for v in collected)
    assert all(v.annotation.official_split == "training" for v in collected if v.source == "omkar_isl")
    assert sources == {"include", "omkar_isl", "biswajit_isl"}


def test_channel_expert_quad_proto_roundtrip_and_v3_legacy_compat() -> None:
    classes = ("HELLO", "FOOD", "OTHER")
    feat_names = ("f0", "f1", "f2")
    expert = ChannelExpert(
        name="hands",
        feature_names=feat_names,
        classes=classes,
        mean=np.zeros(3),
        scale=np.ones(3),
        coef=np.array([[1.0, 0.0, 0.0, 0.1, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.1, 0.0], [-1.0, -1.0, 0.0, 0.0, 0.0, 0.1]]),
        intercept=np.zeros(3),
        prototypes={"HELLO": np.array([[1.0, 0.0, 0.0]]), "FOOD": np.array([[0.0, 1.0, 0.0]]), "OTHER": np.array([[-1.0, -1.0, 0.0]])},
        weight=1.2,
        quad_scale=0.2,
        proto_weight=1.5,
        proto_gamma=2.0,
    )
    doc = expert.document()
    loaded = ChannelExpert.from_document(doc)
    lp1, ood1 = expert.evaluate(np.array([0.8, 0.1, 0.0]), classes)
    lp2, ood2 = loaded.evaluate(np.array([0.8, 0.1, 0.0]), classes)
    assert lp1 == pytest.approx(lp2)
    assert ood1 == pytest.approx(ood2)

    # Legacy v1-v3 expert serialization omits quad_scale and proto_weight
    legacy_doc = ChannelExpert(
        name="hands",
        feature_names=feat_names,
        classes=classes,
        mean=np.zeros(3),
        scale=np.ones(3),
        coef=np.eye(3),
        intercept=np.zeros(3),
        prototypes={"HELLO": np.array([[1.0, 0.0, 0.0]])},
    ).document()
    assert "quad_scale" not in legacy_doc
    assert "proto_weight" not in legacy_doc
    legacy = ChannelExpert.from_document(legacy_doc)
    assert legacy.quad_scale == 0.0
    assert legacy.proto_weight == 0.0


def _synthetic_hybrid_model(*, spatial_corroborated: bool) -> BodyAwareWordModel:
    classes = ("HELLO", "FOOD", "STUDENT", "OTHER")
    labels = ("HELLO", "FOOD", "STUDENT")
    ha = ChannelExpert(
        name="hands",
        feature_names=HAND_ACTIVE_V2_FEATURES,
        classes=classes,
        mean=np.zeros(len(HAND_ACTIVE_V2_FEATURES)),
        scale=np.ones(len(HAND_ACTIVE_V2_FEATURES)),
        coef=np.eye(len(classes), len(HAND_ACTIVE_V2_FEATURES)),
        intercept=np.zeros(len(classes)),
        prototypes={c: np.eye(1, len(HAND_ACTIVE_V2_FEATURES), k=idx) for idx, c in enumerate(classes)},
        weight=1.0,
    )
    fa = ChannelExpert(
        name="face",
        feature_names=FACE_V2_FEATURES,
        classes=classes,
        mean=np.zeros(len(FACE_V2_FEATURES)),
        scale=np.ones(len(FACE_V2_FEATURES)),
        coef=np.eye(len(classes), len(FACE_V2_FEATURES)),
        intercept=np.zeros(len(classes)),
        prototypes={c: np.eye(1, len(FACE_V2_FEATURES), k=idx) for idx, c in enumerate(classes)},
        weight=1.3,
    )
    bo = ChannelExpert(
        name="body",
        feature_names=BODY_V2_FEATURES,
        classes=classes,
        mean=np.zeros(len(BODY_V2_FEATURES)),
        scale=np.ones(len(BODY_V2_FEATURES)),
        coef=np.eye(len(classes), len(BODY_V2_FEATURES)),
        intercept=np.zeros(len(classes)),
        prototypes={c: np.eye(1, len(BODY_V2_FEATURES), k=idx) for idx, c in enumerate(classes)},
        weight=1.2,
    )
    return BodyAwareWordModel(
        labels=labels,
        hand_active_expert=ha,
        hand_pair_expert=None,
        face_expert=fa,
        body_expert=bo,
        min_confidence=dict.fromkeys(labels, 0.50),
        max_ood=dict.fromkeys(labels, 2.0),
        default_min_confidence=0.50,
        default_max_ood=2.0,
        word_margin=0.06,
        other_margin=0.06,
        spatial_corroborated=spatial_corroborated,
    )


def _features_from_parts(
    hand_vec: np.ndarray,
    face_vec: np.ndarray,
    body_vec: np.ndarray,
    *,
    start_ms: int = 0,
    end_ms: int = 1200,
) -> BodyAwareFeatures:
    values = {}
    for k, v in zip(HAND_ACTIVE_V2_FEATURES, hand_vec, strict=True):
        values[k] = float(v)
    for k, v in zip(FACE_V2_FEATURES, face_vec, strict=True):
        values[k] = float(v)
    for k, v in zip(BODY_V2_FEATURES, body_vec, strict=True):
        values[k] = float(v)
    hv = np.zeros(len(HAND_FEATURE_NAMES), dtype=float)
    hv[HAND_FEATURE_NAMES.index("excursion_palm")] = 0.65
    return BodyAwareFeatures(
        start_ms=start_ms,
        end_ms=end_ms,
        duration_ms=end_ms - start_ms,
        hand_count=1,
        active_hand_count=1,
        frames=24,
        hand_coverage=1.0,
        face_coverage=1.0,
        body_coverage=1.0,
        chest_coverage=1.0,
        two_hand_coverage=0.0,
        elbows_coverage=1.0,
        hand_vector=hv,
        face_vector=None,
        body_vector=None,
        named_features=values,
    )


def test_spatial_corroborated_blocks_static_other_food_hallucinations_and_rescues_active_hello() -> None:
    model = _synthetic_hybrid_model(spatial_corroborated=True)

    # Case 1: Static/neutral hand (hands -> OTHER strongly), face+body favor FOOD -> MUST block!
    h_other = np.zeros(len(HAND_ACTIVE_V2_FEATURES))
    h_other[3] = 3.5  # index 3 is OTHER
    f_food = np.zeros(len(FACE_V2_FEATURES))
    f_food[1] = 2.8  # FOOD
    b_food = np.zeros(len(BODY_V2_FEATURES))
    b_food[1] = 2.8  # FOOD
    dec_block = model.predict_features(_features_from_parts(h_other, f_food, b_food))
    assert dec_block.label is None
    assert dec_block.reason in ("word_modality_disagreement", "word_control_match")

    # Case 2: Active HELLO confused with STUDENT in hands alone, while face+body both confirm HELLO -> MUST recognize!
    h_stu = np.zeros(len(HAND_ACTIVE_V2_FEATURES))
    h_stu[0] = 0.25  # small HELLO signal (low OOD, non-OTHER)
    h_stu[2] = 0.90  # STUDENT wave handshape
    h_stu[3] = -2.0  # clearly NOT OTHER
    f_hello = np.zeros(len(FACE_V2_FEATURES))
    f_hello[0] = 3.2  # HELLO
    b_hello = np.zeros(len(BODY_V2_FEATURES))
    b_hello[0] = 3.2  # HELLO
    dec_ok = model.predict_features(_features_from_parts(h_stu, f_hello, b_hello))
    assert dec_ok.label == "HELLO"
    assert dec_ok.reason == "recognized"


def test_augment_training_live_windows_deduplicates_isolated_span() -> None:
    iso = _features_from_parts(
        np.zeros(len(HAND_ACTIVE_V2_FEATURES)),
        np.zeros(len(FACE_V2_FEATURES)),
        np.zeros(len(BODY_V2_FEATURES)),
        start_ms=100,
        end_ms=1100,
    )
    live_dup = _features_from_parts(
        np.zeros(len(HAND_ACTIVE_V2_FEATURES)),
        np.zeros(len(FACE_V2_FEATURES)),
        np.zeros(len(BODY_V2_FEATURES)),
        start_ms=100,
        end_ms=1100,
    )
    live_distinct = _features_from_parts(
        np.zeros(len(HAND_ACTIVE_V2_FEATURES)),
        np.zeros(len(FACE_V2_FEATURES)),
        np.zeros(len(BODY_V2_FEATURES)),
        start_ms=100,
        end_ms=900,
    )
    trials = [{"label": "HELLO", "isolated_features": iso, "live_windows": [(100, 1100, "held", live_dup), (100, 900, "held", live_distinct)]}]
    aug = _augment_training_live_windows(trials)
    assert len(aug) == 2
    assert aug[0]["isolated_features"].end_ms == 1100
    assert aug[1]["isolated_features"].end_ms == 900


def test_default_word_model_remains_v3_and_local_v4_candidate_valid_when_present() -> None:
    if (DEFAULT_BODY_V8_MODEL / "model.json").is_file():
        assert default_body_word_model() == DEFAULT_BODY_V8_MODEL
    elif (DEFAULT_BODY_V7_MODEL / "model.json").is_file():
        assert default_body_word_model() == DEFAULT_BODY_V7_MODEL
    elif (DEFAULT_BODY_V6_MODEL / "model.json").is_file():
        assert default_body_word_model() == DEFAULT_BODY_V6_MODEL
    elif (DEFAULT_BODY_V5_MODEL / "model.json").is_file():
        assert default_body_word_model() == DEFAULT_BODY_V5_MODEL
    elif (DEFAULT_BODY_V3_MODEL / "model.json").is_file():
        assert default_body_word_model() == DEFAULT_BODY_V3_MODEL

    v4_dir = Path("model/trained/word_signs_body_v4")
    if not (v4_dir / "model.json").is_file():
        pytest.skip("Local word_signs_body_v4 candidate artifact is not built in this checkout.")

    v4_model = BodyAwareWordModel.load(v4_dir)
    assert v4_model.labels == BODY_V3_WORDS
    assert len(v4_model.labels) == 15

    eval_path = v4_dir / "evaluation.json"
    eval_doc = json.loads(eval_path.read_text(encoding="utf-8"))
    assert tuple(eval_doc["target_words"]) == BODY_V3_WORDS
    assert eval_doc["dataset_stats"]["split_counts"]["training"] == 682
    assert eval_doc["dataset_stats"]["split_counts"]["validation"] == 198
    assert eval_doc["dataset_stats"]["split_counts"]["testing"] == 199
    assert eval_doc["validation_isolated"]["accuracy"] >= 0.85
    assert eval_doc["testing_isolated"]["accuracy"] >= 0.75
    assert "media_benchmark_testing" in eval_doc

    # Verify dataset integrity when processed curated inventory is present locally
    curated_inv = Path("dataset/processed/words_online_v3_curated/inventory.json")
    if curated_inv.is_file() and EXPANDED_V2_DATASET.is_dir():
        cur_entries = load_entries(curated_inv.parent)
        split_groups: dict[str, set[str]] = {"training": set(), "validation": set(), "testing": set()}
        for e in cur_entries:
            grp = e.video.annotation.recording_group
            if grp and not e.excluded and e.split in split_groups:
                split_groups[e.split].add(f"{e.video.source}:{grp}")
        assert not (split_groups["training"] & split_groups["validation"])
        assert not (split_groups["training"] & split_groups["testing"])
        assert not (split_groups["validation"] & split_groups["testing"])
