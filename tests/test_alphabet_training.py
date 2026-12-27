import json

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from recognition import alphabet_training
from recognition.__main__ import main
from recognition.alphabet_data import CLASSES, PARTITIONS, ArchiveSample, FeaturePartition, RealSignData
from recognition.classifier import StaticClassifier
from recognition.live_models import LiveVocabulary, vocabulary_hand_counts
from recognition.live_recognition import (
    ALPHABET_MODEL_PATH, LEGACY_ALPHABET_MODEL_PATH, V2_ALPHABET_MODEL_PATH, V3_ALPHABET_MODEL_PATH,
    load_alphabet_model,
)
from recognition.sign_events import DYNAMIC_LETTERS, LiveSignStabilizer, SignEvent
from recognition.static_features import TWO_HAND_COLUMNS


@pytest.fixture
def feature_caches(tmp_path, monkeypatch):
    features_by_partition = {}
    calls = []
    cache = tmp_path / "features"
    for split_index, split in enumerate(PARTITIONS):
        labels = list(CLASSES) * 4 + ["A"]
        samples = tuple(
            ArchiveSample(f"{split.title()}/{label}/{row}.jpg", label, split.title(),
                          f"{split_index * len(labels) + row:064x}", 1, "NotReviewed")
            for row, label in enumerate(labels)
        )
        geometry = np.zeros((len(samples), len(TWO_HAND_COLUMNS)), dtype=np.float32)
        counts = np.zeros(len(samples), dtype=np.uint8)
        for row, label in enumerate(labels[:-1]):
            geometry[row, CLASSES.index(label)] = 1.0
            geometry[row, len(CLASSES)] = split_index
            counts[row] = 1 + row % 2
            geometry[row, -1] = counts[row] - 1
        statuses = np.asarray(["ok"] * (len(samples) - 1) + ["no_hand"])
        features_by_partition[split] = FeaturePartition(samples, geometry, counts, statuses)
        (cache / split).mkdir(parents=True)
        np.savez(cache / split / "features.npz", geometry=geometry, hands=counts, statuses=statuses)

    data = RealSignData("realsign-fixture", {split: batch.samples for split, batch in features_by_partition.items()},
                        {}, tmp_path / "Dataset.zip", "fixture-hash", {"dataset": "RealSign fixture"})
    monkeypatch.setattr(alphabet_training, "load_realsign", lambda *_: data)
    monkeypatch.setattr(alphabet_training, "extractor_identity", lambda _: {"schema": list(TWO_HAND_COLUMNS)})

    def load_partition(_, split, requested_cache, detector_model, workers):
        assert requested_cache == cache
        calls.append(split)
        return features_by_partition[split]

    monkeypatch.setattr(alphabet_training, "load_features", load_partition)
    return cache, features_by_partition, calls


def test_offline_alphabet_training_selects_on_validation_then_tests(feature_caches, tmp_path, monkeypatch, capsys):
    cache, batches, calls = feature_caches

    class CheckedForest(RandomForestClassifier):
        def fit(self, x, y):
            training = batches["training"]
            np.testing.assert_array_equal(x, training.geometry[training.usable])
            np.testing.assert_array_equal(y, np.searchsorted(CLASSES, training.labels[training.usable]))
            calls.append("fit")
            return super().fit(x, y)

    monkeypatch.setattr(alphabet_training, "RandomForestClassifier", CheckedForest)
    output = tmp_path / "static_alphabet_v1"
    assert main(["train-alphabet", "--output", str(output), "--cache", str(cache), "--workers", "1"]) == 0
    assert calls == ["training", "validation", *(["fit"] * len(alphabet_training.CANDIDATE_DEPTHS)), "testing"]
    captured = capsys.readouterr()
    report = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
    assert json.loads(captured.out) == report
    assert "Evaluating the held-out partition" in captured.err
    selection = report["model_selection"]
    assert selection["selected_max_depth"] == max(selection["candidates"], key=lambda row: row["macro_f1"])["max_depth"]
    assert report["validation"]["raw_score_diagnostics"]
    for split in ("validation", "testing"):
        evaluation = report[split]
        assert evaluation["confusion_labels"] == list(CLASSES)
        matrix = np.asarray(evaluation["confusion_matrix"])
        assert matrix.shape == (26, 26)
        assert matrix.sum() == 104
        assert matrix.trace() == evaluation["correct"]
        assert evaluation["coverage"]["status_counts"] == {"ok": 104, "no_hand": 1}
        assert evaluation["accuracy_all_images"] == evaluation["correct"] / 105
        assert evaluation["classification_report"]["J"]["support"] == 4

    model = StaticClassifier.load(output)
    assert model.classes == CLASSES and model.hand_counts == (1, 2)
    for row in batches["validation"].geometry[:2]:
        prediction = model.predict(model.columns, row)
        assert tuple(prediction.probabilities) == CLASSES
        assert prediction.probabilities[prediction.label] == max(prediction.probabilities.values())
        assert sum(prediction.probabilities.values()) == pytest.approx(1)

    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["dataset_version"] == "realsign-fixture"
    assert metadata["samples_per_class"] == dict.fromkeys(CLASSES, 4)
    assert metadata["provisional_static_classes"] == ["J", "Z"]
    assert metadata["signer_independent"] is False


def test_existing_model_directory_is_protected_before_loading_inputs(tmp_path, monkeypatch):
    prior_model = tmp_path / "model.json"
    prior_model.write_bytes(b"existing model")
    monkeypatch.setattr(alphabet_training, "load_realsign", lambda *_: pytest.fail("Opened inputs for an existing model"))
    with pytest.raises(FileExistsError, match="Choose a new model directory"):
        alphabet_training.train_alphabet(output=tmp_path)
    assert prior_model.read_bytes() == b"existing model"


def test_inconsistent_cached_hand_count_is_rejected(feature_caches):
    _, partitions, _ = feature_caches
    validation = partitions["validation"]
    validation.geometry[0, -1] = 1
    with pytest.raises(ValueError, match="Invalid geometry or detected hand counts"):
        alphabet_training._usable_rows(validation, "validation")


def test_fitted_alphabet_model_covers_all_26_letters_and_jz_gating(tmp_path):
    from PySide6.QtWidgets import QApplication
    import os
    from video_processing.text_output import TextOutput

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qapp = QApplication.instance() or QApplication([])

    assert len(CLASSES) == 26
    assert "".join(CLASSES) == "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    assert DYNAMIC_LETTERS == frozenset({"J", "Z"})
    letters_map = vocabulary_hand_counts(LiveVocabulary.LETTERS, alphabet_ready=True)
    assert set(letters_map) | DYNAMIC_LETTERS == set(CLASSES)

    if not (ALPHABET_MODEL_PATH / "model.json").is_file():
        pytest.skip("Fitted alphabet artifact is optional.")
    model = load_alphabet_model(ALPHABET_MODEL_PATH)
    assert model is not None
    assert model.classes == CLASSES
    report = json.loads((ALPHABET_MODEL_PATH / "evaluation.json").read_text(encoding="utf-8"))
    assert report["testing"]["accuracy"] >= 0.90
    per_letter = report["testing"]["classification_report"]
    for letter in CLASSES:
        assert per_letter[letter]["support"] > 0
        assert per_letter[letter]["recall"] > 0.70

    # Verify all 24 static letters stabilize and append cleanly into TextOutput, while J/Z are gated off.
    from recognition.video_analysis import FramePrediction
    out = TextOutput()
    try:
        t_ms = 0
        emitted = []
        for letter in (c for c in CLASSES if c not in DYNAMIC_LETTERS):
            stabilizer = LiveSignStabilizer(hand_counts=letters_map)
            for step in range(4):
                frame_pred = FramePrediction(
                    step, t_ms + step * 150, None, None, "ms", None,
                    letters_map[letter][0], "predicted", letter, letter, 0.99, 0.90,
                )
                ev = stabilizer.update(frame_pred)
                if ev is not None:
                    emitted.append(ev.label)
            t_ms += 1_000
        for dyn in sorted(DYNAMIC_LETTERS):
            stabilizer = LiveSignStabilizer(hand_counts=letters_map)
            for step in range(4):
                frame_pred = FramePrediction(
                    step, t_ms + step * 150, None, None, "ms", None,
                    1, "requires_motion", dyn, dyn, 0.99, 0.90,
                )
                assert stabilizer.update(frame_pred) is None
            t_ms += 1_000
        out.append_letters(emitted)
        assert out.editor.toPlainText() == "".join(c for c in CLASSES if c not in DYNAMIC_LETTERS)
    finally:
        out.deleteLater()
        qapp.processEvents()


def test_train_alphabet_v2_uses_mirroring_and_preserves_split_separation(feature_caches, tmp_path):
    cache, batches, calls = feature_caches
    output = tmp_path / "static_alphabet_v2"
    assert main([
        "train-alphabet", "--v2", "--output", str(output),
        "--cache", str(cache), "--extra-static", str(tmp_path / "missing_extra"), "--workers", "1",
    ]) == 0
    assert calls == ["training", "validation", "testing"]
    report = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
    assert report["model_version"] == "static_alphabet_v2"
    assert report["validation"]["accuracy"] == pytest.approx(1.0)
    assert report["validation"]["macro_f1"] == pytest.approx(1.0)
    assert report["testing"]["accuracy"] == pytest.approx(1.0)

    loaded = StaticClassifier.load(output)
    assert loaded.classes == CLASSES
    sample = batches["testing"].geometry[:1]
    mirrored = alphabet_training._mirror_single_hand_features(sample)
    assert mirrored.shape == sample.shape
    fx_i = TWO_HAND_COLUMNS.index("hand0.orientation.forward.0")
    assert mirrored[0, fx_i] == pytest.approx(-float(sample[0, fx_i]))


def test_train_alphabet_v3_dedups_and_cross_dataset_eval(feature_caches, tmp_path):
    cache, batches, calls = feature_caches
    v3_cache = tmp_path / "extra_v3"
    v3_cache.mkdir()
    train_batch = batches["training"]
    val_sha = batches["validation"].samples[0].sha256
    test_sha = batches["testing"].samples[0].sha256

    extra_x = train_batch.geometry[:3].copy()
    extra_y = np.asarray(["A", "B", "C"], dtype="<U1")
    extra_h = train_batch.hands[:3].copy()
    extra_s = np.asarray([val_sha, test_sha, f"{999999:064x}"])
    np.savez(v3_cache / "extra_train.npz", geometry=extra_x, labels=extra_y, hands=extra_h, sha256=extra_s)

    ak_x = train_batch.geometry[:2].copy()
    ak_y = np.asarray(["A", "B"], dtype="<U1")
    ak_s = np.asarray([f"{888881:064x}", f"{888882:064x}"])
    np.savez(v3_cache / "akrit_test.npz", geometry=ak_x, labels=ak_y, hands=train_batch.hands[:2].copy(), sha256=ak_s)

    output = tmp_path / "static_alphabet_v3"
    assert main([
        "train-alphabet", "--v3", "--output", str(output),
        "--cache", str(cache), "--extra-static", str(tmp_path / "missing_extra"),
        "--extra-v3-cache", str(v3_cache), "--workers", "1",
    ]) == 0
    assert calls == ["training", "validation", "testing"]
    report = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
    assert report["model_version"] == "static_alphabet_v3"
    assert report["extra_v3_summary"]["kept_extra_train_after_dedup"] == 1
    assert report["akrit_test"]["samples"] == 2
    assert report["testing"]["accuracy"] == pytest.approx(1.0)
    loaded = StaticClassifier.load(output)
    assert loaded.classes == CLASSES


def test_alphabet_stabilization_repetition_switching_gap_unknown_and_rollback(tmp_path, monkeypatch):
    import os
    from PySide6.QtWidgets import QApplication
    from recognition.video_analysis import FramePrediction
    from video_processing import desktop
    from video_processing.text_output import TextOutput
    import main as app_main

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qapp = QApplication.instance() or QApplication([])

    # Verify CLI rollback to v1 via --live-alphabet-model.
    seen = []
    monkeypatch.setattr(desktop, "show_desktop", lambda *, start_live, settings: seen.append(settings) or 0)
    assert app_main.main(["--live-recognition", "--live-alphabet-model", str(LEGACY_ALPHABET_MODEL_PATH)]) == 0
    assert seen[0].alphabet_model == LEGACY_ALPHABET_MODEL_PATH

    if (V3_ALPHABET_MODEL_PATH / "model.json").is_file():
        assert ALPHABET_MODEL_PATH == V3_ALPHABET_MODEL_PATH
    elif (V2_ALPHABET_MODEL_PATH / "model.json").is_file():
        assert ALPHABET_MODEL_PATH == V2_ALPHABET_MODEL_PATH

    letters_map = vocabulary_hand_counts(LiveVocabulary.LETTERS, alphabet_ready=True)
    stabilizer = LiveSignStabilizer(hand_counts=letters_map)
    out = TextOutput()
    emitted = []

    def push(idx, t_ms, label, status="predicted", hands=1, score=0.92, margin=0.30):
        ev = stabilizer.update(FramePrediction(idx, t_ms, None, None, "ms", None, hands, status, label, label, score, margin))
        if ev is not None:
            emitted.append(ev.label)
            out.append_letters([ev.label])

    try:
        # 1) Hold 'A', verify brief 80ms tracking loss preserves hold without duplicate emission.
        for i in range(4):
            push(i, i * 100, "A", hands=2)
        assert emitted == ["A"]
        assert stabilizer.update(FramePrediction(4, 380, None, None, "ms", None, 0, "no_hands", None, None, None, None)) is None
        push(5, 440, "A", hands=2)
        assert emitted == ["A"]  # duplicate prevented during continued hold

        # 2) Clear (> max_gap_ms), then repeat 'A' and switch to 'B'.
        assert stabilizer.update(FramePrediction(6, 700, None, None, "ms", None, 0, "no_hands", None, None, None, None)) is None
        for i in range(4):
            push(7 + i, 800 + i * 100, "A", hands=2)
        assert emitted == ["A", "A"]

        # 3) Unknown / low-score pose must not emit.
        assert stabilizer.update(FramePrediction(11, 1_400, None, None, "ms", None, 0, "no_hands", None, None, None, None)) is None
        for i in range(5):
            push(12 + i, 1_500 + i * 100, "K", status="low_model_score", hands=2, score=0.40)
        assert emitted == ["A", "A"]

        # 4) Switch to 'B', then test TextOutput editing actions.
        for i in range(4):
            push(17 + i, 2_100 + i * 100, "B", hands=2)
        assert out.editor.toPlainText() == "AAB"
        out.space.click()
        out.backspace.click()
        assert out.editor.toPlainText() == "AAB"
        out.backspace.click()
        assert out.editor.toPlainText() == "AA"
        out.clear.click()
        assert out.editor.toPlainText() == ""
    finally:
        out.deleteLater()
        qapp.processEvents()
