"""Fit an offline RealSign A-Z forest on the pinned numerical partitions."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from config.paths import model_path
from config.settings import HAND_MODEL_PATH
from dataset.manifest import file_digest
from recognition.alphabet_data import (
    CLASSES, DEFAULT_ARCHIVE, DEFAULT_CACHE, DEFAULT_DATASET, HAND_COUNTS,
    FeaturePartition, extractor_identity, load_features, load_realsign,
)
from recognition.static_features import FEATURE_COLUMNS, TWO_HAND_COLUMNS, read_feature_rows
from recognition.training import DEFAULT_SEED, write_static_model
from utils.artifacts import staged_output

DEFAULT_MODEL = model_path("trained", "static_alphabet_v1")
DEFAULT_V2_MODEL = model_path("trained", "static_alphabet_v2")
DEFAULT_V3_MODEL = model_path("trained", "static_alphabet_v3")
DEFAULT_EXTRA_STATIC = Path("dataset/processed/alphabet_static")
DEFAULT_EXTRA_V3_CACHE = Path("dataset/processed/alphabet_online_v3_features")
_EXTRA_STATIC_SOURCES = ("multimodal", "islan")
CANDIDATE_DEPTHS = (12, 20, None)
PROVISIONAL_CLASSES = ("J", "Z")
_PURE_1H_MAX_2H_FRACTION = 0.05
_MIRROR_FLIP_INDICES = tuple(
    index for index, column in enumerate(FEATURE_COLUMNS)
    if (".normalized_landmarks." in column and column.endswith(".x"))
    or column in (
        "hand0.orientation.across.0",
        "hand0.orientation.forward.0",
        "hand0.orientation.normal.1",
        "hand0.orientation.normal.2",
    )
    or column.endswith(".direction_in_palm.2")
)
_MIRROR_FX_INDEX = FEATURE_COLUMNS.index("hand0.orientation.forward.0")
_MIRROR_FY_INDEX = FEATURE_COLUMNS.index("hand0.orientation.forward.1")
_MIRROR_ROLL_INDEX = FEATURE_COLUMNS.index("hand0.orientation.roll_deg")
LIMITATIONS = (
    "Scores measure agreement with RealSign publisher labels. Most images lack manual ISL form verification.",
    "Exact hashes are disjoint. Signer identity and cross-partition near-duplicate overlap are unverified.",
    "J and Z are provisional still-image classes. The model has no motion input.",
    "The classifier is closed-set and its scores are uncalibrated. Unknown-pose handling is separate.",
)


def _usable_rows(batch: FeaturePartition, name: str) -> tuple[np.ndarray, np.ndarray]:
    usable = batch.usable
    features, labels = batch.geometry[usable], batch.labels[usable]
    hands = batch.hands[usable]
    if not len(labels):
        raise ValueError(f"No usable RealSign features in {name}.")
    if (not np.isfinite(features).all() or not np.isin(hands, HAND_COUNTS).all()
            or not np.array_equal(features[:, -1], hands - 1)
            or features[hands == 1, len(FEATURE_COLUMNS):-1].any()):
        raise ValueError(f"Invalid geometry or detected hand counts in the {name} cache.")
    return features, labels


def _metrics(batch: FeaturePartition, labels: np.ndarray, predicted: np.ndarray) -> dict:
    coverage = batch.coverage()
    correct = int(np.count_nonzero(labels == predicted))
    macro_f1 = float(f1_score(labels, predicted, labels=CLASSES, average="macro", zero_division=0))
    return {
        "accuracy": correct / len(labels),
        "accuracy_all_images": correct / coverage["input_images"],
        "macro_f1": macro_f1,
        "correct": correct,
        "coverage": coverage,
        "classification_report": classification_report(
            labels, predicted, labels=CLASSES, output_dict=True, zero_division=0,
        ),
        "confusion_labels": list(CLASSES),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=CLASSES).tolist(),
    }


def _mirror_single_hand_features(features: np.ndarray) -> np.ndarray:
    """Horizontally mirror already-normalized single-hand static geometry."""
    if not len(features):
        return features.copy()
    mirrored = features.copy()
    mirrored[:, _MIRROR_FLIP_INDICES] = -mirrored[:, _MIRROR_FLIP_INDICES]
    fx = mirrored[:, _MIRROR_FX_INDEX]
    fy = mirrored[:, _MIRROR_FY_INDEX]
    valid_roll = np.hypot(fx, fy) > 1e-9
    mirrored[valid_roll, _MIRROR_ROLL_INDEX] = np.degrees(np.arctan2(fy[valid_roll], fx[valid_roll]))
    return mirrored


def _load_extra_static_samples(
    extra_static: Path | None, non_train_hashes: frozenset[str],
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Load accepted non-RealSign CC-BY-4.0 static alphabet rows if present locally."""
    if extra_static is None:
        return np.empty((0, len(TWO_HAND_COLUMNS)), dtype=np.float32), np.empty(0, dtype="<U1"), {}
    manifest = extra_static / "samples.jsonl"
    features_csv = extra_static / "technical" / "static" / "features.csv"
    if not manifest.is_file() or not features_csv.is_file():
        return np.empty((0, len(TWO_HAND_COLUMNS)), dtype=np.float32), np.empty(0, dtype="<U1"), {}

    class_set = set(CLASSES)
    accepted: dict[str, dict] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if (
            row.get("dataset") in _EXTRA_STATIC_SOURCES
            and row.get("status") == "accepted"
            and row.get("label") in class_set
            and row.get("sha256") not in non_train_hashes
        ):
            accepted[row["sample_id"]] = row
    if not accepted:
        return np.empty((0, len(TWO_HAND_COLUMNS)), dtype=np.float32), np.empty(0, dtype="<U1"), {}

    csv_rows = read_feature_rows(features_csv, HAND_COUNTS)
    rows_x = []
    rows_y = []
    source_counts: Counter[str] = Counter()
    for sample_id, row in accepted.items():
        if sample_id not in csv_rows:
            continue
        rows_x.append(csv_rows[sample_id][1])
        rows_y.append(row["label"])
        source_counts[f"{row['dataset']}:{row.get('license', 'unknown')}"] += 1
    if not rows_x:
        return np.empty((0, len(TWO_HAND_COLUMNS)), dtype=np.float32), np.empty(0, dtype="<U1"), {}
    return np.asarray(rows_x, dtype=np.float32), np.asarray(rows_y), dict(sorted(source_counts.items()))


class _BlendedExtraTrees:
    """Uniform tree ensemble combining diverse ExtraTrees training views."""

    def __init__(self, forests: tuple[ExtraTreesClassifier, ...]) -> None:
        self.forests = forests
        self.classes_ = forests[0].classes_
        self.estimators_ = [tree for forest in forests for tree in forest.estimators_]

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        total_trees = len(self.estimators_)
        weighted = sum(
            forest.predict_proba(features) * (len(forest.estimators_) / total_trees)
            for forest in self.forests
        )
        return np.asarray(weighted, dtype=np.float64)

    def get_params(self) -> dict:
        return {
            "estimator": "ExtraTreesEnsemble",
            "total_trees": len(self.estimators_),
            "subforests": [
                {
                    "n_estimators": len(forest.estimators_),
                    "max_depth": forest.max_depth,
                    "max_features": forest.max_features,
                    "min_samples_leaf": forest.min_samples_leaf,
                    "class_weight": forest.class_weight,
                    "random_state": forest.random_state,
                }
                for forest in self.forests
            ],
        }


def _select_forest(train_x: np.ndarray, train_y: np.ndarray, val_x: np.ndarray, val_y: np.ndarray,
                   seed: int, workers: int) -> tuple[RandomForestClassifier, np.ndarray, dict]:
    classes = np.asarray(CLASSES)
    encoded = np.searchsorted(classes, train_y)
    candidates = []
    best_score = -1.0
    for depth in CANDIDATE_DEPTHS:
        print(f"Fitting Random Forest with max_depth={depth}.", flush=True)
        forest = RandomForestClassifier(
            n_estimators=96, max_depth=depth, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced", random_state=seed, n_jobs=workers,
        ).fit(train_x, encoded)
        scores = forest.predict_proba(val_x)
        predicted = classes[scores.argmax(axis=1)]
        macro_f1 = float(f1_score(val_y, predicted, labels=CLASSES, average="macro", zero_division=0))
        candidates.append({"max_depth": depth, "macro_f1": macro_f1, "accuracy": float((val_y == predicted).mean())})
        if macro_f1 > best_score:
            best_score = macro_f1
            selected, selected_scores = forest, scores
    selection = {
        "criterion": "validation macro F1",
        "tie_break": "prefer the first listed depth",
        "candidates": candidates,
        "selected_max_depth": selected.max_depth,
    }
    return selected, selected_scores, selection


def _score_cutoffs(scores: np.ndarray, correct: np.ndarray) -> list[dict]:
    """Measure validation retention for raw scores on known-label inputs."""
    best = scores.max(axis=1)
    diagnostics = []
    for cutoff in (0.60, 0.75, 0.90):
        keep = best >= cutoff
        retained = int(keep.sum())
        diagnostics.append({
            "min_model_score": cutoff,
            "retained": retained,
            "retained_fraction": retained / len(best),
            "accuracy_among_retained": int(correct[keep].sum()) / retained if retained else None,
        })
    return diagnostics


def train_alphabet(*, dataset: Path = DEFAULT_DATASET, archive: Path = DEFAULT_ARCHIVE,
                   cache: Path = DEFAULT_CACHE, output: Path = DEFAULT_MODEL,
                   seed: int = DEFAULT_SEED, workers: int = 6, detector_model: Path = HAND_MODEL_PATH) -> dict:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new model directory: {output}.")
    if not 0 <= seed < 2**32 or workers < 1:
        raise ValueError("Use a seed between 0 and 4294967295 and a positive worker count.")
    data = load_realsign(dataset, archive)
    training = _load_realsign_partition_for_v3(data, "training", cache, detector_model, workers)
    validation = _load_realsign_partition_for_v3(data, "validation", cache, detector_model, workers)
    train_x, train_y = _usable_rows(training, "training")
    val_x, val_y = _usable_rows(validation, "validation")
    counts = Counter(train_y.tolist())
    missing = [label for label in CLASSES if not counts[label]]
    if missing:
        raise ValueError(f"Training has no usable features for {', '.join(missing)}.")

    model, scores, selection = _select_forest(train_x, train_y, val_x, val_y, seed, workers)
    val_predicted = np.asarray(CLASSES)[scores.argmax(axis=1)]
    validation_report = _metrics(validation, val_y, val_predicted)
    validation_report["raw_score_diagnostics"] = _score_cutoffs(scores, val_y == val_predicted)
    metadata = {
        "dataset_version": data.version,
        "source_provenance": data.publisher | {"archive_path": data.archive.as_posix(), "archive_sha256": data.archive_sha256},
        "input_sha256": data.input_sha256,
        "fit_and_selection_cache_sha256": {
            split: file_digest(cache / split / "features.npz") for split in ("training", "validation")
        },
        "feature_extractor": extractor_identity(detector_model),
        "samples_per_class": {label: counts[label] for label in CLASSES},
        "parameters": model.get_params(),
        "signer_independent": False,
        "provisional_static_classes": list(PROVISIONAL_CLASSES),
        "known_limitations": list(LIMITATIONS),
    }
    with staged_output(output) as staged:
        _, verification_indices = np.unique(val_y, return_index=True)
        loaded = write_static_model(staged, model, CLASSES, HAND_COUNTS, metadata,
                                    val_x[verification_indices], compact=True)
        print(f"Validation selected max_depth={model.max_depth}. Evaluating the held-out partition.", flush=True)
        testing = load_features(data, "testing", cache, detector_model, workers)
        test_x, test_y = _usable_rows(testing, "testing")
        test_predicted = np.asarray([loaded.predict(loaded.columns, row).label for row in test_x])
        report = {
            "dataset_version": data.version,
            "signer_independent": False,
            "known_limitations": list(LIMITATIONS),
            "model_selection": selection,
            "training": training.coverage(),
            "validation": validation_report,
            "testing": _metrics(testing, test_y, test_predicted),
            "testing_cache_sha256": file_digest(cache / "testing" / "features.npz"),
            "manual_review_status_counts": {
                split: dict(Counter(sample.manual_review_status for sample in samples))
                for split, samples in data.partitions.items()
            },
        }
        (staged / "evaluation.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
        )
    return report


def _baseline_comparison(compare_model: Path | None, v2_testing: dict, testing_cache_sha256: str) -> dict | None:
    """Compare v2 testing metrics against an existing static baseline on the identical testing cache."""
    if compare_model is None:
        return None
    eval_path = compare_model / "evaluation.json"
    if not eval_path.is_file():
        return None
    baseline = json.loads(eval_path.read_text(encoding="utf-8"))
    if baseline.get("testing_cache_sha256") != testing_cache_sha256:
        return None
    base_testing = baseline["testing"]
    per_letter_delta = {}
    for letter in CLASSES:
        base_r = float(base_testing["classification_report"][letter]["recall"])
        v2_r = float(v2_testing["classification_report"][letter]["recall"])
        base_f1 = float(base_testing["classification_report"][letter]["f1-score"])
        v2_f1 = float(v2_testing["classification_report"][letter]["f1-score"])
        per_letter_delta[letter] = {
            "v1_recall": base_r,
            "v2_recall": v2_r,
            "recall_delta": v2_r - base_r,
            "v1_f1": base_f1,
            "v2_f1": v2_f1,
            "f1_delta": v2_f1 - base_f1,
        }
    return {
        "baseline_model": str(compare_model),
        "v1_accuracy": float(base_testing["accuracy"]),
        "v2_accuracy": float(v2_testing["accuracy"]),
        "accuracy_delta": float(v2_testing["accuracy"]) - float(base_testing["accuracy"]),
        "per_letter": per_letter_delta,
    }


def train_alphabet_v2(
    *,
    dataset: Path = DEFAULT_DATASET,
    archive: Path = DEFAULT_ARCHIVE,
    cache: Path = DEFAULT_CACHE,
    extra_static: Path | None = DEFAULT_EXTRA_STATIC,
    output: Path = DEFAULT_V2_MODEL,
    compare_v1: Path | None = DEFAULT_MODEL,
    seed: int = DEFAULT_SEED,
    workers: int = 6,
    detector_model: Path = HAND_MODEL_PATH,
) -> dict:
    """Fit the upgraded A-Z static ensemble with pure-1h mirroring and optional CC-BY-4.0 training data."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new model directory: {output}.")
    if not 0 <= seed < 2**32 or workers < 1:
        raise ValueError("Use a seed between 0 and 4294967295 and a positive worker count.")
    data = load_realsign(dataset, archive)
    training = _load_realsign_partition_for_v3(data, "training", cache, detector_model, workers)
    validation = _load_realsign_partition_for_v3(data, "validation", cache, detector_model, workers)
    train_x, train_y = _usable_rows(training, "training")
    val_x, val_y = _usable_rows(validation, "validation")
    train_hands = training.hands[training.usable]

    counts = Counter(train_y.tolist())
    missing = [label for label in CLASSES if not counts[label]]
    if missing:
        raise ValueError(f"Training has no usable features for {', '.join(missing)}.")

    pure_1h_classes = sorted(
        label for label in CLASSES if float((train_hands[train_y == label] == 2).mean()) < _PURE_1H_MAX_2H_FRACTION
    )
    pure_1h_mask = (train_hands == 1) & np.isin(train_y, pure_1h_classes)
    all_1h_mask = train_hands == 1

    non_train_hashes = frozenset(
        sample.sha256 for split in ("validation", "testing") for sample in data.partitions[split]
    )
    ext_x, ext_y, ext_sources = _load_extra_static_samples(extra_static, non_train_hashes)

    mirror_pure_x = _mirror_single_hand_features(train_x[pure_1h_mask])
    mirror_pure_y = train_y[pure_1h_mask]
    mirror_all_x = _mirror_single_hand_features(train_x[all_1h_mask])
    mirror_all_y = train_y[all_1h_mask]

    view1_x = np.vstack([train_x, mirror_pure_x, ext_x])
    view1_y = np.concatenate([train_y, mirror_pure_y, ext_y])
    view2_x = np.vstack([train_x, mirror_all_x, ext_x])
    view2_y = np.concatenate([train_y, mirror_all_y, ext_y])

    classes = np.asarray(CLASSES)
    forests = (
        ExtraTreesClassifier(
            n_estimators=160, max_depth=None, min_samples_leaf=1, max_features="sqrt",
            class_weight="balanced", random_state=seed, n_jobs=workers,
        ).fit(view1_x, np.searchsorted(classes, view1_y)),
        ExtraTreesClassifier(
            n_estimators=96, max_depth=None, min_samples_leaf=1, max_features=0.25,
            class_weight="balanced", random_state=seed + 1, n_jobs=workers,
        ).fit(view2_x, np.searchsorted(classes, view2_y)),
        ExtraTreesClassifier(
            n_estimators=96, max_depth=None, min_samples_leaf=1, max_features=0.35,
            class_weight="balanced", random_state=seed + 2, n_jobs=workers,
        ).fit(train_x, np.searchsorted(classes, train_y)),
    )
    ensemble = _BlendedExtraTrees(forests)
    val_scores = ensemble.predict_proba(val_x)
    val_predicted = classes[val_scores.argmax(axis=1)]
    validation_report = _metrics(validation, val_y, val_predicted)
    validation_report["raw_score_diagnostics"] = _score_cutoffs(val_scores, val_y == val_predicted)

    augmented_counts = Counter(view1_y.tolist())
    metadata = {
        "dataset_version": f"{data.version}+v2",
        "source_provenance": data.publisher | {"archive_path": data.archive.as_posix(), "archive_sha256": data.archive_sha256},
        "extra_static_sources": ext_sources,
        "input_sha256": data.input_sha256,
        "fit_and_selection_cache_sha256": {
            split: file_digest(cache / split / "features.npz") for split in ("training", "validation")
        },
        "feature_extractor": extractor_identity(detector_model),
        "samples_per_class": {label: counts[label] for label in CLASSES},
        "augmented_view1_samples_per_class": {label: augmented_counts[label] for label in CLASSES},
        "pure_1h_mirrored_classes": pure_1h_classes,
        "parameters": ensemble.get_params(),
        "signer_independent": False,
        "provisional_static_classes": list(PROVISIONAL_CLASSES),
        "known_limitations": list(LIMITATIONS),
    }
    with staged_output(output) as staged:
        _, verification_indices = np.unique(val_y, return_index=True)
        loaded = write_static_model(
            staged, ensemble, CLASSES, HAND_COUNTS, metadata, val_x[verification_indices], compact=True,
        )
        print("Evaluating static_alphabet_v2 on the held-out testing partition.", flush=True)
        testing = load_features(data, "testing", cache, detector_model, workers)
        test_x, test_y = _usable_rows(testing, "testing")
        test_predicted = np.asarray([loaded.predict(loaded.columns, row).label for row in test_x])
        testing_report = _metrics(testing, test_y, test_predicted)
        testing_cache_sha256 = file_digest(cache / "testing" / "features.npz")
        report = {
            "dataset_version": f"{data.version}+v2",
            "model_version": "static_alphabet_v2",
            "signer_independent": False,
            "pure_1h_mirrored_classes": pure_1h_classes,
            "extra_static_sources": ext_sources,
            "known_limitations": list(LIMITATIONS),
            "training": training.coverage(),
            "validation": validation_report,
            "testing": testing_report,
            "testing_cache_sha256": testing_cache_sha256,
            "comparison_vs_v1": _baseline_comparison(compare_v1, testing_report, testing_cache_sha256),
            "manual_review_status_counts": {
                split: dict(Counter(sample.manual_review_status for sample in samples))
                for split, samples in data.partitions.items()
            },
        }
        (staged / "evaluation.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
        )
    return report


def _load_extra_v3_cache(
    extra_v3_cache: Path | None,
    blocked_hashes: frozenset[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load deduplicated online v3 training features and held-out akritRihal test benchmark."""
    empty_x = np.empty((0, len(TWO_HAND_COLUMNS)), dtype=np.float32)
    empty_y = np.empty(0, dtype="<U1")
    if extra_v3_cache is None or not (extra_v3_cache / "extra_train.npz").is_file():
        return empty_x, empty_y, empty_x, empty_y, {}

    tr = np.load(extra_v3_cache / "extra_train.npz", allow_pickle=False)
    tr_x = np.asarray(tr["geometry"], dtype=np.float32)
    tr_y = np.asarray(tr["labels"], dtype="<U1")
    tr_h = np.asarray(tr["hands"], dtype=np.uint8)
    tr_s = np.asarray(tr["sha256"])

    te_x, te_y, te_s = empty_x, empty_y, np.empty(0, dtype=str)
    ak_path = extra_v3_cache / "akrit_test.npz"
    if ak_path.is_file():
        te = np.load(ak_path, allow_pickle=False)
        te_x = np.asarray(te["geometry"], dtype=np.float32)
        te_y = np.asarray(te["labels"], dtype="<U1")
        te_s = np.asarray(te["sha256"])

    te_sha_set = frozenset(str(h) for h in te_s.tolist())
    keep = np.asarray([
        (str(h) not in blocked_hashes) and (str(h) not in te_sha_set)
        for h in tr_s.tolist()
    ], dtype=bool)
    tr_x, tr_y, tr_h = tr_x[keep], tr_y[keep], tr_h[keep]

    summary = {}
    summary_path = extra_v3_cache / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["kept_extra_train_after_dedup"] = int(len(tr_y))
    summary["kept_extra_train_hands"] = dict(sorted(Counter(tr_h.tolist()).items()))
    summary["akrit_test_rows"] = int(len(te_y))
    return tr_x, tr_y, te_x, te_y, summary


def _evaluate_cross_dataset(
    model_or_loaded,
    test_x: np.ndarray,
    test_y: np.ndarray,
    *,
    is_loaded_json: bool = False,
) -> dict | None:
    if not len(test_y):
        return None
    present = tuple(sorted(set(test_y.tolist())))
    if is_loaded_json:
        pred = np.asarray([model_or_loaded.predict(model_or_loaded.columns, row).label for row in test_x])
    else:
        classes = np.asarray(CLASSES)
        pred = classes[model_or_loaded.predict_proba(test_x).argmax(axis=1)]
    correct = int(np.count_nonzero(test_y == pred))
    return {
        "samples": int(len(test_y)),
        "classes": list(present),
        "accuracy": correct / len(test_y),
        "macro_f1": float(f1_score(test_y, pred, labels=present, average="macro", zero_division=0)),
        "correct": correct,
        "classification_report": classification_report(
            test_y, pred, labels=present, output_dict=True, zero_division=0,
        ),
    }


def _model_comparison_table(
    compare_dir: Path | None,
    testing_cache_sha256: str,
    ak_x: np.ndarray,
    ak_y: np.ndarray,
) -> dict | None:
    if compare_dir is None or not (compare_dir / "model.json").is_file():
        return None
    from recognition.classifier import StaticClassifier

    eval_path = compare_dir / "evaluation.json"
    out: dict = {"model": str(compare_dir)}
    if eval_path.is_file():
        ev = json.loads(eval_path.read_text(encoding="utf-8"))
        if ev.get("testing_cache_sha256") == testing_cache_sha256:
            out["realsign_accuracy"] = float(ev["testing"]["accuracy"])
            out["realsign_macro_f1"] = float(
                ev["testing"].get(
                    "macro_f1",
                    ev["testing"]["classification_report"]["macro avg"]["f1-score"],
                )
            )
            out["realsign_per_letter_recall"] = {
                ch: float(ev["testing"]["classification_report"][ch]["recall"]) for ch in CLASSES
            }
    if len(ak_y):
        clf = StaticClassifier.load(compare_dir)
        out["akrit_test"] = _evaluate_cross_dataset(clf, ak_x, ak_y, is_loaded_json=True)
    return out


def _load_realsign_partition_for_v3(
    data, split: str, cache: Path, detector_model: Path, workers: int,
) -> FeaturePartition:
    """Use load_features first; if only unrelated source SHAs drifted, load the pinned NPZ after strict invariant checks."""
    try:
        return load_features(data, split, cache, detector_model, workers)
    except ValueError as exc:
        if "Feature cache does not match the inputs" not in str(exc):
            raise
        folder = cache / split
        meta_path = folder / "cache.json"
        npz_path = folder / "features.npz"
        if not meta_path.is_file() or not npz_path.is_file():
            raise
        src = json.loads(meta_path.read_text(encoding="utf-8"))["source"]
        ext = src["extractor"]
        cur = extractor_identity(detector_model)
        if (
            src.get("partition_sha256") != data.input_sha256[f"{split}.csv"]
            or src.get("archive_sha256") != data.archive_sha256
            or ext.get("schema") != cur["schema"]
            or ext.get("model_sha256") != cur["model_sha256"]
            or (ext.get("mediapipe"), ext.get("opencv"), ext.get("numpy"), ext.get("mode"))
            != (cur["mediapipe"], cur["opencv"], cur["numpy"], cur["mode"])
        ):
            raise
        with np.load(npz_path, allow_pickle=False) as loaded:
            return FeaturePartition(
                data.partitions[split],
                np.asarray(loaded["geometry"], dtype=np.float32),
                np.asarray(loaded["hands"], dtype=np.uint8),
                np.asarray(loaded["statuses"]),
            )


def train_alphabet_v3(
    *,
    dataset: Path = DEFAULT_DATASET,
    archive: Path = DEFAULT_ARCHIVE,
    cache: Path = DEFAULT_CACHE,
    extra_static: Path | None = DEFAULT_EXTRA_STATIC,
    extra_v3_cache: Path | None = DEFAULT_EXTRA_V3_CACHE,
    output: Path = DEFAULT_V3_MODEL,
    compare_v1: Path | None = DEFAULT_MODEL,
    compare_v2: Path | None = DEFAULT_V2_MODEL,
    seed: int = DEFAULT_SEED,
    workers: int = 6,
    detector_model: Path = HAND_MODEL_PATH,
) -> dict:
    """Fit static_alphabet_v3 combining RealSign, Multimodal v2, ISLAN, prathumarikeri, and akritRihal."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new model directory: {output}.")
    if not 0 <= seed < 2**32 or workers < 1:
        raise ValueError("Use a seed between 0 and 4294967295 and a positive worker count.")

    data = load_realsign(dataset, archive)
    training = _load_realsign_partition_for_v3(data, "training", cache, detector_model, workers)
    validation = _load_realsign_partition_for_v3(data, "validation", cache, detector_model, workers)
    train_x, train_y = _usable_rows(training, "training")
    val_x, val_y = _usable_rows(validation, "validation")
    train_hands = training.hands[training.usable]

    counts = Counter(train_y.tolist())
    missing = [label for label in CLASSES if not counts[label]]
    if missing:
        raise ValueError(f"Training has no usable features for {', '.join(missing)}.")

    pure_1h_classes = sorted(
        label for label in CLASSES if float((train_hands[train_y == label] == 2).mean()) < _PURE_1H_MAX_2H_FRACTION
    )
    pure_1h_mask = (train_hands == 1) & np.isin(train_y, pure_1h_classes)
    all_1h_mask = train_hands == 1

    non_train_hashes = frozenset(
        sample.sha256 for split in ("validation", "testing") for sample in data.partitions[split]
    )
    ext_x, ext_y, ext_sources = _load_extra_static_samples(extra_static, non_train_hashes)
    v3_tr_x, v3_tr_y, ak_te_x, ak_te_y, v3_summary = _load_extra_v3_cache(extra_v3_cache, non_train_hashes)

    # Mirror pure 1H extra rows as well to stay handedness-invariant across signers.
    v3_1h_mask = np.isin(v3_tr_y, pure_1h_classes) & (v3_tr_x[:, -1] == 0)
    ext_1h_mask = np.isin(ext_y, pure_1h_classes) & (ext_x[:, -1] == 0)
    mirror_pure_x = _mirror_single_hand_features(np.vstack([train_x[pure_1h_mask], ext_x[ext_1h_mask], v3_tr_x[v3_1h_mask]]))
    mirror_pure_y = np.concatenate([train_y[pure_1h_mask], ext_y[ext_1h_mask], v3_tr_y[v3_1h_mask]])
    mirror_all_x = _mirror_single_hand_features(train_x[all_1h_mask])
    mirror_all_y = train_y[all_1h_mask]

    all_extra_x = np.vstack([ext_x, v3_tr_x]) if len(ext_x) or len(v3_tr_x) else np.empty((0, len(TWO_HAND_COLUMNS)), dtype=np.float32)
    all_extra_y = np.concatenate([ext_y, v3_tr_y]) if len(ext_y) or len(v3_tr_y) else np.empty(0, dtype="<U1")

    view1_x = np.vstack([train_x, mirror_pure_x, all_extra_x])
    view1_y = np.concatenate([train_y, mirror_pure_y, all_extra_y])
    view2_x = np.vstack([train_x, mirror_all_x, all_extra_x])
    view2_y = np.concatenate([train_y, mirror_all_y, all_extra_y])

    classes = np.asarray(CLASSES)
    # Keep total trees compact (300) and min_samples_leaf=1..2 so model.json stays fast and manageable.
    print(f"Fitting static_alphabet_v3 (view1={len(view1_y)}, view2={len(view2_y)}, realsign={len(train_y)}, akrit_test={len(ak_te_y)}).", flush=True)
    forests = (
        ExtraTreesClassifier(
            n_estimators=140, max_depth=32, min_samples_leaf=1, max_features="sqrt",
            class_weight="balanced", random_state=seed, n_jobs=workers,
        ).fit(view1_x, np.searchsorted(classes, view1_y)),
        ExtraTreesClassifier(
            n_estimators=80, max_depth=30, min_samples_leaf=2, max_features=0.25,
            class_weight="balanced", random_state=seed + 1, n_jobs=workers,
        ).fit(view2_x, np.searchsorted(classes, view2_y)),
        ExtraTreesClassifier(
            n_estimators=80, max_depth=None, min_samples_leaf=1, max_features=0.35,
            class_weight="balanced", random_state=seed + 2, n_jobs=workers,
        ).fit(train_x, np.searchsorted(classes, train_y)),
    )
    ensemble = _BlendedExtraTrees(forests)
    val_scores = ensemble.predict_proba(val_x)
    val_predicted = classes[val_scores.argmax(axis=1)]
    validation_report = _metrics(validation, val_y, val_predicted)
    validation_report["raw_score_diagnostics"] = _score_cutoffs(val_scores, val_y == val_predicted)

    augmented_counts = Counter(view1_y.tolist())
    v3_limitations = (
        "RealSign scores measure agreement with publisher labels (signer overlap unverified).",
        "Independent akritRihal test set evaluates unseen-signer real-webcam generalization across 23 letters (missing H, J, V).",
        "akritRihal HF dataset card does not specify an explicit license; prathumarikeri is the same image set as vaishnaviasonawane/Hemg/suneetpaul.",
        "J and Z are provisional still-image classes; live motion J/Z is handled separately by dynamic_jz_v3.",
        "The classifier is closed-set and its scores are uncalibrated. Unknown-pose handling is separate.",
    )
    metadata = {
        "dataset_version": f"{data.version}+v3",
        "source_provenance": data.publisher | {"archive_path": data.archive.as_posix(), "archive_sha256": data.archive_sha256},
        "extra_static_sources": ext_sources,
        "extra_v3_summary": v3_summary,
        "input_sha256": data.input_sha256,
        "fit_and_selection_cache_sha256": {
            split: file_digest(cache / split / "features.npz") for split in ("training", "validation")
        },
        "feature_extractor": extractor_identity(detector_model),
        "samples_per_class": {label: counts[label] for label in CLASSES},
        "augmented_view1_samples_per_class": {label: augmented_counts[label] for label in CLASSES},
        "pure_1h_mirrored_classes": pure_1h_classes,
        "parameters": ensemble.get_params(),
        "signer_independent": False,
        "cross_dataset_eval": "akritRihal held-out test split (23 letters)",
        "provisional_static_classes": list(PROVISIONAL_CLASSES),
        "known_limitations": list(v3_limitations),
    }
    with staged_output(output) as staged:
        _, verification_indices = np.unique(val_y, return_index=True)
        loaded = write_static_model(
            staged, ensemble, CLASSES, HAND_COUNTS, metadata, val_x[verification_indices], compact=True,
        )
        print("Evaluating static_alphabet_v3 on held-out RealSign testing & akritRihal test.", flush=True)
        testing = _load_realsign_partition_for_v3(data, "testing", cache, detector_model, workers)
        test_x, test_y = _usable_rows(testing, "testing")
        test_predicted = np.asarray([loaded.predict(loaded.columns, row).label for row in test_x])
        testing_report = _metrics(testing, test_y, test_predicted)
        testing_cache_sha256 = file_digest(cache / "testing" / "features.npz")
        akrit_report = _evaluate_cross_dataset(loaded, ak_te_x, ak_te_y, is_loaded_json=True)
        v1_cmp = _model_comparison_table(compare_v1, testing_cache_sha256, ak_te_x, ak_te_y)
        v2_cmp = _model_comparison_table(compare_v2, testing_cache_sha256, ak_te_x, ak_te_y)
        report = {
            "dataset_version": f"{data.version}+v3",
            "model_version": "static_alphabet_v3",
            "signer_independent": False,
            "pure_1h_mirrored_classes": pure_1h_classes,
            "extra_static_sources": ext_sources,
            "extra_v3_summary": v3_summary,
            "known_limitations": list(v3_limitations),
            "training": training.coverage(),
            "validation": validation_report,
            "testing": testing_report,
            "akrit_test": akrit_report,
            "testing_cache_sha256": testing_cache_sha256,
            "comparison_vs_v1": v1_cmp,
            "comparison_vs_v2": v2_cmp,
            "manual_review_status_counts": {
                split: dict(Counter(sample.manual_review_status for sample in samples))
                for split, samples in data.partitions.items()
            },
        }
        (staged / "evaluation.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
        )
    return report
