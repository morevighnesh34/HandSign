"""Train and evaluate the separate hand + face + upper-body Word Mode model."""

import argparse
import json
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

from config.settings import HAND_MODEL_PATH
from dataset.dynamic_webcam import PARTITIONS
from dataset.manifest import file_digest
from dataset.media import frame_stream
from dataset.word_holistic import HOLISTIC_CACHE, check_holistic_cache, load_holistic
from dataset.word_import import DEFAULT_WORD_DATASET, load_entries, load_review, load_sequence
from dataset.word_sources import BODY_V2_WORDS, DEFAULT_PROMOTIONS, STARTER_WORDS
from hand_tracking.holistic import HolisticTracker
from recognition.word_body_features import (
    BODY_FEATURE_NAMES, BODY_V2_FEATURES, FACE_FEATURE_NAMES, FACE_V2_FEATURES, FACE_V3_FEATURES, HAND_FEATURE_NAMES,
    BodyAwareFeatures, HAND_ACTIVE_V2_FEATURES, HAND_ACTIVE_V3_FEATURES, HAND_ACTIVE_V4_FEATURES, HAND_PAIR_V2_FEATURES,
    extract_body_aware_features,
)
from recognition.word_body_model import (
    BODY_AWARE_WORD_PROFILE, DEFAULT_BODY_V2_MODEL, DEFAULT_BODY_V3_MODEL, DEFAULT_BODY_V5_MODEL,
    DEFAULT_BODY_V6_MODEL, DEFAULT_BODY_WORD_MODEL, HAND_ACTIVE_FEATURES, HAND_PAIR_FEATURES,
    BodyAwareWordModel, BodyWordDecision, ChannelExpert,
)
from recognition.word_expanded_training import DATASET as EXPANDED_DATASET, OUTPUT as V5_MODEL
from recognition.word_recognition import WORD_CONTROLS, WordModel, WordSegmenter, trim_active_word_bounds
from recognition.word_training import _check_word_groups
from utils.artifacts import staged_output

_TARGET_WORDS = STARTER_WORDS
_ALL_CLASSES = (*_TARGET_WORDS, "OTHER")


def _sequence_rows(entry, dataset: Path, holistic_cache: Path):
    seq = load_sequence(dataset, entry)
    hol = load_holistic(holistic_cache, entry, seq)
    aspect = seq.height / seq.width if seq.width else 1.0
    rows = []
    stats = Counter()
    for f in seq.frames:
        f_status, face, p_status, body = hol[f.timestamp_ms]
        rows.append((f.timestamp_ms, f.hands, face, body, f.valid))
        stats["frames"] += 1
        if f.valid and f.hands:
            stats["hand_frames"] += 1
            stats["face_frames"] += int(face is not None)
            stats["body_frames"] += int(body is not None)
            stats["chest_frames"] += int(body is not None)
            stats["elbow_frames"] += int(body is not None and body.elbows_available)
            stats["both_frames"] += int(face is not None and body is not None)
    return seq, rows, aspect, stats


def _body_partitions(
    dataset: Path,
    parent: Path,
    use_pending: bool,
    target_words: tuple[str, ...],
    label_promotions: dict[tuple[str, str], str] | None,
):
    """Validate expanded dataset integrity and partition entries for any target ISL vocabulary."""
    manifest = json.loads((dataset / "inventory.json").read_text(encoding="utf-8"))
    if manifest.get("parent_inventory_sha256") != file_digest(parent / "inventory.json"):
        raise ValueError("Choose the exact parent inventory used during word expansion.")
    inventory = load_entries(dataset)
    entries = [e for e in inventory if not e.excluded]
    if len({e.id for e in inventory}) != len(inventory) or len({e.video.sha256 for e in entries}) != len(entries):
        raise ValueError("Repeated video identity or content in the active expanded dataset.")
    _check_word_groups(entries)
    old_all = {e.id: e for e in load_entries(parent)}
    if set(old_all) - {e.id for e in inventory}:
        raise ValueError("The expanded inventory omits previously catalogued recordings.")
    old = {key: e for key, e in old_all.items() if not e.excluded}
    by_id = {e.id: e for e in entries}
    for entry in entries:
        prior = old_all.get(entry.id)
        if (entry.split not in PARTITIONS or prior and (
                prior.excluded or prior.split != entry.split or prior.video.sha256 != entry.video.sha256
                or prior.video.annotation != entry.video.annotation)):
            raise ValueError(f"A parent recording changed content, annotation or split at {entry.id}.")
        if (prior is None and entry.video.source in manifest.get("holdout_sources", ())
                and entry.video.annotation.official_split is None and entry.split != "testing"):
            raise ValueError(f"A source-holdout video was assigned to development at {entry.id}.")
    for pair in manifest["near_duplicate_pairs"]:
        one, two = (by_id.get(key) for key in pair)
        if one and two and one.split != two.split:
            raise ValueError("A possible near-duplicate crosses expanded partitions.")
    allowed_raw = (*target_words, *WORD_CONTROLS)
    if not any(e.id not in old and _resolved_label(e, label_promotions, target_words) in target_words for e in entries):
        raise ValueError("The expanded inventory contains no new target videos.")
    partitions = {split: [] for split in PARTITIONS}
    statuses = Counter()
    for entry in entries:
        promoted = (label_promotions or {}).get((entry.video.source, entry.video.annotation.publisher_label))
        raw_label = promoted if promoted is not None else entry.label
        if raw_label not in (*target_words, *WORD_CONTROLS):
            continue
        review = load_review(dataset, entry)
        status = review["decision"] if review is not None else "pending"
        statuses[status] += 1
        if status == "accepted" or status == "pending" and use_pending:
            partitions[entry.split].append((entry, review))
    for split, records in partitions.items():
        prompts = {_resolved_label(entry, label_promotions, target_words) for entry, _ in records}
        if not set(target_words) <= prompts or not prompts.intersection(WORD_CONTROLS):
            raise ValueError(f"{split} needs all target words and controls with a usable review status.")
    return partitions, old, manifest, statuses


def _resolved_label(entry, label_promotions: dict[tuple[str, str], str] | None, target_words: tuple[str, ...]) -> str:
    promoted = (label_promotions or {}).get((entry.video.source, entry.video.annotation.publisher_label))
    raw_label = promoted if promoted is not None else entry.label
    if raw_label in target_words:
        return raw_label
    return "OTHER"


def _extract_trial(
    entry,
    review,
    dataset: Path,
    holistic_cache: Path,
    *,
    include_replay: bool = True,
    target_words: tuple[str, ...] = STARTER_WORDS,
    label_promotions: dict[tuple[str, str], str] | None = None,
):
    seq, rows, aspect, frame_stats = _sequence_rows(entry, dataset, holistic_cache)
    window = tuple(review["window_ms"]) if review else seq.suggested_window()
    resolved = _resolved_label(entry, label_promotions, target_words)
    iso_feat = None
    iso_window = window
    if window is not None and not seq.error and seq.width > 0:
        trim_s, trim_e = trim_active_word_bounds(
            rows, aspect, window[0], window[1], min_duration_ms=420,
        )
        if (trim_s, trim_e) != (window[0], window[1]):
            trimmed = extract_body_aware_features(rows, aspect=aspect, start_ms=trim_s, end_ms=trim_e)
            if trimmed is not None:
                iso_feat = trimmed
                iso_window = (trim_s, trim_e)
        if iso_feat is None:
            iso_feat = extract_body_aware_features(rows, aspect=aspect, start_ms=window[0], end_ms=window[1])
    prefix_feat = None
    if iso_window is not None and resolved in target_words and not seq.error and seq.width > 0:
        p_end = iso_window[0] + (iso_window[1] - iso_window[0]) * 60 // 100
        prefix_feat = extract_body_aware_features(rows, aspect=aspect, start_ms=iso_window[0], end_ms=p_end)

    live_feats = []
    if include_replay and not seq.error and seq.width > 0:
        segmenter = WordSegmenter(profile=BODY_AWARE_WORD_PROFILE, end_hold=True)
        seen_spans: set[tuple[int, int]] = set()
        for ts, hands, _face, _body, valid in rows:
            clip = segmenter.update(ts, hands, aspect=aspect, valid=valid, upper_body=_body)
            if clip is not None:
                seen_spans.add((clip.start_ms, clip.end_ms))
                feat = extract_body_aware_features(rows, aspect=aspect, start_ms=clip.start_ms, end_ms=clip.end_ms)
                live_feats.append((segmenter.boundary, ts, clip, feat))
        if entry.split == "training":
            # Also include both-hands-lowered continuous windows & active-trimmed spans in training
            # so the model learns full raised->lowered trajectories natively.
            seg_low = WordSegmenter(profile=BODY_AWARE_WORD_PROFILE, end_hold=False, complete_on_all_lowered=True)
            for ts, hands, _face, _body, valid in rows:
                clip_l = seg_low.update(ts, hands, aspect=aspect, valid=valid, upper_body=_body)
                if clip_l is not None:
                    for s_ms, e_ms in (
                        (clip_l.start_ms, clip_l.end_ms),
                        trim_active_word_bounds(rows, aspect, clip_l.start_ms, clip_l.end_ms, min_duration_ms=450),
                    ):
                        if (s_ms, e_ms) in seen_spans or e_ms - s_ms < 450:
                            continue
                        seen_spans.add((s_ms, e_ms))
                        feat_l = extract_body_aware_features(rows, aspect=aspect, start_ms=s_ms, end_ms=e_ms)
                        if feat_l is not None:
                            live_feats.append((seg_low.boundary, ts, clip_l, feat_l))

    return {
        "id": entry.id,
        "sha256": entry.video.sha256,
        "source": entry.video.source,
        "publisher_label": entry.video.annotation.publisher_label,
        "split": entry.split,
        "label": resolved,
        "intended_prompt": resolved if resolved in target_words else entry.video.annotation.publisher_label,
        "signer_id": entry.video.annotation.signer_id,
        "recording_group": entry.video.annotation.recording_group,
        "review_status": review["decision"] if review else "pending",
        "window_ms": list(iso_window) if iso_window else None,
        "frame_stats": dict(frame_stats),
        "isolated_features": iso_feat,
        "prefix_features": prefix_feat,
        "live_windows": live_feats,
        "rows": rows,
        "aspect": aspect,
        "_feat_cache": {},
    }


def _cached_features(trial: dict, start_ms: int, end_ms: int) -> BodyAwareFeatures | None:
    cache = trial.setdefault("_feat_cache", {})
    key = (int(start_ms), int(end_ms))
    if key not in cache:
        cache[key] = extract_body_aware_features(trial["rows"], aspect=trial["aspect"], start_ms=start_ms, end_ms=end_ms)
    return cache[key]


def _fit_expert(
    name: str,
    feature_names: tuple[str, ...],
    X: np.ndarray,
    y: np.ndarray,
    *,
    target_words: tuple[str, ...] = STARTER_WORDS,
    c_reg: float = 1.0,
    weight: float = 1.0,
    balance_power: float = 1.0,
    quad_scale: float = 0.0,
    proto_weight: float = 0.0,
    proto_gamma: float = 2.0,
    proto_k: int = 1,
    neutral_unseen: bool = False,
    include_other_prototypes: bool = False,
) -> ChannelExpert:
    scaler = StandardScaler()
    Z = np.clip(scaler.fit_transform(X), -8.0, 8.0)
    X_fit = np.hstack([Z, quad_scale * np.minimum(Z * Z, 16.0)]) if quad_scale > 0.0 else Z
    all_classes = (*target_words, "OTHER")
    classes = tuple(c for c in all_classes if c in set(y.tolist()))
    class_indices = np.array([classes.index(label) for label in y], dtype=int)
    if balance_power == 1.0:
        clf = LogisticRegression(
            C=c_reg,
            class_weight="balanced",
            max_iter=3000,
            random_state=52,
        )
        clf.fit(X_fit, class_indices)
    else:
        counts = Counter(y.tolist())
        sw = np.array([1.0 / (counts[label] ** balance_power) for label in y], dtype=float)
        sw *= len(y) / np.sum(sw)
        clf = LogisticRegression(
            C=c_reg,
            max_iter=3000,
            random_state=52,
        )
        clf.fit(X_fit, class_indices, sample_weight=sw)
    coef = np.asarray(clf.coef_, dtype=float)
    intercept = np.asarray(clf.intercept_, dtype=float)
    if len(classes) == 2 and coef.shape[0] == 1:
        coef = np.vstack([-coef[0], coef[0]])
        intercept = np.array([-intercept[0], intercept[0]], dtype=float)
    proto_labels = (*target_words, "OTHER") if include_other_prototypes else target_words
    prototypes = {
        label: Z[y == label] for label in proto_labels if np.any(y == label)
    }
    return ChannelExpert(
        name=name,
        feature_names=feature_names,
        classes=classes,
        mean=np.asarray(scaler.mean_, dtype=float),
        scale=np.asarray(scaler.scale_, dtype=float),
        coef=coef,
        intercept=intercept,
        prototypes=prototypes,
        weight=weight,
        quad_scale=quad_scale,
        proto_weight=proto_weight,
        proto_gamma=proto_gamma,
        proto_k=proto_k,
        neutral_unseen=neutral_unseen,
    )


def _schemas_for_feature_set(feature_set: str) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    if feature_set == "v1":
        return HAND_ACTIVE_FEATURES, HAND_PAIR_FEATURES, FACE_FEATURE_NAMES, BODY_FEATURE_NAMES
    if feature_set == "v2":
        return HAND_ACTIVE_V2_FEATURES, HAND_PAIR_V2_FEATURES, FACE_V2_FEATURES, BODY_V2_FEATURES
    if feature_set == "v3":
        return HAND_ACTIVE_V3_FEATURES, HAND_PAIR_V2_FEATURES, FACE_V2_FEATURES, BODY_V2_FEATURES
    if feature_set == "v4":
        return HAND_ACTIVE_V4_FEATURES, HAND_PAIR_V2_FEATURES, FACE_V3_FEATURES, BODY_V2_FEATURES
    raise ValueError(f"Unsupported body feature set: {feature_set}.")


def _fit_candidate(
    train_trials: list[dict],
    *,
    target_words: tuple[str, ...] = STARTER_WORDS,
    feature_set: str = "v2",
    c_reg: float,
    weights: tuple[float, float, float, float],
    word_margin: float = 0.12,
    other_margin: float = 0.08,
    balance_power: float = 1.0,
    quad_scale: float = 0.0,
    proto_weight: float = 0.0,
    proto_gamma: float = 2.0,
    proto_k: int = 1,
    neutral_unseen_pair: bool = False,
    include_other_prototypes: bool = False,
    spatial_corroborated: bool = False,
) -> BodyAwareWordModel:
    w_hand, w_pair, w_face, w_body = weights
    ha_cols, hp_cols, fa_cols, bo_cols = _schemas_for_feature_set(feature_set)

    active_rows = []
    pair_rows = []
    face_rows = []
    body_rows = []
    for t in train_trials:
        feat = t["isolated_features"]
        if feat is None:
            continue
        label = t["label"]
        if (hv := feat.vector_for(ha_cols)) is not None:
            active_rows.append((hv, label))
        if feat.active_hand_count == 2 and feat.two_hand_coverage >= 0.35:
            if (pv := feat.vector_for(hp_cols)) is not None:
                pair_rows.append((pv, label))
        if (fv := feat.vector_for(fa_cols)) is not None:
            face_rows.append((fv, label))
        if (bv := feat.vector_for(bo_cols)) is not None:
            body_rows.append((bv, label))

    expert_kw = dict(
        target_words=target_words,
        c_reg=c_reg,
        balance_power=balance_power,
        quad_scale=quad_scale,
        proto_weight=proto_weight,
        proto_gamma=proto_gamma,
        proto_k=proto_k,
        include_other_prototypes=include_other_prototypes,
    )
    hand_active = _fit_expert(
        "hands", ha_cols, np.stack([r[0] for r in active_rows]), np.asarray([r[1] for r in active_rows]),
        weight=w_hand, **expert_kw,
    )
    hand_pair = None
    if len(pair_rows) >= 6 and len({r[1] for r in pair_rows}) >= 2:
        hand_pair = _fit_expert(
            "hand_pair", hp_cols, np.stack([r[0] for r in pair_rows]), np.asarray([r[1] for r in pair_rows]),
            weight=w_pair, neutral_unseen=neutral_unseen_pair, **expert_kw,
        )
    face_expert = None
    if len(face_rows) >= 8 and len({r[1] for r in face_rows}) >= 2:
        face_expert = _fit_expert(
            "face", fa_cols, np.stack([r[0] for r in face_rows]), np.asarray([r[1] for r in face_rows]),
            weight=w_face, **expert_kw,
        )
    body_expert = None
    if len(body_rows) >= 8 and len({r[1] for r in body_rows}) >= 2:
        body_expert = _fit_expert(
            "body", bo_cols, np.stack([r[0] for r in body_rows]), np.asarray([r[1] for r in body_rows]),
            weight=w_body, **expert_kw,
        )

    return BodyAwareWordModel(
        labels=target_words,
        hand_active_expert=hand_active,
        hand_pair_expert=hand_pair,
        face_expert=face_expert,
        body_expert=body_expert,
        min_confidence=dict.fromkeys(target_words, 0.45),
        max_ood=dict.fromkeys(target_words, 3.2),
        default_min_confidence=0.45,
        default_max_ood=3.2,
        word_margin=word_margin,
        other_margin=other_margin,
        min_duration_ms=450,
        spatial_corroborated=spatial_corroborated,
    )


def _calibrate_on_validation(model: BodyAwareWordModel, val_trials: list[dict], *, strict_curated: bool = False) -> BodyAwareWordModel:
    """Calibrate per-word confidence floors & OOD ceilings strictly on validation data."""
    target_words = model.labels
    ood_probe = 2.20 if strict_curated else 99.0
    unfiltered = BodyAwareWordModel(
        labels=target_words,
        hand_active_expert=model.hand_active_expert,
        hand_pair_expert=model.hand_pair_expert,
        face_expert=model.face_expert,
        body_expert=model.body_expert,
        min_confidence=dict.fromkeys(target_words, 0.0),
        max_ood=dict.fromkeys(target_words, ood_probe),
        default_min_confidence=0.0,
        default_max_ood=ood_probe,
        word_margin=model.word_margin,
        other_margin=model.other_margin,
        min_duration_ms=model.min_duration_ms,
        min_excursion_palm=model.min_excursion_palm,
        spatial_corroborated=model.spatial_corroborated,
    )

    whole_matches: dict[str, list[tuple[float, float]]] = {w: [] for w in target_words}
    causal_prefix_matches: dict[str, list[tuple[float, float]]] = {w: [] for w in target_words}
    false_ceilings: dict[str, list[float]] = {w: [] for w in target_words}
    other_ceilings: dict[str, list[float]] = {w: [] for w in target_words}
    cross_ceilings: dict[str, list[float]] = {w: [] for w in target_words}

    for t in val_trials:
        feats_list = [t["isolated_features"], *(lw[3] for lw in t["live_windows"])]
        for feat in feats_list:
            if feat is None:
                continue
            dec = unfiltered.predict_features(feat)
            if dec.label is None or dec.confidence is None or dec.ood_distance is None:
                continue
            if dec.label == t["label"]:
                whole_matches[dec.label].append((dec.confidence, dec.ood_distance))
            else:
                false_ceilings[dec.label].append(dec.confidence)
                if t["label"] == "OTHER":
                    other_ceilings[dec.label].append(dec.confidence)
                else:
                    cross_ceilings[dec.label].append(dec.confidence)
        if t["label"] in target_words and t["window_ms"] is not None:
            lo, hi = t["window_ms"]
            cutoff = lo + (hi - lo) * 60 // 100
            segmenter = WordSegmenter(profile=BODY_AWARE_WORD_PROFILE, end_hold=True)
            for ts, hands, _face, _body, valid in t["rows"]:
                if ts > cutoff:
                    break
                clip = segmenter.update(ts, hands, aspect=t["aspect"], valid=valid)
                if clip is not None:
                    p_feat = _cached_features(t, clip.start_ms, clip.end_ms)
                    dec_p = unfiltered.predict_features(p_feat)
                    if dec_p.label is not None and dec_p.confidence is not None and dec_p.ood_distance is not None:
                        causal_prefix_matches[dec_p.label].append((dec_p.confidence, dec_p.ood_distance))
                    break

    multi_class = len(target_words) > 6
    base_floor = (
        0.50 if strict_curated else
        (0.54 if multi_class else max(0.50, 0.56 - 0.020 * max(0, len(target_words) - 4)))
    )
    min_conf = {}
    max_ood = {}
    for w in target_words:
        if multi_class and strict_curated:
            cap = 0.78
            cands = sorted({
                base_floor,
                0.55,
                0.60,
                *(round(c, 4) for c, _ in whole_matches[w] if base_floor <= c <= cap),
                *(round(min(cap, c + 0.015), 4) for c in other_ceilings[w] if base_floor <= c + 0.015 <= cap),
                *(round(min(cap, c + 0.01), 4) for c in cross_ceilings[w] if base_floor <= c + 0.01 <= cap),
            })
            best_conf = base_floor
            best_score = (-10**9, -10**9, 0.0)
            for thr in cands:
                hits = sum(c >= thr for c, _ in whole_matches[w])
                other_fp = sum(c >= thr for c in other_ceilings[w])
                cross_fp = sum(c >= thr for c in cross_ceilings[w])
                cpref_hits = sum(c >= thr for c, _ in causal_prefix_matches[w])
                utility = hits - 2.0 * other_fp - 0.30 * cross_fp - 0.35 * cpref_hits
                key = (round(utility, 6), hits - cpref_hits, -thr)
                if key > best_score:
                    best_score = key
                    best_conf = thr
            min_conf[w] = round(float(max(base_floor, min(cap, best_conf))), 4)
        elif multi_class:
            other_ceil = max(other_ceilings[w], default=0.0)
            cap = 0.92 if other_ceilings[w] else 0.84
            hard_floor = min(cap, max(base_floor, other_ceil + 0.03 if other_ceilings[w] else base_floor))
            cands = sorted({
                hard_floor,
                *(round(c, 4) for c, _ in whole_matches[w] if hard_floor <= c <= cap),
                *(round(c + 0.01, 4) for c in cross_ceilings[w] if hard_floor <= c + 0.01 <= cap),
            })
            best_conf = hard_floor
            best_score = (-10**9, -10**9, -10**9, 0.0)
            for thr in cands:
                hits = sum(c >= thr for c, _ in whole_matches[w])
                other_fp = sum(c >= thr for c in other_ceilings[w])
                cross_fp = sum(c >= thr for c in cross_ceilings[w])
                cpref_hits = sum(c >= thr for c, _ in causal_prefix_matches[w])
                key = (-other_fp, hits - cpref_hits - 0.50 * cross_fp, hits, -thr)
                if key > best_score:
                    best_score = key
                    best_conf = thr
            min_conf[w] = round(float(max(hard_floor, min(cap, best_conf))), 4)
        else:
            ceiling = max(false_ceilings[w], default=0.32)
            valid_confs = sorted({c for c, _ in whole_matches[w] if c > ceiling})
            candidates = sorted({max(base_floor - 0.04, ceiling + 0.05), *valid_confs})
            best_conf = max(base_floor, ceiling + 0.06)
            best_score = (-10**9, -10**9, 0.0)
            for thr in candidates:
                hits = sum(c >= thr for c, _ in whole_matches[w])
                false_hits = sum(c >= thr for c in false_ceilings[w])
                cpref_hits = sum(c >= thr for c, _ in causal_prefix_matches[w])
                key = (-false_hits, hits - cpref_hits, -thr)
                if key > best_score:
                    best_score = key
                    best_conf = thr
            accepted_confs = [c for c, _ in whole_matches[w] if c >= best_conf]
            if accepted_confs:
                safe_floor = max(ceiling + 0.08, base_floor)
                lowest_acc = min(accepted_confs)
                if lowest_acc > safe_floor:
                    centered = 0.45 * safe_floor + 0.55 * lowest_acc
                    chosen = min(lowest_acc, max(safe_floor, min(0.75, centered))) if ceiling < 0.68 else best_conf
                else:
                    chosen = max(safe_floor, best_conf)
                min_conf[w] = round(float(max(base_floor - 0.02, min(0.84, chosen))), 4)
            else:
                min_conf[w] = round(float(max(base_floor, best_conf)), 4)

        valid_oods = [o for c, o in whole_matches[w] if c >= min_conf[w]]
        if strict_curated:
            max_ood[w] = round(float(max(2.00, min(2.35, (max(valid_oods) + 0.65) if valid_oods else 2.00))), 4)
        else:
            max_ood[w] = round(float(max(1.45, min(2.4, (max(valid_oods) + 0.55) if valid_oods else 1.8))), 4)

    return BodyAwareWordModel(
        labels=model.labels,
        hand_active_expert=model.hand_active_expert,
        hand_pair_expert=model.hand_pair_expert,
        face_expert=model.face_expert,
        body_expert=model.body_expert,
        min_confidence=min_conf,
        max_ood=max_ood,
        default_min_confidence=base_floor if strict_curated else 0.55,
        default_max_ood=2.20 if strict_curated else 2.8,
        word_margin=model.word_margin,
        other_margin=model.other_margin,
        min_duration_ms=model.min_duration_ms,
        min_excursion_palm=model.min_excursion_palm,
        spatial_corroborated=model.spatial_corroborated,
    )


def _replay_live_stream(model: BodyAwareWordModel, trial: dict) -> tuple[list[str], list[dict]]:
    """Run causal frame-by-frame live segmentation + BodyAwareWordModel exactly as on webcam."""
    segmenter = WordSegmenter(profile=BODY_AWARE_WORD_PROFILE, end_hold=True)
    accepted = []
    candidates = []
    aspect = trial["aspect"]
    for ts, hands, _face, _body, valid in trial["rows"]:
        clip = segmenter.update(ts, hands, aspect=aspect, valid=valid, upper_body=_body)
        if clip is not None:
            feat = _cached_features(trial, clip.start_ms, clip.end_ms)
            if feat is not None:
                dec = model.predict_features(feat)
            else:
                dec = model.predict_features(None)
            if dec.label is None:
                act_s, act_e = trim_active_word_bounds(
                    trial["rows"], aspect, clip.start_ms, clip.end_ms, min_duration_ms=model.min_duration_ms,
                )
                if (act_s, act_e) != (clip.start_ms, clip.end_ms):
                    t_feat = _cached_features(trial, act_s, act_e)
                    t_dec = model.predict_features(t_feat)
                    if t_dec.label is not None:
                        feat, dec = t_feat, t_dec
            if dec.label is not None:
                if segmenter.boundary == "held_after_motion":
                    segmenter.confirm_end_hold()
                accepted.append(dec.label)
            candidates.append({
                "boundary": segmenter.boundary,
                "observed_ms": ts,
                "start_ms": clip.start_ms,
                "end_ms": clip.end_ms,
                "hands": clip.hands,
                "label": dec.label,
                "candidate": dec.candidate,
                "confidence": dec.confidence,
                "ood_distance": dec.ood_distance,
                "reason": dec.reason,
                "evidence": dec.evidence,
                "modalities_used": list(dec.modalities_used),
            })
    return accepted, candidates


def _evaluate_body_model(model: BodyAwareWordModel, trials: list[dict], *, stream: bool) -> dict:
    truth = [t["label"] for t in trials]
    trial_rows = []
    for t in trials:
        if stream:
            accepted, cands = _replay_live_stream(model, t)
        else:
            if t["isolated_features"] is None:
                accepted, cands = [], []
            else:
                dec = model.predict_features(t["isolated_features"])
                accepted = [dec.label] if dec.label is not None else []
                cands = [{
                    "start_ms": t["isolated_features"].start_ms,
                    "end_ms": t["isolated_features"].end_ms,
                    "hands": t["isolated_features"].hand_count,
                    "active_hands": t["isolated_features"].active_hand_count,
                    "label": dec.label,
                    "candidate": dec.candidate,
                    "confidence": dec.confidence,
                    "ood_distance": dec.ood_distance,
                    "reason": dec.reason,
                    "evidence": dec.evidence,
                    "modalities_used": list(dec.modalities_used),
                }]
        outcome = "OTHER" if not accepted else accepted[0] if len(accepted) == 1 else "MULTIPLE"
        trial_rows.append({
            "take_id": t["id"],
            "label": t["label"],
            "intended_prompt": t["intended_prompt"],
            "source": t["source"],
            "signer_id": t["signer_id"],
            "recording_group": t["recording_group"],
            "outcome": outcome,
            "accepted_events": accepted,
            "word_candidates": cands,
        })

    preds = [r["outcome"] for r in trial_rows]
    target_words = model.labels
    columns = (*target_words, "OTHER", "MULTIPLE")
    targets = [r for r in trial_rows if r["label"] in target_words]
    controls = [r for r in trial_rows if r["label"] == "OTHER"]
    per_word = {}
    for w in target_words:
        sub = [r for r in targets if r["label"] == w]
        ok = sum(r["outcome"] == w for r in sub)
        tp = ok
        fp = sum(r["outcome"] == w for r in trial_rows if r["label"] != w)
        fn = len(sub) - ok
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = ok / len(sub) if sub else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_word[w] = {"videos": len(sub), "correct": ok, "accuracy": rec,
                       "precision": prec, "recall": rec, "f1": f1}
    by_source = {}
    for src in sorted({r["source"] for r in trial_rows}):
        sub = [r for r in trial_rows if r["source"] == src]
        t_sub = [r for r in sub if r["label"] in target_words]
        c_sub = [r for r in sub if r["label"] == "OTHER"]
        by_source[src] = {
            "target_clips": len(t_sub),
            "target_correct": sum(r["outcome"] == r["label"] for r in t_sub),
            "with_segment": sum(bool(r["word_candidates"]) for r in t_sub),
            "control_clips": len(c_sub),
            "control_false_accepts": sum(bool(r["accepted_events"]) for r in c_sub),
        }
    em_sub = [r for r in trial_rows if r["signer_id"] is not None]
    em_targets = [r for r in em_sub if r["label"] in target_words]
    em_controls = [r for r in em_sub if r["label"] == "OTHER"]
    return {
        "recordings": len(trial_rows),
        "accuracy": sum(a == b for a, b in zip(truth, preds, strict=True)) / len(trial_rows),
        "macro_f1": sum(m["f1"] for m in per_word.values()) / len(per_word) if per_word else 0.0,
        "macro_precision": sum(m["precision"] for m in per_word.values()) / len(per_word) if per_word else 0.0,
        "macro_recall": sum(m["accuracy"] for m in per_word.values()) / len(per_word) if per_word else 0.0,
        "target_accuracy": sum(r["outcome"] == r["label"] for r in targets) / len(targets),
        "target_correct": sum(r["outcome"] == r["label"] for r in targets),
        "target_total": len(targets),
        "with_segment": sum(bool(r["word_candidates"]) for r in targets),
        "false_accepts_other": sum(bool(r["accepted_events"]) for r in controls),
        "control_total": len(controls),
        "false_rejection_rate": sum(r["outcome"] == "OTHER" for r in targets) / len(targets),
        "false_acceptance_rate": sum(bool(r["accepted_events"]) for r in controls) / len(controls) if controls else 0.0,
        "per_word": per_word,
        "by_source": by_source,
        "participant_disjoint_emergency": {
            "participants": len({r["signer_id"] for r in em_sub}),
            "target_clips": len(em_targets),
            "target_correct": sum(r["outcome"] == r["label"] for r in em_targets),
            "control_clips": len(em_controls),
            "control_false_accepts": sum(bool(r["accepted_events"]) for r in em_controls),
        },
        "confusion_labels": list(columns),
        "confusion_matrix": confusion_matrix(truth, preds, labels=columns).tolist(),
        "classification_report": classification_report(
            truth, preds, labels=(*target_words, "OTHER"), output_dict=True, zero_division=0,
        ),
        "trials": trial_rows,
    }


def _evaluate_prefixes(model: BodyAwareWordModel, trials: list[dict]) -> dict:
    isolated = Counter()
    causal_live = Counter()
    target_words = model.labels
    for t in trials:
        if t["label"] not in target_words:
            continue
        if t["prefix_features"] is not None:
            dec = model.predict_features(t["prefix_features"])
            isolated[dec.label or "WITHHELD"] += 1
        else:
            isolated["WITHHELD"] += 1
        if t["window_ms"] is not None:
            lo, hi = t["window_ms"]
            cutoff = lo + (hi - lo) * 60 // 100
            segmenter = WordSegmenter(profile=BODY_AWARE_WORD_PROFILE, end_hold=True)
            hit = None
            for ts, hands, _face, _body, valid in t["rows"]:
                if ts > cutoff:
                    break
                clip = segmenter.update(ts, hands, aspect=t["aspect"], valid=valid)
                if clip is not None:
                    feat = _cached_features(t, clip.start_ms, clip.end_ms)
                    dec = model.predict_features(feat)
                    if dec.label is not None:
                        hit = dec.label
                        break
            causal_live[hit or "WITHHELD"] += 1
        else:
            causal_live["WITHHELD"] += 1
    total = sum(isolated.values())
    return {
        "total_targets": total,
        "isolated": dict(isolated),
        "isolated_accepted": total - isolated["WITHHELD"],
        "causal_live": dict(causal_live),
        "causal_live_accepted": total - causal_live["WITHHELD"],
    }


def _coverage_summary(trials: list[dict]) -> dict:
    by_source = defaultdict(Counter)
    overall = Counter()
    for t in trials:
        fs = t["frame_stats"]
        overall.update(fs)
        by_source[t["source"]].update(fs)
    def rates(c: Counter) -> dict:
        hf = max(1, c["hand_frames"])
        return {
            "frames": c["frames"],
            "hand_frames": c["hand_frames"],
            "face_given_hand_rate": c["face_frames"] / hf,
            "body_given_hand_rate": c["body_frames"] / hf,
            "chest_given_hand_rate": c["chest_frames"] / hf,
            "elbow_given_hand_rate": c["elbow_frames"] / hf,
            "both_given_hand_rate": c["both_frames"] / hf,
        }
    return {"overall": rates(overall), "by_source": {s: rates(c) for s, c in sorted(by_source.items())}}


def _summarize_v5(v5_eval: dict, split: str) -> dict:
    iso = v5_eval[split] if split == "testing" else v5_eval["validation"]
    live = v5_eval["live_boundary_replay"][split]
    def extract(block: dict) -> dict:
        targets = [r for r in block["trials"] if r["label"] in _TARGET_WORDS]
        controls = [r for r in block["trials"] if r["label"] == "OTHER"]
        return {
            "recordings": block["recordings"],
            "accuracy": block["accuracy"],
            "target_accuracy": block["gesture_accuracy"],
            "target_correct": sum(r["outcome"] == r["label"] for r in targets),
            "target_total": len(targets),
            "false_accepts_other": block["false_accepts_other"],
            "control_total": len(controls),
            "per_word": block["per_word"],
        }
    return {"isolated": extract(iso), "live_replay": extract(live)}


def _benchmark_media(entries_and_reviews, model: BodyAwareWordModel, dataset: Path) -> dict:
    """Measure live end-to-end decoding + hand + face + pose + segmentation + model timing on test videos."""
    hand_ms_all, face_ms_all, pose_ms_all, total_ms_all = [], [], [], []
    events_delivered = {}
    with HolisticTracker(
        hand_model=HAND_MODEL_PATH,
        face_interval_ms=100,
        pose_interval_ms=120,
        full_frame_face_fallback=True,
        stagger_pose=True,
    ) as tracker:
        base_ts = 0
        for entry, _ in entries_and_reviews:
            seq = load_sequence(dataset, entry)
            aspect = seq.height / seq.width if seq.width else 1.0
            segmenter = WordSegmenter(profile=BODY_AWARE_WORD_PROFILE, end_hold=True)
            buf = []
            events = []
            tracker.reset_state()
            last_raw_ts = -1
            with closing(frame_stream(entry.video.path)) as stream:
                for frame in stream:
                    raw_ts = max(int(frame.timestamp_ms), last_raw_ts + 1)
                    last_raw_ts = raw_ts
                    media_ts = base_ts + raw_ts
                    t0 = perf_counter()
                    hf = tracker.observe(frame.bgr, media_ts)
                    buf.append((raw_ts, hf.hands, hf.face, hf.upper_body, frame.bgr is not None))
                    while buf and raw_ts - buf[0][0] > 7_000:
                        buf.pop(0)
                    clip = segmenter.update(raw_ts, hf.hands, aspect=aspect, valid=frame.bgr is not None)
                    if clip is not None:
                        feat = extract_body_aware_features(buf, aspect=aspect, start_ms=clip.start_ms, end_ms=clip.end_ms)
                        dec = model.predict_features(feat)
                        if dec.label is not None:
                            if segmenter.boundary == "held_after_motion":
                                segmenter.confirm_end_hold()
                            events.append(dec.label)
                    total_ms_all.append((perf_counter() - t0) * 1000)
                    hand_ms_all.append(hf.hand_ms)
                    face_ms_all.append(hf.face_ms)
                    pose_ms_all.append(hf.pose_ms)
            base_ts += max(last_raw_ts, 0) + 1000
            events_delivered[entry.id] = events
    def stats(arr):
        a = np.asarray(arr, dtype=float)
        return {"mean_ms": float(a.mean()), "median_ms": float(np.median(a)), "p95_ms": float(np.percentile(a, 95))}
    mean_tot = float(np.mean(total_ms_all))
    return {
        "videos": len(entries_and_reviews),
        "frames": len(total_ms_all),
        "processing_fps": 1000.0 / mean_tot if mean_tot > 0 else 0.0,
        "total_per_frame": stats(total_ms_all),
        "hand_stage": stats(hand_ms_all),
        "face_stage_amortized": stats(face_ms_all),
        "pose_stage_amortized": stats(pose_ms_all),
        "face_calls": tracker.face_tracker.calls if tracker.face_tracker is not None else 0,
        "pose_calls": tracker.body_tracker.calls if tracker.body_tracker is not None else 0,
        "events": events_delivered,
    }


def _augment_training_live_windows(train_trials: list[dict]) -> list[dict]:
    """Append distinct causal live-segment windows from training videos without touching validation/test."""
    augmented = list(train_trials)
    for t in train_trials:
        iso = t["isolated_features"]
        seen_spans = {(iso.start_ms, iso.end_ms)} if iso is not None else set()
        for boundary, _ts, clip, live_feat in t["live_windows"]:
            if live_feat is None:
                continue
            span = (live_feat.start_ms, live_feat.end_ms)
            if span in seen_spans:
                continue
            seen_spans.add(span)
            augmented.append({**t, "isolated_features": live_feat})
    return augmented


def train_body_words(
    dataset: Path = EXPANDED_DATASET,
    parent: Path = DEFAULT_WORD_DATASET,
    holistic_cache: Path = HOLISTIC_CACHE,
    v5_model_dir: Path = V5_MODEL,
    v1_model_dir: Path = DEFAULT_BODY_WORD_MODEL,
    v2_model_dir: Path = DEFAULT_BODY_V2_MODEL,
    output: Path = DEFAULT_BODY_V2_MODEL,
    *,
    target_words: tuple[str, ...] = BODY_V2_WORDS,
    label_promotions: dict[tuple[str, str], str] | None = None,
    feature_set: str = "v2",
    publisher_baseline: bool = False,
    validation_only: bool = False,
    benchmark_media: bool = False,
    curated_v4_grid: bool = False,
    curated_v7_grid: bool = False,
    curated_v8_grid: bool = False,
) -> dict:
    if not validation_only and (output.exists() or output.is_symlink()):
        raise FileExistsError(f"Choose a new output directory: {output}.")
    if label_promotions is None:
        label_promotions = {k: v for k, v in DEFAULT_PROMOTIONS.items() if v in target_words}
    holistic_summary = check_holistic_cache(dataset, holistic_cache)
    partitions, _, manifest, statuses = _body_partitions(
        dataset, parent, publisher_baseline, target_words, label_promotions,
    )

    use_curated = curated_v4_grid or curated_v7_grid or curated_v8_grid
    train_trials = [
        _extract_trial(e, r, dataset, holistic_cache, include_replay=use_curated,
                       target_words=target_words, label_promotions=label_promotions)
        for e, r in partitions["training"]
    ]
    fit_trials = _augment_training_live_windows(train_trials) if use_curated else train_trials
    val_trials = [
        _extract_trial(e, r, dataset, holistic_cache, include_replay=True,
                       target_words=target_words, label_promotions=label_promotions)
        for e, r in partitions["validation"]
    ]
    for sp_name, rows_list in (("training", train_trials), ("validation", val_trials)):
        present_labels = {t["label"] for t in rows_list}
        missing = set(target_words) - present_labels
        if missing:
            raise ValueError(f"{sp_name} split is missing target words: {', '.join(sorted(missing))}.")

    # Hyperparameter & weight selection strictly on validation (never touching testing).
    candidates = []
    if curated_v8_grid:
        grid = [
            (c_reg, (1.0, 0.9, 1.1, 1.1), 0.06, 0.06, 0.85, q_scale, pw, 2.0, pk, True)
            for c_reg in (0.40, 0.50)
            for q_scale in (0.25, 0.30)
            for pw in (2.0, 2.5, 3.0)
            for pk in (1, 2)
        ]
    elif curated_v7_grid:
        grid = [
            (c_reg, weights, 0.06, 0.06, 0.85, 0.25, pw, 2.0, 1, False)
            for c_reg in (0.40, 0.50, 0.80)
            for pw in (1.5, 2.0, 2.5)
            for weights in ((1.0, 0.9, 1.1, 1.1), (1.0, 1.0, 1.3, 1.2))
        ]
    elif curated_v4_grid:
        grid = [
            (c_reg, weights, wm, om, bp, q_scale, 1.5, 2.0, 1, False)
            for q_scale, c_vals in ((0.0, (0.22, 0.30)), (0.15, (0.20,)), (0.20, (0.20,)), (0.25, (0.18,)))
            for c_reg in c_vals
            for bp in (0.85,)
            for weights in ((1.0, 0.9, 1.1, 1.1), (1.0, 1.0, 1.3, 1.2))
            for wm, om in ((0.06, 0.06), (0.06, 0.08))
        ]
    elif len(target_words) > 6:
        grid = [
            (c_reg, weights, wm, om, bp, 0.0, 0.0, 2.0, 1, False)
            for c_reg in (0.5, 1.0, 2.0)
            for weights in ((1.0, 0.9, 1.1, 1.1), (1.0, 1.1, 1.3, 1.3))
            for wm in (0.10, 0.12)
            for om in (0.08, 0.10)
            for bp in (0.5, 0.7)
        ]
    else:
        grid = [
            (c_reg, weights, 0.12, 0.08, 1.0, 0.0, 0.0, 2.0, 1, False)
            for c_reg in (0.25, 0.5, 1.0, 2.0)
            for weights in ((1.0, 0.9, 1.1, 1.1), (1.0, 1.1, 1.3, 1.3), (0.8, 1.0, 1.2, 1.2), (1.0, 1.0, 1.4, 1.2))
        ]
    for c_reg, weights, wm, om, bp, q_scale, pw, pg, pk, nup in grid:
        raw = _fit_candidate(
            fit_trials, target_words=target_words, feature_set=feature_set,
            c_reg=c_reg, weights=weights, word_margin=wm, other_margin=om, balance_power=bp,
            quad_scale=q_scale, proto_weight=pw, proto_gamma=pg,
            proto_k=pk, neutral_unseen_pair=nup,
            include_other_prototypes=use_curated, spatial_corroborated=use_curated,
        )
        calibrated = _calibrate_on_validation(raw, val_trials, strict_curated=use_curated)
        val_iso = _evaluate_body_model(calibrated, val_trials, stream=False)
        val_live = _evaluate_body_model(calibrated, val_trials, stream=True)
        val_pref = _evaluate_prefixes(calibrated, val_trials)
        false_accepts = val_iso["false_accepts_other"] + val_live["false_accepts_other"]
        macro_iso = val_iso["macro_f1"] if len(target_words) > 6 else sum(v["accuracy"] for v in val_iso["per_word"].values()) / len(target_words)
        macro_live = val_live["macro_f1"] if len(target_words) > 6 else sum(v["accuracy"] for v in val_live["per_word"].values()) / len(target_words)
        causal_pref_rate = val_pref["causal_live_accepted"] / max(1, val_pref["total_targets"])
        iso_pref_rate = val_pref["isolated_accepted"] / max(1, val_pref["total_targets"])
        if curated_v7_grid or curated_v8_grid:
            score = ((macro_live + macro_iso) - 0.04 * max(0, false_accepts - 6), -false_accepts, val_live["target_correct"] + val_iso["target_correct"], -c_reg)
        elif curated_v4_grid:
            score = (-max(0, false_accepts - 8), macro_live + macro_iso, -false_accepts, val_live["target_correct"] + val_iso["target_correct"], -c_reg)
        else:
            score = (-false_accepts, 2.0 * macro_live + macro_iso - 2.0 * causal_pref_rate, -causal_pref_rate, -iso_pref_rate, -c_reg)
        candidates.append((score, (c_reg, weights, wm, om, bp, q_scale, pw, pg, pk, nup), calibrated, val_iso, val_live, val_pref))

    best = max(candidates, key=lambda item: item[0])
    _, (best_c, best_weights, best_wm, best_om, best_bp, best_qs, best_pw, best_pg, best_pk, best_nup), model, val_iso, val_live, val_pref = best

    report = {
        "dataset": str(dataset),
        "inventory_sha256": file_digest(dataset / "inventory.json"),
        "holistic_cache": str(holistic_cache),
        "holistic_summary": holistic_summary,
        "target_words": list(target_words),
        "feature_set": feature_set,
        "label_promotions": {f"{k[0]}:{k[1]}": v for k, v in label_promotions.items()},
        "publisher_baseline": publisher_baseline,
        "review_status_counts": dict(statuses),
        "selected_hyperparameters": {
            "C": best_c, "weights": best_weights,
            "word_margin": best_wm, "other_margin": best_om, "balance_power": best_bp,
            "quad_scale": best_qs, "proto_weight": best_pw, "proto_gamma": best_pg,
            "proto_k": best_pk, "neutral_unseen_pair": best_nup,
        },
        "coverage": {
            "training": _coverage_summary(train_trials),
            "validation": _coverage_summary(val_trials),
        },
        "validation_isolated": val_iso,
        "validation_live_replay": val_live,
        "validation_prefixes": val_pref,
        "min_confidence": model.min_confidence,
        "max_ood": model.max_ood,
    }
    if validation_only:
        return report

    # Freeze model and evaluate once on held-out testing partition.
    test_trials = [
        _extract_trial(e, r, dataset, holistic_cache, include_replay=True,
                       target_words=target_words, label_promotions=label_promotions)
        for e, r in partitions["testing"]
    ]
    test_iso = _evaluate_body_model(model, test_trials, stream=False)
    test_live = _evaluate_body_model(model, test_trials, stream=True)
    test_pref = _evaluate_prefixes(model, test_trials)

    v5_eval = json.loads((v5_model_dir / "evaluation.json").read_text(encoding="utf-8"))
    report.update({
        "coverage": report["coverage"] | {"testing": _coverage_summary(test_trials)},
        "testing_isolated": test_iso,
        "testing_live_replay": test_live,
        "testing_prefixes": test_pref,
        "v5_baseline": {
            "model_dir": str(v5_model_dir),
            "model_sha256": file_digest(v5_model_dir / "model.json"),
            "validation": _summarize_v5(v5_eval, "validation"),
            "testing": _summarize_v5(v5_eval, "testing"),
        },
        "testing_videos": [{"id": t["id"], "sha256": t["sha256"]} for t in test_trials],
    })
    if (v1_model_dir / "model.json").is_file() and v1_model_dir != output:
        v1_model = BodyAwareWordModel.load(v1_model_dir)
        shared_controls = {"good", "call"}
        shared_test = [
            t for t in test_trials
            if t["label"] in STARTER_WORDS or (t["label"] == "OTHER" and t["publisher_label"] in shared_controls)
        ]
        # Build shallow copy with STARTER labels intact for body_v1 baseline evaluation.
        v1_trials = [
            dict(t, label=(t["intended_prompt"] if t["intended_prompt"] in STARTER_WORDS else "OTHER"))
            for t in shared_test
        ]
        report["body_v1_comparison_shared_starter"] = {
            "model_dir": str(v1_model_dir),
            "model_sha256": file_digest(v1_model_dir / "model.json"),
            "clips": len(shared_test),
            "v1_isolated": _evaluate_body_model(v1_model, v1_trials, stream=False),
            "v1_live_replay": _evaluate_body_model(v1_model, v1_trials, stream=True),
        }
    if (v2_model_dir / "model.json").is_file() and v2_model_dir != output:
        v2_model = BodyAwareWordModel.load(v2_model_dir)
        v2_eval_ids = None
        if (v2_model_dir / "evaluation.json").is_file():
            v2_eval_doc = json.loads((v2_model_dir / "evaluation.json").read_text(encoding="utf-8"))
            v2_eval_ids = {row["id"] for row in v2_eval_doc.get("testing_videos", ())}
        if v2_eval_ids:
            shared_v2_test = [
                t for t in test_trials
                if t["id"] in v2_eval_ids and (t["intended_prompt"] in v2_model.labels or t["label"] == "OTHER")
            ]
        else:
            shared_v2_test = [
                t for t in test_trials
                if t["intended_prompt"] in v2_model.labels or (t["label"] == "OTHER" and t["publisher_label"] == "call")
            ]
        if shared_v2_test:
            v2_trials = [
                dict(t, label=(t["intended_prompt"] if t["intended_prompt"] in v2_model.labels else "OTHER"))
                for t in shared_v2_test
            ]
            report["body_v2_comparison_shared_6words"] = {
                "model_dir": str(v2_model_dir),
                "model_sha256": file_digest(v2_model_dir / "model.json"),
                "clips": len(shared_v2_test),
                "v2_isolated": _evaluate_body_model(v2_model, v2_trials, stream=False),
                "v2_live_replay": _evaluate_body_model(v2_model, v2_trials, stream=True),
                "candidate_on_shared_6words_isolated": _evaluate_body_model(model, v2_trials, stream=False),
                "candidate_on_shared_6words_live_replay": _evaluate_body_model(model, v2_trials, stream=True),
            }
    all_used_trials = [*train_trials, *val_trials, *test_trials]
    unique_groups = {(t["source"], t["signer_id"] or t["recording_group"] or t["id"]) for t in all_used_trials}
    unique_signers = {(t["source"], t["signer_id"]) for t in all_used_trials if t["signer_id"]}
    report["dataset_stats"] = {
        "vocabulary_size": len(target_words),
        "usable_videos": len(all_used_trials),
        "usable_feature_videos": sum(t["isolated_features"] is not None for t in all_used_trials),
        "unique_signer_ids": len(unique_signers),
        "unique_signer_or_recording_groups": len(unique_groups),
        "split_counts": {"training": len(train_trials), "validation": len(val_trials), "testing": len(test_trials)},
    }
    if benchmark_media:
        report["media_benchmark_testing"] = _benchmark_media(partitions["testing"], model, dataset)

    with staged_output(output) as stage:
        model_path = stage / "model.json"
        model_path.write_text(
            json.dumps(model.document(), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8",
        )
        t_load = perf_counter()
        BodyAwareWordModel.load(stage)
        report["model_load_ms"] = (perf_counter() - t_load) * 1000
        (stage / "evaluation.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
    return report


def _parse_promotion(spec: str) -> tuple[tuple[str, str], str]:
    src_pub, target = spec.split("=", 1)
    src, pub = src_pub.split(":", 1)
    return (src.strip(), pub.strip()), target.strip()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name, default in (
        ("dataset", EXPANDED_DATASET),
        ("parent", DEFAULT_WORD_DATASET),
        ("holistic-cache", HOLISTIC_CACHE),
        ("v5-model-dir", V5_MODEL),
        ("v1-model-dir", DEFAULT_BODY_WORD_MODEL),
        ("v2-model-dir", DEFAULT_BODY_V2_MODEL),
        ("output", DEFAULT_BODY_V3_MODEL),
    ):
        cli.add_argument(f"--{name}", type=Path, default=default)
    cli.add_argument("--words", nargs="+", default=list(BODY_V2_WORDS))
    cli.add_argument("--promote", action="append", default=[], help="Map source:publisher_label=TARGET.")
    cli.add_argument("--feature-set", choices=("v1", "v2", "v3", "v4"), default="v2")
    cli.add_argument("--publisher-baseline", action="store_true")
    cli.add_argument("--validation-only", action="store_true")
    cli.add_argument("--benchmark-media", action="store_true")
    cli.add_argument("--curated-v4", action="store_true")
    cli.add_argument("--curated-v7", action="store_true")
    cli.add_argument("--curated-v8", action="store_true")
    args = cli.parse_args()
    promotions = (
        dict(_parse_promotion(item) for item in args.promote)
        if args.promote else None
    )
    result = train_body_words(
        dataset=args.dataset,
        parent=args.parent,
        holistic_cache=args.holistic_cache,
        v5_model_dir=args.v5_model_dir,
        v1_model_dir=args.v1_model_dir,
        v2_model_dir=args.v2_model_dir,
        output=args.output,
        target_words=tuple(args.words),
        label_promotions=promotions,
        feature_set=args.feature_set,
        publisher_baseline=args.publisher_baseline,
        validation_only=args.validation_only,
        benchmark_media=args.benchmark_media,
        curated_v4_grid=args.curated_v4,
        curated_v7_grid=args.curated_v7,
        curated_v8_grid=args.curated_v8,
    )
    print("Selected:", result["selected_hyperparameters"])
    for key in ("validation_isolated", "validation_live_replay", "testing_isolated", "testing_live_replay"):
        if key in result:
            b = result[key]
            print(key, f"targets={b['target_correct']}/{b['target_total']} ({b['target_accuracy']:.1%})",
                  f"unknown_fa={b['false_accepts_other']}/{b['control_total']}",
                  {w: f"{m['correct']}/{m['videos']}" for w, m in b["per_word"].items()})
