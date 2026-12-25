"""Body-aware multi-modal Word Mode classifier using hand, face, and upper-body features."""

import json
from dataclasses import dataclass
from math import exp, isfinite, log
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from config.paths import model_path
from recognition.word_body_features import (
    BODY_FEATURE_NAMES, FACE_FEATURE_NAMES, HAND_FEATURE_NAMES, BodyAwareFeatures,
)
from recognition.word_recognition import WORD_CONTROLS

BODY_MODEL_TASK = "isl_words_body"
BODY_MODEL_VERSION = 2
BODY_AWARE_WORD_PROFILE = "body_aware"
DEFAULT_BODY_WORD_MODEL = model_path("trained", "word_signs_body_v1")
DEFAULT_BODY_V2_MODEL = model_path("trained", "word_signs_body_v2")
DEFAULT_BODY_V3_MODEL = model_path("trained", "word_signs_body_v3")
DEFAULT_BODY_V5_MODEL = model_path("trained", "word_signs_body_v5")
DEFAULT_BODY_V6_MODEL = model_path("trained", "word_signs_body_v6")
DEFAULT_BODY_V7_MODEL = model_path("trained", "word_signs_body_v7")
DEFAULT_BODY_V8_MODEL = model_path("trained", "word_signs_body_v8")


def default_body_word_model() -> Path:
    """Return the preferred fitted body-aware Word Mode directory for live launch."""
    if (DEFAULT_BODY_V8_MODEL / "model.json").is_file():
        return DEFAULT_BODY_V8_MODEL
    if (DEFAULT_BODY_V7_MODEL / "model.json").is_file():
        return DEFAULT_BODY_V7_MODEL
    if (DEFAULT_BODY_V6_MODEL / "model.json").is_file():
        return DEFAULT_BODY_V6_MODEL
    if (DEFAULT_BODY_V5_MODEL / "model.json").is_file():
        return DEFAULT_BODY_V5_MODEL
    if (DEFAULT_BODY_V3_MODEL / "model.json").is_file():
        return DEFAULT_BODY_V3_MODEL
    if (DEFAULT_BODY_V2_MODEL / "model.json").is_file():
        return DEFAULT_BODY_V2_MODEL
    return DEFAULT_BODY_WORD_MODEL


HAND_ACTIVE_FEATURES = HAND_FEATURE_NAMES[:18]
HAND_PAIR_FEATURES = HAND_FEATURE_NAMES[18:]


def _log_softmax(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    shifted = logits - np.max(logits)
    return shifted - np.log(np.sum(np.exp(shifted)))


@dataclass(frozen=True, slots=True)
class ChannelExpert:
    """Standardized linear log-probability expert plus class prototypes for OOD gating."""

    name: str
    feature_names: tuple[str, ...]
    classes: tuple[str, ...]
    mean: NDArray[np.float64]
    scale: NDArray[np.float64]
    coef: NDArray[np.float64]
    intercept: NDArray[np.float64]
    prototypes: dict[str, NDArray[np.float64]]  # label -> (n_proto, n_features) in z-space
    weight: float = 1.0
    quad_scale: float = 0.0
    proto_weight: float = 0.0
    proto_gamma: float = 2.0
    proto_k: int = 1
    neutral_unseen: bool = False

    def __post_init__(self) -> None:
        if len(self.mean) != len(self.feature_names) or len(self.scale) != len(self.feature_names):
            raise ValueError(f"Channel {self.name} scaler dimensions mismatch.")
        expected_cols = len(self.feature_names) * (2 if self.quad_scale > 0.0 else 1)
        if self.coef.shape != (len(self.classes), expected_cols) or self.intercept.shape != (len(self.classes),):
            raise ValueError(f"Channel {self.name} linear weights shape mismatch.")
        if self.proto_k < 1:
            raise ValueError(f"Channel {self.name} proto_k must be >= 1.")
        if not (np.isfinite(self.mean).all() and np.isfinite(self.scale).all()
                and np.isfinite(self.coef).all() and np.isfinite(self.intercept).all()):
            raise ValueError(f"Channel {self.name} contains non-finite parameters.")

    def standardize(self, vector: NDArray[np.float64]) -> NDArray[np.float64]:
        z = (np.asarray(vector, dtype=float) - self.mean) / np.maximum(self.scale, 1e-4)
        return np.clip(z, -8.0, 8.0)

    def evaluate(self, vector: NDArray[np.float64], target_classes: tuple[str, ...]) -> tuple[dict[str, float], dict[str, float]]:
        """Return `(log_probs, ood_rms_distances)` mapped over `target_classes`."""
        z = self.standardize(vector)
        x_in = np.concatenate([z, self.quad_scale * np.minimum(z * z, 16.0)]) if self.quad_scale > 0.0 else z
        logits = self.coef @ x_in + self.intercept
        min_mse_by_cls: dict[str, float] = {}
        for c in set(self.classes) | set(target_classes):
            protos = self.prototypes.get(c)
            if protos is not None and len(protos):
                diffs = protos - z[None, :]
                mses = np.mean(diffs * diffs, axis=1)
                if self.proto_k > 1 and len(mses) >= self.proto_k:
                    min_mse_by_cls[c] = float(np.mean(np.partition(mses, self.proto_k - 1)[:self.proto_k]))
                else:
                    min_mse_by_cls[c] = float(np.min(mses))
        if self.proto_weight > 0.0:
            proto_scores = np.array(
                [
                    -self.proto_gamma * min_mse_by_cls[c]
                    if c in min_mse_by_cls
                    else -self.proto_gamma * 2.5
                    for c in self.classes
                ],
                dtype=float,
            )
            logits = logits + self.proto_weight * proto_scores
        log_probs_vec = _log_softmax(logits)
        class_idx = {c: i for i, c in enumerate(self.classes)}
        fill_log = float(np.mean(log_probs_vec)) if self.neutral_unseen else (float(np.min(log_probs_vec)) - 1.5)
        log_probs = {c: float(log_probs_vec[class_idx[c]]) if c in class_idx else fill_log for c in target_classes}
        ood = {c: float(np.sqrt(min_mse_by_cls[c])) for c in target_classes if c in min_mse_by_cls}
        return log_probs, ood

    def document(self) -> dict:
        doc = {
            "name": self.name,
            "feature_names": list(self.feature_names),
            "classes": list(self.classes),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": self.intercept.tolist(),
            "prototypes": {k: v.tolist() for k, v in self.prototypes.items()},
            "weight": self.weight,
        }
        if self.quad_scale > 0.0:
            doc["quad_scale"] = self.quad_scale
        if self.proto_weight > 0.0:
            doc["proto_weight"] = self.proto_weight
            doc["proto_gamma"] = self.proto_gamma
        if self.proto_k != 1:
            doc["proto_k"] = self.proto_k
        if self.neutral_unseen:
            doc["neutral_unseen"] = True
        return doc

    @classmethod
    def from_document(cls, doc: dict) -> "ChannelExpert":
        return cls(
            name=doc["name"],
            feature_names=tuple(doc["feature_names"]),
            classes=tuple(doc["classes"]),
            mean=np.asarray(doc["mean"], dtype=float),
            scale=np.asarray(doc["scale"], dtype=float),
            coef=np.asarray(doc["coef"], dtype=float),
            intercept=np.asarray(doc["intercept"], dtype=float),
            prototypes={k: np.asarray(v, dtype=float) for k, v in doc["prototypes"].items()},
            weight=float(doc.get("weight", 1.0)),
            quad_scale=float(doc.get("quad_scale", 0.0)),
            proto_weight=float(doc.get("proto_weight", 0.0)),
            proto_gamma=float(doc.get("proto_gamma", 2.0)),
            proto_k=int(doc.get("proto_k", 1)),
            neutral_unseen=bool(doc.get("neutral_unseen", False)),
        )


@dataclass(frozen=True, slots=True)
class BodyWordDecision:
    """Prediction, confidence, rejection reason, and per-channel diagnostics."""

    label: str | None
    candidate: str | None
    distance: float | None
    runner_up: str | None
    runner_up_distance: float | None
    reason: str
    evidence: str
    confidence: float | None = None
    modalities_used: tuple[str, ...] = ()
    ood_distance: float | None = None
    channel_probs: dict[str, dict[str, float]] | None = None
    channel_ood: dict[str, dict[str, float]] | None = None


class BodyAwareWordModel:
    """Multi-modal compositional word classifier over hand, face, and upper-body experts."""

    def __init__(
        self,
        *,
        labels: tuple[str, ...],
        hand_active_expert: ChannelExpert,
        hand_pair_expert: ChannelExpert | None,
        face_expert: ChannelExpert | None,
        body_expert: ChannelExpert | None,
        min_confidence: dict[str, float],
        max_ood: dict[str, float],
        default_min_confidence: float = 0.55,
        default_max_ood: float = 2.8,
        word_margin: float = 0.12,
        other_margin: float = 0.08,
        min_duration_ms: int = 360,
        min_excursion_palm: float = 0.18,
        spatial_corroborated: bool = False,
    ) -> None:
        if (len(labels) < 2 or len(set(labels)) != len(labels)
                or any(not str(lbl).strip() or lbl in WORD_CONTROLS for lbl in labels)):
            raise ValueError("Body-aware word model requires at least two unique non-control word labels.")
        self.labels = tuple(labels)
        self.profile = BODY_AWARE_WORD_PROFILE
        self.face_context = None
        self.hand_active_expert = hand_active_expert
        self.hand_pair_expert = hand_pair_expert
        self.face_expert = face_expert
        self.body_expert = body_expert
        self.min_confidence = dict(min_confidence)
        self.max_ood = dict(max_ood)
        self.default_min_confidence = float(default_min_confidence)
        self.default_max_ood = float(default_max_ood)
        self.word_margin = float(word_margin)
        self.other_margin = float(other_margin)
        self.min_duration_ms = int(min_duration_ms)
        self.min_excursion_palm = float(min_excursion_palm)
        self.spatial_corroborated = bool(spatial_corroborated)
        self.distance_limit = 1.0  # compatibility attribute for shared reporting helpers

    @property
    def all_classes(self) -> tuple[str, ...]:
        return (*self.labels, "OTHER")

    def limit_for(self, label: str | None) -> float:
        if label is None:
            return 1.0 - self.default_min_confidence
        return 1.0 - self.min_confidence.get(label, self.default_min_confidence)

    def predict_features(self, features: BodyAwareFeatures | None) -> BodyWordDecision:
        if features is None:
            return BodyWordDecision(
                None, None, None, None, None, "word_incomplete", "none",
                confidence=None, modalities_used=(),
            )
        excursion = float(features.hand_vector[HAND_FEATURE_NAMES.index("excursion_palm")])
        if features.duration_ms < self.min_duration_ms or excursion < self.min_excursion_palm:
            return BodyWordDecision(
                None, None, None, None, None, "word_incomplete", "hands",
                confidence=0.0, modalities_used=features.modalities_used,
            )

        classes = self.all_classes
        hand_vec = features.vector_for(self.hand_active_expert.feature_names)
        if hand_vec is None:
            return BodyWordDecision(
                None, None, None, None, None, "word_incomplete", "hands",
                confidence=0.0, modalities_used=features.modalities_used,
            )
        active_experts: list[tuple[str, ChannelExpert, NDArray[np.float64]]] = [
            ("hands", self.hand_active_expert, hand_vec),
        ]
        if (self.hand_pair_expert is not None and features.active_hand_count == 2
                and features.two_hand_coverage >= 0.35):
            pair_vec = features.vector_for(self.hand_pair_expert.feature_names)
            if pair_vec is not None:
                active_experts.append(("hand_pair", self.hand_pair_expert, pair_vec))
        if self.face_expert is not None:
            face_vec = features.vector_for(self.face_expert.feature_names)
            if face_vec is not None:
                active_experts.append(("face", self.face_expert, face_vec))
        if self.body_expert is not None:
            body_vec = features.vector_for(self.body_expert.feature_names)
            if body_vec is not None:
                active_experts.append(("body", self.body_expert, body_vec))

        fused_logits = np.zeros(len(classes), dtype=float)
        total_weight = 0.0
        channel_probs: dict[str, dict[str, float]] = {}
        channel_ood: dict[str, dict[str, float]] = {}
        weighted_ood = {c: 0.0 for c in self.labels}
        ood_weight = {c: 0.0 for c in self.labels}

        for name, expert, vec in active_experts:
            lp, ood = expert.evaluate(vec, classes)
            w = expert.weight
            total_weight += w
            for idx, c in enumerate(classes):
                fused_logits[idx] += w * lp[c]
            probs_arr = np.exp(_log_softmax(np.array([lp[c] for c in classes])))
            channel_probs[name] = {c: round(float(probs_arr[i]), 4) for i, c in enumerate(classes)}
            channel_ood[name] = {c: round(float(v), 4) for c, v in ood.items()}
            for c in self.labels:
                if c in ood:
                    weighted_ood[c] += w * ood[c]
                    ood_weight[c] += w

        if total_weight > 0:
            fused_logits /= total_weight
        fused_probs_arr = np.exp(_log_softmax(fused_logits))
        fused_probs = {c: float(fused_probs_arr[i]) for i, c in enumerate(classes)}
        word_ood = {
            c: (weighted_ood[c] / ood_weight[c]) if ood_weight[c] > 0 else float("inf")
            for c in self.labels
        }

        ranked = sorted(self.labels, key=lambda c: (-fused_probs[c], word_ood[c], c))
        best = ranked[0]
        runner = ranked[1] if len(ranked) > 1 else None
        best_prob = fused_probs[best]
        runner_prob = fused_probs[runner] if runner is not None else 0.0
        other_prob = fused_probs["OTHER"]
        best_ood = word_ood[best]

        used = tuple(name for name, _, _ in active_experts)
        evidence = "+".join(m for m in ("hands", "face", "body") if m in used) or "hands"

        conf_floor = self.min_confidence.get(best, self.default_min_confidence)
        ood_ceil = self.max_ood.get(best, self.default_max_ood)

        # Generalized modality consistency guard across any expanded vocabulary:
        # withhold when hand kinematics lack support for the fused winner (blocking spatial-only
        # false positives such as hand-near-face -> FOOD / BROTHER -> THANK YOU), when spatial experts
        # strongly vote OTHER or a conflicting class, or when partial modalities have weak hand match.
        hands_prob = channel_probs["hands"].get(best, 0.0)
        pair_prob = channel_probs.get("hand_pair", {}).get(best, 0.0)
        kinematic_best = max(hands_prob, pair_prob)
        top_hw = max(self.labels, key=lambda c: channel_probs["hands"].get(c, 0.0))
        top_hw_prob = channel_probs["hands"].get(top_hw, 0.0)
        top_f_word = max(self.labels, key=lambda c: channel_probs["face"].get(c, 0.0)) if "face" in channel_probs else None
        top_b_word = max(self.labels, key=lambda c: channel_probs["body"].get(c, 0.0)) if "body" in channel_probs else None
        hands_ood = channel_ood.get("hands", {}).get(best, float("inf"))
        face_best = channel_probs.get("face", {}).get(best, 0.0)
        body_best = channel_probs.get("body", {}).get(best, 0.0)
        spatial_ok = (
            self.spatial_corroborated
            and "face" in channel_probs
            and "body" in channel_probs
            and (
                (
                    top_f_word == best
                    and top_b_word == best
                    and face_best >= 0.45
                    and body_best >= 0.45
                )
                or (
                    max(face_best, body_best) >= 0.62
                    and (face_best + body_best) >= 0.85
                    and best_prob >= 0.65
                    and channel_probs["hands"].get("OTHER", 0.0) < 0.45
                )
            )
            and hands_ood <= 1.25
            and channel_probs["hands"].get("OTHER", 0.0) < 0.72
            and kinematic_best >= 0.02
            and (
                not (top_hw == "OTHER" and top_hw_prob >= 0.45)
                or (hands_ood <= 0.85 and best_prob >= 0.72 and face_best >= 0.60 and body_best >= 0.60)
            )
        )
        disagreement = False
        if "hand_pair" in channel_probs:
            if (kinematic_best < (0.24 if self.spatial_corroborated else 0.26)
                    or (hands_prob < 0.06 and pair_prob < 0.65)) and not spatial_ok:
                disagreement = True
        elif hands_prob < (0.18 if self.spatial_corroborated else 0.22) and not spatial_ok:
            disagreement = True
        if len(active_experts) <= 2 and kinematic_best < 0.24:
            disagreement = True

        body_confirms = False
        hands_strongly_confirms = (
            self.spatial_corroborated
            and top_hw == best
            and kinematic_best >= 0.75
            and channel_probs["hands"].get("OTHER", 0.0) < 0.25
        )
        if "body" in channel_probs:
            top_body = max(self.labels, key=lambda c: channel_probs["body"].get(c, 0.0))
            body_confirms = top_body == best and channel_probs["body"].get(best, 0.0) >= 0.40
            if (not hands_strongly_confirms and channel_probs["body"].get("OTHER", 0.0) > 0.80
                    and channel_probs["body"].get(best, 0.0) < 0.08):
                disagreement = True
        if "face" in channel_probs:
            top_face = max(self.labels, key=lambda c: channel_probs["face"].get(c, 0.0))
            if (not body_confirms and not hands_strongly_confirms and top_face != best
                    and channel_probs["face"].get(top_face, 0.0) > 0.68
                    and channel_probs["face"].get(best, 0.0) < 0.12):
                disagreement = True
            if (not hands_strongly_confirms and channel_probs["face"].get("OTHER", 0.0) > 0.80
                    and channel_probs["face"].get(best, 0.0) < 0.08):
                disagreement = True
        if "face" in channel_probs and "body" in channel_probs:
            top_f = max(self.labels, key=lambda c: channel_probs["face"].get(c, 0.0))
            top_b = max(self.labels, key=lambda c: channel_probs["body"].get(c, 0.0))
            if (top_f == top_b and top_f != best
                    and channel_probs["face"].get(top_f, 0.0) > 0.55 and channel_probs["body"].get(top_b, 0.0) > 0.55
                    and channel_probs["face"].get(best, 0.0) < 0.15 and channel_probs["body"].get(best, 0.0) < 0.15):
                disagreement = True

        partial_ood_ceil = min(ood_ceil, 1.55) if len(active_experts) <= 2 else ood_ceil
        if disagreement:
            reason = "word_modality_disagreement"
        elif best_prob <= other_prob or best_prob - other_prob < self.other_margin:
            reason = "word_control_match"
        elif runner is not None and best_prob - runner_prob < self.word_margin:
            reason = "word_ambiguous"
        elif best_prob < conf_floor or not isfinite(best_ood) or best_ood > partial_ood_ceil:
            reason = "word_unknown"
        else:
            reason = "recognized"

        return BodyWordDecision(
            label=best if reason == "recognized" else None,
            candidate=best,
            distance=round(1.0 - best_prob, 4),
            runner_up=runner,
            runner_up_distance=round(1.0 - runner_prob, 4) if runner is not None else None,
            reason=reason,
            evidence=evidence,
            confidence=round(best_prob, 4),
            modalities_used=used,
            ood_distance=round(best_ood, 4) if isfinite(best_ood) else None,
            channel_probs=channel_probs,
            channel_ood=channel_ood,
        )

    def document(self) -> dict:
        doc = {
            "version": BODY_MODEL_VERSION,
            "task": BODY_MODEL_TASK,
            "profile": self.profile,
            "labels": list(self.labels),
            "hand_active_expert": self.hand_active_expert.document(),
            "hand_pair_expert": self.hand_pair_expert.document() if self.hand_pair_expert is not None else None,
            "face_expert": self.face_expert.document() if self.face_expert is not None else None,
            "body_expert": self.body_expert.document() if self.body_expert is not None else None,
            "min_confidence": self.min_confidence,
            "max_ood": self.max_ood,
            "default_min_confidence": self.default_min_confidence,
            "default_max_ood": self.default_max_ood,
            "word_margin": self.word_margin,
            "other_margin": self.other_margin,
            "min_duration_ms": self.min_duration_ms,
            "min_excursion_palm": self.min_excursion_palm,
        }
        if self.spatial_corroborated:
            doc["spatial_corroborated"] = True
        return doc

    @classmethod
    def from_document(cls, doc: dict) -> "BodyAwareWordModel":
        if doc.get("version") != BODY_MODEL_VERSION or doc.get("task") != BODY_MODEL_TASK:
            raise ValueError("Unsupported body-aware Word Mode model format.")
        return cls(
            labels=tuple(doc["labels"]),
            hand_active_expert=ChannelExpert.from_document(doc["hand_active_expert"]),
            hand_pair_expert=(ChannelExpert.from_document(doc["hand_pair_expert"])
                              if doc.get("hand_pair_expert") is not None else None),
            face_expert=(ChannelExpert.from_document(doc["face_expert"])
                         if doc.get("face_expert") is not None else None),
            body_expert=(ChannelExpert.from_document(doc["body_expert"])
                         if doc.get("body_expert") is not None else None),
            min_confidence=doc["min_confidence"],
            max_ood=doc["max_ood"],
            default_min_confidence=float(doc.get("default_min_confidence", 0.55)),
            default_max_ood=float(doc.get("default_max_ood", 2.8)),
            word_margin=float(doc.get("word_margin", 0.12)),
            other_margin=float(doc.get("other_margin", 0.08)),
            min_duration_ms=int(doc.get("min_duration_ms", 360)),
            min_excursion_palm=float(doc.get("min_excursion_palm", 0.18)),
            spatial_corroborated=bool(doc.get("spatial_corroborated", False)),
        )

    @classmethod
    def load(cls, path: Path) -> "BodyAwareWordModel":
        doc = json.loads((path / "model.json").read_text(encoding="utf-8"))
        return cls.from_document(doc)
