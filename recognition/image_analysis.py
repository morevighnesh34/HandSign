"""Single-image hybrid ISL analysis using hands, body, face, and controlled 4-state confidence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from config.settings import HAND_MODEL_PATH
from dataset.media import IMAGE_EXTENSIONS, MediaError, decode_image
from hand_features import FeatureExtractor
from hand_tracking.body import POSE_MODEL
from hand_tracking.face import FACE_MODEL
from hand_tracking.holistic import HolisticTracker
from hand_tracking.visualization import draw_holistic_overlay
from recognition.confidence_state import (
    DEFAULT_NUMBER_PROFILE,
    DEFAULT_STATIC_ALPHABET_PROFILE,
    ConfidenceDecision,
    RecognitionState,
    classify_confidence_state,
)
from recognition.hybrid_features import HybridObservation, extract_hybrid_observation
from recognition.live_models import (
    ALPHABET_MIN_MODEL_SCORE,
    ALPHABET_SCORE_FLOORS,
    LETTERS_ONLY_SCORE_FLOORS,
    OVERLAPPING_LETTERS,
    load_alphabet_model,
)
from recognition.pose_rejection import MIN_VOTE_MARGIN, rejection_reason, vote_margin
from recognition.sign_events import DYNAMIC_LETTERS
from recognition.static_features import TWO_HAND_COLUMNS
from recognition.video_analysis import MODEL_PATH as LEGACY_STATIC_MODEL_PATH, load_static_sign_model

NUMBERS_MODEL_PATH = LEGACY_STATIC_MODEL_PATH.with_name("static_numbers_v1")


class ImageAnalysisRoute(StrEnum):
    ALPHABET = "alphabet"
    NUMBERS = "numbers"
    LEGACY_STATIC = "legacy_static"


@dataclass(frozen=True, slots=True)
class ImageAnalysisResult:
    image_path: str
    route: str
    width: int
    height: int
    detected_hands: int
    face_detected: bool
    body_detected: bool
    chest_source: str | None
    modalities_used: tuple[str, ...]
    missing_modalities: tuple[str, ...]
    decision: ConfidenceDecision
    dynamic_gesture_notice: str | None
    context_limitations: tuple[str, ...]
    detection_ms: float
    feature_ms: float
    inference_ms: float
    total_ms: float
    hybrid_features: HybridObservation | None = None
    annotated_bgr: NDArray[np.uint8] | None = None

    def to_summary_dict(self) -> dict:
        return {
            "image_path": self.image_path,
            "route": self.route,
            "size": [self.width, self.height],
            "detected_hands": self.detected_hands,
            "face_detected": self.face_detected,
            "body_detected": self.body_detected,
            "chest_source": self.chest_source,
            "modalities_used": list(self.modalities_used),
            "missing_modalities": list(self.missing_modalities),
            "state": self.decision.state.value,
            "label": self.decision.label,
            "candidate": self.decision.candidate,
            "display_label": self.decision.display_label,
            "confidence": self.decision.confidence,
            "raw_score": self.decision.raw_score,
            "runner_up": self.decision.runner_up,
            "margin": self.decision.margin,
            "reason": self.decision.reason,
            "dynamic_gesture_notice": self.dynamic_gesture_notice,
            "context_limitations": list(self.context_limitations),
            "timing_ms": {
                "detection": round(self.detection_ms, 2),
                "feature": round(self.feature_ms, 2),
                "inference": round(self.inference_ms, 2),
                "total": round(self.total_ms, 2),
            },
        }


def default_alphabet_image_model() -> Path:
    for name in ("static_alphabet_v3", "static_alphabet_v2", "static_alphabet_v1"):
        candidate = LEGACY_STATIC_MODEL_PATH.with_name(name)
        if (candidate / "model.json").is_file():
            return candidate
    return LEGACY_STATIC_MODEL_PATH.with_name("static_alphabet_v1")


def _load_route_classifier(route: ImageAnalysisRoute, model_path: Path | None):
    if route is ImageAnalysisRoute.ALPHABET:
        path = model_path or default_alphabet_image_model()
        return load_alphabet_model(path), path
    if route is ImageAnalysisRoute.NUMBERS:
        path = model_path or NUMBERS_MODEL_PATH
        if (path / "model.json").is_file():
            from recognition.classifier import StaticClassifier

            clf = StaticClassifier.load(path)
            return clf, path
        return load_static_sign_model(LEGACY_STATIC_MODEL_PATH), LEGACY_STATIC_MODEL_PATH
    path = model_path or LEGACY_STATIC_MODEL_PATH
    return load_static_sign_model(path), path


def analyze_image(
    path: Path | str,
    *,
    route: ImageAnalysisRoute | str = ImageAnalysisRoute.ALPHABET,
    model_path: Path | None = None,
    hand_model: Path = HAND_MODEL_PATH,
    face_model: Path = FACE_MODEL,
    pose_model: Path = POSE_MODEL,
    render_overlay: bool = True,
    tracker: HolisticTracker | None = None,
) -> ImageAnalysisResult:
    """Analyze a still ISL photo using hybrid landmarks and 4-state confidence logic."""
    started = perf_counter()
    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Image file not found: {source}.")
    if source.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image extension: {source.suffix or '(none)'}.")
    bgr = decode_image(source.read_bytes())
    resolved_route = ImageAnalysisRoute(route)
    classifier, _ = _load_route_classifier(resolved_route, model_path)

    owns_tracker = tracker is None
    active_tracker = tracker or HolisticTracker(
        hand_model=hand_model,
        face_model=face_model,
        pose_model=pose_model,
        static_images=True,
        verify_hashes=False,
    )
    try:
        height, width = bgr.shape[:2]
        aspect = height / width
        t_det = perf_counter()
        obs = active_tracker.observe(bgr, 0)
        det_ms = (perf_counter() - t_det) * 1000.0

        t_feat = perf_counter()
        extractor = FeatureExtractor()
        frame_feat = extractor.extract(obs.hands, frame_width=width, frame_height=height, timestamp_ms=0)
        hybrid = extract_hybrid_observation(
            frame_feat,
            obs.hands,
            face=obs.face,
            upper_body=obs.upper_body,
            aspect=aspect,
            temporal=None,
        )
        feat_ms = (perf_counter() - t_feat) * 1000.0

        t_inf = perf_counter()
        dynamic_notice = None
        if not obs.hands or hybrid.hands is None:
            decision = ConfidenceDecision(
                state=RecognitionState.UNKNOWN,
                label=None,
                candidate=None,
                confidence=None,
                raw_score=None,
                runner_up=None,
                runner_up_confidence=None,
                margin=0.0,
                reason="no_hands" if not obs.hands else "unusable_features",
            )
        else:
            vec = hybrid.hands.static_vector
            vote = classifier.predict(TWO_HAND_COLUMNS, vec)
            if resolved_route is ImageAnalysisRoute.ALPHABET:
                if vote.label in DYNAMIC_LETTERS:
                    rej = "requires_motion"
                    dynamic_notice = (
                        f"'{vote.label}' is a dynamic trajectory sign in ISL; a single image cannot "
                        "verify movement. Use Video Analysis or Live Mode for J and Z."
                    )
                elif vote.label in OVERLAPPING_LETTERS:
                    rej, _ = rejection_reason(frame_feat, vote)
                else:
                    rej = "ambiguous_model_vote" if vote_margin(vote) < MIN_VOTE_MARGIN else None
                confirm_floor = LETTERS_ONLY_SCORE_FLOORS.get(
                    vote.label, ALPHABET_SCORE_FLOORS.get(vote.label, ALPHABET_MIN_MODEL_SCORE),
                )
                decision = classify_confidence_state(
                    vote.probabilities,
                    profile=DEFAULT_STATIC_ALPHABET_PROFILE,
                    confirm_override=confirm_floor,
                    hard_rejection=rej,
                )
            elif resolved_route is ImageAnalysisRoute.NUMBERS:
                probs = {k: v for k, v in vote.probabilities.items() if k in set("0123456789")}
                if not probs:
                    decision = classify_confidence_state(
                        vote.probabilities,
                        profile=DEFAULT_NUMBER_PROFILE,
                        hard_rejection="outside_selected_vocabulary",
                    )
                else:
                    rej, _ = rejection_reason(frame_feat, vote)
                    decision = classify_confidence_state(
                        probs,
                        profile=DEFAULT_NUMBER_PROFILE,
                        hard_rejection=rej,
                    )
            else:
                rej, _ = rejection_reason(frame_feat, vote)
                decision = classify_confidence_state(
                    vote.probabilities,
                    profile=DEFAULT_NUMBER_PROFILE,
                    hard_rejection=rej,
                )
        inf_ms = (perf_counter() - t_inf) * 1000.0

        preview = None
        if render_overlay:
            preview = bgr.copy()
            draw_holistic_overlay(
                preview,
                hands=obs.hands,
                face=obs.face,
                upper_body=obs.upper_body,
                face_held=obs.face_held,
                pose_held=obs.pose_held,
                show_links=True,
            )

        limitations = list(hybrid.limitations())
        if dynamic_notice is not None and dynamic_notice not in limitations:
            limitations.insert(0, dynamic_notice)

        return ImageAnalysisResult(
            image_path=str(source),
            route=resolved_route.value,
            width=width,
            height=height,
            detected_hands=len(obs.hands),
            face_detected=obs.face is not None,
            body_detected=obs.upper_body is not None,
            chest_source=obs.upper_body.chest_source if obs.upper_body is not None else None,
            modalities_used=hybrid.modalities_used,
            missing_modalities=hybrid.missing_modalities,
            decision=decision,
            dynamic_gesture_notice=dynamic_notice,
            context_limitations=tuple(limitations),
            detection_ms=det_ms,
            feature_ms=feat_ms,
            inference_ms=inf_ms,
            total_ms=(perf_counter() - started) * 1000.0,
            hybrid_features=hybrid,
            annotated_bgr=preview,
        )
    finally:
        if owns_tracker:
            active_tracker.close()
