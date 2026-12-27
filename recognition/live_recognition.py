"""Run the shared static recognizer on an active webcam session."""

import json
import logging
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from functools import partial
from pathlib import Path
from threading import Event
from time import monotonic_ns, perf_counter

import cv2
import numpy as np
from numpy.typing import NDArray

from camera.webcam import CameraError, Webcam
from config.settings import (
    CAMERA_INDEX, FRAME_HEIGHT, FRAME_WIDTH, HAND_MODEL_PATH, MIN_HAND_DETECTION_CONFIDENCE,
    MIN_HAND_PRESENCE_CONFIDENCE, MIN_HAND_TRACKING_CONFIDENCE,
)
from dataset.media import OfflineFrame
from dataset.manifest import file_digest
from hand_features import FeatureExtractor
from hand_tracking.detector import HandDetector, HandTrackingError
from hand_tracking.body import POSE_MODEL, POSE_SHA256, BodyTracker, UpperBodyLandmarks, UpperBodyTracker
from hand_tracking.face import FACE_MODEL, FACE_MODEL_SHA256, FaceAnchors, FaceLandmarks, FaceTracker
from hand_tracking.holistic import AnchorStabilizer
from hand_tracking.landmarks import TrackedHand
from hand_tracking.visualization import draw_hands, draw_holistic_overlay
from recognition.confidence_state import ConfidenceDecision, RecognitionState, TemporalConfidenceAccumulator
from recognition.dynamic_jz import LETTERS as MOTION_LETTERS, DynamicModel, MotionSegmenter
from recognition.hybrid_features import TemporalHybridTracker, extract_hybrid_observation
from recognition.live_confidence import (
    dynamic_motion_confidence, load_numbers_v1_model, static_pose_confidence, word_confidence_decision,
)
from recognition.live_models import LiveVocabulary, classify_live_pose, load_alphabet_model, vocabulary_hand_counts
from recognition.pose_rejection import MIN_VOTE_MARGIN
from recognition.prediction import LiveFrameTrace, PoseDecision
from recognition.sign_events import (
    DEFAULT_STABILIZATION, LiveSignStabilizer, SignEvent, StabilizationOptions, frame_evidence_rejection,
)
from recognition.video_analysis import (
    MODEL_PATH, AnalysisError, FramePrediction, load_static_sign_model, observe_classified_frame,
)
from recognition.word_face import face_descriptor, hand_face_position
from recognition.word_body import LiveBodyTrace
from recognition.word_body_features import (
    BodyAwareFeatures, HAND_FEATURE_NAMES, extract_body_aware_features,
)
from recognition.word_body_model import BodyAwareWordModel, BodyWordDecision
from recognition.word_recognition import (
    BODY_AWARE_WORD_PROFILE, DEFAULT_WORD_MODEL, LEGACY_WORD_PROFILE, WordClip, WordModel, WordSegmenter,
    trim_active_word_bounds,
)
from video_processing.frames import is_valid_frame
from video_processing.processor import FrameRate

LEGACY_ALPHABET_MODEL_PATH = MODEL_PATH.with_name("static_alphabet_v1")
V2_ALPHABET_MODEL_PATH = MODEL_PATH.with_name("static_alphabet_v2")
V3_ALPHABET_MODEL_PATH = MODEL_PATH.with_name("static_alphabet_v3")


def default_alphabet_model() -> Path:
    """Return static_alphabet_v3 when trained, falling back to v2, then v1."""
    if (V3_ALPHABET_MODEL_PATH / "model.json").is_file():
        return V3_ALPHABET_MODEL_PATH
    if (V2_ALPHABET_MODEL_PATH / "model.json").is_file():
        return V2_ALPHABET_MODEL_PATH
    return LEGACY_ALPHABET_MODEL_PATH


ALPHABET_MODEL_PATH = default_alphabet_model()
_LOG = logging.getLogger(__name__)
_MOTION_NOTES = {
    "waiting_for_motion": "J/Z ready · hold the start pose, move once, then pause",
    "no_hands": "J/Z ready · show your hands",
    "moving": "Following J/Z motion…",
    "settling": "Hold the end pose still…",
    "tracking_gap": "J/Z tracking interrupted · keep the moving hand visible",
    "tracking_lost": "J/Z withheld · tracking lost",
    "motion_too_small": "J/Z withheld · motion too short or small",
    "motion_too_long": "J/Z withheld · pause before trying again",
    "pause_before_next": "Pause before starting the next J/Z motion",
    "frame_size_changed": "J/Z reset after a frame-size change",
}


class LiveMode(StrEnum):
    ALPHABET = "alphabet"
    WORD = "word"


@dataclass(frozen=True, slots=True)
class LiveCameraSettings:
    index: int = CAMERA_INDEX
    width: int = FRAME_WIDTH
    height: int = FRAME_HEIGHT
    hand_model: Path = HAND_MODEL_PATH
    min_detection: float = MIN_HAND_DETECTION_CONFIDENCE
    min_presence: float = MIN_HAND_PRESENCE_CONFIDENCE
    min_tracking: float = MIN_HAND_TRACKING_CONFIDENCE
    stabilization: StabilizationOptions = DEFAULT_STABILIZATION
    vocabulary: LiveVocabulary = LiveVocabulary.ALL
    diagnostics: bool = False
    alphabet_model: Path | None = None
    dynamic_model: Path | None = None
    mode: LiveMode = LiveMode.ALPHABET
    word_model: Path = DEFAULT_WORD_MODEL
    word_end_hold: bool = False
    word_body_diagnostics: bool = False
    show_landmarks: bool = True
    show_hand_body_links: bool = True
    overlay_visible: Event | None = None
    enable_hybrid_tracking: bool = False


@dataclass(frozen=True, slots=True)
class LiveUpdate:
    image: NDArray[np.uint8] | None
    timestamp_ms: int
    detected_hands: int | None
    current_label: str | None
    accepted: SignEvent | None
    status: str
    fps: float
    processing_ms: float | None
    prediction: FramePrediction | None = None
    captured_at_ns: int | None = None
    current_model_score: float | None = None
    supported_labels: tuple[str, ...] | None = None
    model_warning: str | None = None
    emitted_events: tuple[SignEvent, ...] | None = None
    motion_note: str | None = None
    motion_distance: float | None = None
    body_aware_active: bool = False
    tracking_summary: str | None = None
    word_diagnostics: dict | None = None
    confidence: float | None = None
    confidence_state: str | None = None
    confidence_score: float | None = None
    candidate_label: str | None = None
    runner_up_label: str | None = None
    confidence_margin: float | None = None
    rejection_reason: str | None = None
    promotion_progress: float | None = None
    hybrid_modalities: tuple[str, ...] | None = None

    @property
    def accepted_events(self) -> tuple[SignEvent, ...]:
        if self.emitted_events is not None:
            return self.emitted_events
        return () if self.accepted is None else (self.accepted,)

    @property
    def sequence_additions(self) -> tuple[str, ...] | None:
        return None if self.emitted_events is None else tuple(event.label for event in self.emitted_events)

    @property
    def display_state(self) -> str:
        if self.current_label is None:
            return "blank"
        return "stable" if self.status == "stable" else "holding"


def _preview_image(frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
    if frame.ndim == 2 or frame.shape[2] == 1:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


class _LiveMotion:
    """Resolve motion and overlapping static events on the same webcam clock."""

    def __init__(self, model: DynamicModel, diagnostics: bool, *, rest_ms: int = 220) -> None:
        self.model = model
        self.diagnostics = diagnostics
        self.segmenter = MotionSegmenter(rest_ms=rest_ms)
        self.note = _MOTION_NOTES["waiting_for_motion"]
        self.distance: float | None = None
        self.last_decision: object | None = None
        self._pending: list[SignEvent] = []
        self._motion_event: SignEvent | None = None
        self._feedback_until = -1
        self._suppressed_start: int | None = None

    def is_feedback_active(self, time_ms: int) -> bool:
        return self.last_decision is not None and time_ms <= self._feedback_until

    def preview_candidate(self) -> str | None:
        """Return J or Z only when an in-progress dynamic stroke passes all rejection gates."""
        if not self.segmenter.in_progress:
            return None
        motion = self.segmenter.preview_motion()
        if motion is None:
            return None
        dec = self.model.predict(motion)
        return dec.label

    def temporal_snapshot(self) -> dict[str, object]:
        rows = self.segmenter._rows
        duration_ms = (rows[-1].timestamp_ms - rows[0].timestamp_ms) if len(rows) >= 2 else 0
        return {
            "window_frames": len(rows),
            "window_duration_ms": int(duration_ms),
            "min_frames": 6,
            "min_duration_ms": 260,
            "ready": bool(len(rows) >= 6 and duration_ms >= 260),
            "segment_state": self.segmenter.status,
            "in_progress": bool(self.segmenter.in_progress),
            "continuous_active": True,
        }

    def update(self, time_ms: int, hands: tuple[TrackedHand, ...], aspect: float,
               current: SignEvent | None, accepted: SignEvent | None) -> tuple[SignEvent | None, tuple[SignEvent, ...]]:
        motion = self.segmenter.update(time_ms, hands, aspect=aspect)
        if accepted is not None:
            self._pending.append(accepted)
        event = None
        if motion is not None:
            decision = self.model.predict(motion)
            self.last_decision = decision
            outcome = f"J/Z accepted {decision.label}" if decision.label else f"J/Z withheld · {decision.reason.replace('_', ' ')}"
            distance = f" · distance {decision.distance:.3f}" if decision.distance is not None else ""
            self.note = outcome + distance
            self._feedback_until = time_ms + 700
            if self.diagnostics:
                _LOG.info("live_motion %s", json.dumps({
                    "time_ms": time_ms, "motion_start_ms": motion.start_ms, "motion_end_ms": motion.end_ms,
                    "supporting_frames": motion.frames, "hand_count": motion.hand_count,
                    "distance_limit": self.model.max_distance, **asdict(decision),
                }, separators=(",", ":")))
            if decision.label is not None:
                duration = motion.end_ms - motion.start_ms
                event = SignEvent(decision.label, motion.start_ms, motion.end_ms, duration,
                                  motion.frames, duration, None, motion.hand_count)
                self._motion_event, self.distance = event, decision.distance
                if current is not None and any(item.start_ms == current.start_ms and item.end_ms > motion.start_ms
                                               for item in self._pending):
                    self._suppressed_start = current.start_ms
                self._pending = [item for item in self._pending if item.end_ms <= motion.start_ms]
                self._pending.append(event)
            else:
                self._motion_event, self.distance = None, None
        elif self.segmenter.in_progress or time_ms > self._feedback_until:
            self.note = _MOTION_NOTES[self.segmenter.status]
            if time_ms > self._feedback_until and not self.segmenter.in_progress:
                self.last_decision = None

        if self.segmenter.in_progress:
            if current is not None and any(item.start_ms == current.start_ms for item in self._pending):
                current = None
            return current, ()

        emitted = tuple(self._pending)
        self._pending.clear()
        if event is None and emitted:
            self._motion_event = None
        if self._motion_event is not None and time_ms <= self._feedback_until:
            return self._motion_event, emitted
        if current is not None and current.start_ms == self._suppressed_start:
            current = None
        return current, emitted


class _LiveWords:
    def __init__(self, model: WordModel | BodyAwareWordModel | None, diagnostics: bool,
                 *, end_hold: bool = False, continuous: bool = False) -> None:
        self.model = model
        self.diagnostics = diagnostics
        self.continuous = bool(continuous)
        self.is_body_aware = isinstance(model, BodyAwareWordModel)
        profile = (BODY_AWARE_WORD_PROFILE if self.is_body_aware else
                   model.profile if model is not None else LEGACY_WORD_PROFILE)
        complete_on_lower = bool(self.continuous and self.is_body_aware)
        self._segmenter = WordSegmenter(
            profile=profile,
            end_hold=False if complete_on_lower else (True if self.is_body_aware else end_hold),
            complete_on_all_lowered=complete_on_lower,
        )
        self.scored_clip: WordClip | None = None
        self._word: SignEvent | None = None
        self._distance: float | None = None
        self._status = "word_ready"
        self._until = -1
        self._positions = deque()
        self._holistic_window = deque()
        self.last_decision: BodyWordDecision | None = None
        self.last_features_status = "waiting"
        self.last_segment_bounds: tuple[int, int] | None = None
        self.last_confidence: float | None = None
        self.last_rejection_reason: str | None = None
        self.last_predicted_word: str | None = None
        self.last_confidence_decision: ConfidenceDecision | None = None

        # Continuous live-signing window & duplicate/cooldown state
        self._stroke_start_ms: int | None = None
        self._last_active_stroke_start_ms: int | None = None
        self._last_eval_ms: int = -1
        self._cooldown_until_ms: int = -1
        self._last_confirmed_label: str | None = None
        self._last_confirmed_at_ms: int = -1
        self._motion_resumed_since_confirm: bool = True
        self._had_post_confirm_pause: bool = False
        self._prev_palm: tuple[float, float, float] | None = None
        self._prev_hand_count: int = 0
        self._stroke_bounds: tuple[np.ndarray, np.ndarray, float] | None = None
        self._last_motion_ms: int = -1
        self._settled_since_ms: int | None = None
        self._pause_finalized_at_ms: int = -1
        self._window_frames: int = 0
        self._window_duration_ms: int = 0
        self._last_eval_until_ms: int = -1
        self._last_eval_status: str = "word_ready"
        self._stroke_votes: deque[tuple[int, str | None, float]] = deque(maxlen=32)
        self._episode_windows: deque[tuple[int, int, BodyWordDecision, BodyAwareFeatures]] = deque(maxlen=32)
        self.lifecycle_state: str = "WAITING"
        self._confirmed_hold_until_ms: int = -1
        self._confirmed_hold_dec: ConfidenceDecision | None = None
        self._confirmed_hold_event: SignEvent | None = None

    def temporal_snapshot(self) -> dict[str, object]:
        min_frames = 6
        min_dur = int(self.model.min_duration_ms) if self.is_body_aware and self.model is not None else 360
        if self.continuous and self._stroke_start_ms is not None:
            win_frames = self._window_frames
            win_dur = self._window_duration_ms
        else:
            rows = self._segmenter._rows
            win_frames = len(rows)
            win_dur = (rows[-1][0] - rows[0][0]) if len(rows) >= 2 else 0
        return {
            "window_frames": int(win_frames),
            "window_duration_ms": int(win_dur),
            "min_frames": min_frames,
            "min_duration_ms": min_dur,
            "ready": bool(win_frames >= min_frames and win_dur >= min_dur),
            "segment_state": self._segmenter.status,
            "lifecycle_state": self.lifecycle_state,
            "in_progress": bool(win_frames > 0),
            "continuous_active": self.continuous,
        }

    def _reset_continuous_stroke(self, time_ms: int | None = None) -> None:
        self._stroke_start_ms = time_ms
        self._last_active_stroke_start_ms = time_ms
        self._stroke_bounds = None
        self._settled_since_ms = None
        if time_ms is None:
            self._stroke_votes.clear()
            self._episode_windows.clear()

    def _update_continuous_kinematics(self, time_ms: int, hands: tuple[TrackedHand, ...], aspect: float, valid: bool) -> None:
        if not valid or not hands:
            self._prev_palm = None
            self._prev_hand_count = 0
            self._settled_since_ms = None
            if not hands and time_ms - self._last_motion_ms > 450:
                self._stroke_start_ms = None
                self._stroke_bounds = None
                if time_ms - self._last_confirmed_at_ms > 450:
                    self._last_confirmed_label = None
                    self._motion_resumed_since_confirm = True
            self._window_frames = 0
            self._window_duration_ms = 0
            return

        # Median palm coordinate normalized by palm size.
        xs, ys, scales = [], [], []
        for h in hands:
            pts = h.observation.landmarks
            px = float(sum(pts[i].x for i in (0, 5, 9, 13, 17)) / 5.0)
            py = float(aspect * sum(pts[i].y for i in (0, 5, 9, 13, 17)) / 5.0)
            s = float(np.hypot(pts[9].x - pts[0].x, aspect * (pts[9].y - pts[0].y)))
            xs.append(px)
            ys.append(py)
            scales.append(max(0.015, s))
        med_scale = float(np.median(scales))
        palm_xy = np.array([float(np.median(xs)), float(np.median(ys))], dtype=float)
        palm = (float(palm_xy[0]), float(palm_xy[1]), med_scale)

        step_palms = 0.0
        if self._prev_palm is not None:
            step_palms = float(np.hypot(palm[0] - self._prev_palm[0], palm[1] - self._prev_palm[1]) / med_scale)
        moving = step_palms >= 0.055
        self._prev_palm = palm

        if moving:
            self._last_motion_ms = time_ms
            self._settled_since_ms = None
            if self._stroke_start_ms is None:
                self._stroke_start_ms = max(0, time_ms - 120)
            if not self._motion_resumed_since_confirm and (self._had_post_confirm_pause or time_ms >= self._cooldown_until_ms):
                self._motion_resumed_since_confirm = True
                self._stroke_start_ms = max(0, time_ms - 80)
                self._stroke_bounds = None
        else:
            if self._settled_since_ms is None:
                self._settled_since_ms = time_ms
            if not self._motion_resumed_since_confirm and (time_ms - self._settled_since_ms) >= 180:
                self._had_post_confirm_pause = True

        # Preserve multi-phase 1<->2 hand transitions (e.g. GOOD MORNING, YESTERDAY, THANK YOU)
        # while the segmenter is actively collecting until all hands lower.
        self._prev_hand_count = len(hands)

        if self._stroke_start_ms is None:
            self._stroke_start_ms = time_ms

        # Advance _stroke_start_ms past idle stillness when excursion in the current window is still minimal,
        # OR during post-confirmation hold before movement resumes for the next sign!
        idle_hold = (
            not self._motion_resumed_since_confirm
            or (self._stroke_excursion_palms() < 0.20 and time_ms - max(self._last_motion_ms, self._stroke_start_ms) >= 320)
        )
        if idle_hold and not moving:
            trimmed = max(self._stroke_start_ms, time_ms - 180)
            if trimmed > self._stroke_start_ms:
                self._stroke_start_ms = trimmed
                self._stroke_bounds = None

        if self._stroke_bounds is None:
            self._stroke_bounds = (palm_xy.copy(), palm_xy.copy(), med_scale)
        else:
            lo, hi, s_prev = self._stroke_bounds
            np.minimum(lo, palm_xy, out=lo)
            np.maximum(hi, palm_xy, out=hi)
            self._stroke_bounds = (lo, hi, 0.5 * s_prev + 0.5 * med_scale)

        # Bound stroke window strictly to recent signing history (<= 4.2 s).
        if time_ms - self._stroke_start_ms > 4_200:
            self._stroke_start_ms = time_ms - 2_600
        self._last_active_stroke_start_ms = self._stroke_start_ms

        win_start = self._stroke_start_ms
        recent_rows = [r for r in self._holistic_window if r[0] >= win_start and r[4] and r[1]]
        self._window_frames = len(recent_rows)
        self._window_duration_ms = (recent_rows[-1][0] - recent_rows[0][0]) if len(recent_rows) >= 2 else 0

    def _stroke_excursion_palms(self) -> float:
        if self._stroke_bounds is None:
            return 0.0
        lo, hi, med_scale = self._stroke_bounds
        return float(np.linalg.norm(hi - lo) / max(0.015, med_scale))

    def _evaluate_body_window(self, window_rows: list, aspect: float, start_ms: int, end_ms: int):
        features = extract_body_aware_features(window_rows, aspect=aspect, start_ms=start_ms, end_ms=end_ms)
        decision = self.model.predict_features(features)
        return features, decision

    def _accept_body_event(
        self,
        decision: BodyWordDecision,
        _features: object,
        *,
        start_ms: int,
        end_ms: int,
        frame_count: int,
        hands_count: int,
        time_ms: int,
    ) -> SignEvent | None:
        if decision.label is None:
            return None
        if self.continuous:
            same_burst = (
                decision.label == self._last_confirmed_label
                and self._last_confirmed_at_ms >= 0
                and (
                    (time_ms - self._last_confirmed_at_ms < (450 if self._segmenter._complete_on_all_lowered else 1_550))
                    or (not self._motion_resumed_since_confirm and time_ms < self._cooldown_until_ms + 350)
                )
            )
            if same_burst:
                return None
            if time_ms < self._cooldown_until_ms and decision.label == self._last_confirmed_label:
                return None
        score = round(float(decision.confidence), 4) if decision.confidence is not None else None
        duration = max(1, end_ms - start_ms)
        event = SignEvent(
            decision.label, start_ms, end_ms, duration,
            frame_count, duration, score, hands_count,
        )
        if self.continuous:
            self._last_confirmed_label = decision.label
            self._last_confirmed_at_ms = time_ms
            self._motion_resumed_since_confirm = False
            self._had_post_confirm_pause = False
            self._cooldown_until_ms = time_ms + (350 if self._segmenter._complete_on_all_lowered else 750)
            self._stroke_votes.clear()
            self._episode_windows.clear()
            self._reset_continuous_stroke(None)
        return event

    def _continuous_temporal_consistent(
        self,
        window_list: list,
        aspect: float,
        used_start: int,
        end_ms: int,
        decision: BodyWordDecision,
        features: BodyAwareFeatures | None,
        conf_dec: ConfidenceDecision,
        *,
        completed_on_lower: bool = False,
    ) -> tuple[bool, str | None]:
        """Require multi-window stability, sufficient excursion, and CONFIRMED margin before emitting."""
        if decision.label is None or features is None:
            return False, decision.reason
        excursion = float(features.hand_vector[HAND_FEATURE_NAMES.index("excursion_palm")])
        if excursion < max(self.model.min_excursion_palm, 0.25):
            return False, "word_incomplete"
        if conf_dec.state is not RecognitionState.CONFIRMED or conf_dec.label != decision.label:
            return False, conf_dec.reason

        prior = [
            (ts, cand, conf)
            for ts, cand, conf in self._stroke_votes
            if used_start - 160 <= ts <= end_ms and cand is not None
        ]
        agreeing_prior = sum(1 for _, cand, conf in prior if cand == decision.label and conf >= 0.42)
        competing_prior = sum(1 for _, cand, conf in prior if cand != decision.label and conf >= 0.62)
        if agreeing_prior >= 2 and (completed_on_lower or competing_prior == 0):
            return True, None

        # Verify stability on an interior sub-window so a 1-frame boundary jitter cannot trigger emission.
        dur = end_ms - used_start
        sub_dec = None
        if dur >= self.model.min_duration_ms + 140:
            _, sub_dec = self._evaluate_body_window(window_list, aspect, used_start, end_ms - 120)
        elif dur >= self.model.min_duration_ms + 80:
            _, sub_dec = self._evaluate_body_window(window_list, aspect, used_start + 80, end_ms)

        sub_agrees = (
            sub_dec is not None
            and sub_dec.candidate == decision.label
            and (sub_dec.confidence or 0.0) >= 0.44
        )
        if not completed_on_lower and competing_prior > agreeing_prior + 1 and not sub_agrees:
            return False, "word_ambiguous"
        floor = float(self.model.min_confidence.get(decision.label, self.model.default_min_confidence))
        if (
            agreeing_prior == 0
            and not sub_agrees
            and (decision.confidence or 0.0) < (floor + 0.03 if completed_on_lower else 0.78)
        ):
            return False, "word_insufficient_temporal_consistency"
        return True, None

    def _select_best_episode_decision(
        self,
        window_list: list,
        aspect: float,
        clip_start: int,
        clip_end: int,
    ) -> tuple[BodyAwareFeatures | None, BodyWordDecision, ConfidenceDecision, int, int, bool, str | None]:
        """Evaluate full and active-trimmed episode bounds (plus multi-gesture split only when concatenated)."""
        min_dur = int(self.model.min_duration_ms)
        act_start, act_end = trim_active_word_bounds(
            window_list, aspect, clip_start, clip_end, min_duration_ms=min_dur,
        )
        act_dur = max(1, act_end - act_start)
        raw_spans: list[tuple[int, int]] = [(act_start, act_end)]
        if abs(act_start - clip_start) >= 120 or abs(clip_end - act_end) >= 120:
            raw_spans.append((clip_start, clip_end))

        completed_boundary = self._segmenter.boundary in ("lowered_to_rest", "lowered_then_clear", "hands_released")
        evaluated: list[tuple[tuple[float, ...], BodyAwareFeatures | None, BodyWordDecision, ConfidenceDecision, int, int, bool, str | None]] = []

        def eval_span(s: int, e: int) -> tuple[tuple[float, ...], BodyAwareFeatures | None, BodyWordDecision, ConfidenceDecision, int, int, bool, str | None]:
            feat, dec = self._evaluate_body_window(window_list, aspect, s, e)
            cd = word_confidence_decision(dec, self.model)
            ok = False
            reason = dec.reason
            if dec.label is not None and feat is not None and cd.state is RecognitionState.CONFIRMED:
                ok, c_reason = self._continuous_temporal_consistent(
                    window_list, aspect, s, e, dec, feat, cd, completed_on_lower=completed_boundary,
                )
                reason = None if ok else c_reason
            cov = min(1.0, (e - s) / act_dur)
            conf_val = float(dec.confidence or 0.0)
            ood_val = float(dec.ood_distance or 0.0)
            if ok and dec.label is not None:
                rank_key = (
                    2.0,
                    conf_val + 0.14 * cov + 0.15 * max(0.0, cd.margin) - 0.03 * ood_val,
                    cov,
                )
            elif cd.state is RecognitionState.TENTATIVE and dec.candidate is not None:
                rank_key = (1.0, conf_val + 0.08 * cov, max(0.0, cd.margin), cov)
            else:
                rank_key = (0.0, conf_val if dec.reason != "word_incomplete" else -1.0, cov, -ood_val)
            return rank_key, feat, dec, cd, s, e, ok, reason

        for s, e in raw_spans:
            if e - s >= min_dur:
                evaluated.append(eval_span(s, e))
        if not evaluated:
            evaluated.append(eval_span(clip_start, clip_end))

        control_blocked = any(item[2].reason == "word_control_match" for item in evaluated)
        any_confirmed = any(item[6] and item[2].label is not None for item in evaluated)
        # If the post-sign lowering tail diluted a complete dynamic word, check consensus-backed
        # recognized live windows observed while the hand(s) were up in this same episode.
        if not any_confirmed and not control_blocked:
            rec_windows = [
                (s, e, dec)
                for s, e, dec, _feat in self._episode_windows
                if clip_start <= s < e <= clip_end and (e - s) >= min_dur and dec.label is not None
            ]
            label_counts: dict[str, int] = {}
            for _, _, dec in rec_windows:
                if dec.label is not None:
                    label_counts[dec.label] = label_counts.get(dec.label, 0) + 1
            best_by_lbl: list[tuple[int, int, BodyWordDecision]] = []
            for lbl, cnt in label_counts.items():
                if cnt < 2:
                    continue
                top_w = max(
                    (w for w in rec_windows if w[2].label == lbl),
                    key=lambda w: float(w[2].confidence or 0.0) + 0.05 * ((w[1] - w[0]) / max(1, act_dur)),
                )
                best_by_lbl.append(top_w)
            for s, e, _dec in sorted(best_by_lbl, key=lambda w: float(w[2].confidence or 0.0), reverse=True)[:2]:
                if not any(abs(s - item[4]) < 100 and abs(e - item[5]) < 100 for item in evaluated):
                    evaluated.append(eval_span(s, e))

        # Only check recent stroke trim when a user kept hands raised >2.2s performing chained signs
        # without lowering between them AND neither full nor active-core span matched cleanly or control-blocked.
        any_confirmed = any(item[6] and item[2].label is not None for item in evaluated)
        if not any_confirmed and not control_blocked and act_dur >= 2_200:
            stroke_s = self._stroke_start_ms if self._stroke_start_ms is not None else self._last_active_stroke_start_ms
            if stroke_s is not None and clip_start + 220 <= stroke_s <= act_end - min_dur:
                if not any(abs(stroke_s - item[4]) < 120 and abs(act_end - item[5]) < 120 for item in evaluated):
                    evaluated.append(eval_span(stroke_s, act_end))

        best_item = max(evaluated, key=lambda item: item[0])
        _, feat, dec, cd, s, e, ok, reason = best_item
        return feat, dec, cd, s, e, ok, reason

    def update(
        self,
        time_ms: int,
        hands: tuple[TrackedHand, ...],
        aspect: float,
        *,
        valid: bool,
        face: FaceAnchors | None = None,
        face_landmarks: FaceLandmarks | None = None,
        upper_body: UpperBodyLandmarks | None = None,
    ) -> tuple[SignEvent | None, SignEvent | None, str, float | None]:
        self.scored_clip = None
        if self.model is None:
            return None, None, "word_model_missing", None
        if self.is_body_aware:
            self._holistic_window.append((time_ms, hands, face_landmarks, upper_body, valid))
            while self._holistic_window and time_ms - self._holistic_window[0][0] > 7_000:
                self._holistic_window.popleft()
            if self.continuous:
                self._update_continuous_kinematics(time_ms, hands, aspect, valid)
        elif self.model.face_context is not None:
            self._positions.append((time_ms, hand_face_position(hands, face, aspect) if valid else None))
            # The segmenter permits six seconds of signing plus its release dwell.
            while self._positions and time_ms - self._positions[0][0] > 7_000:
                self._positions.popleft()
        clip = self._segmenter.update(time_ms, hands, aspect=aspect, valid=valid, upper_body=upper_body)
        if self.continuous and clip is None and valid and hands:
            if self._segmenter.reset_reason in ("camera_gap", "tracking_gap", "long_window"):
                self._segmenter.rearm_continuous(
                    keep_recent_ms=1800 if self._segmenter.reset_reason == "long_window" else 0,
                    now_ms=time_ms,
                )
                self._episode_windows.clear()
            elif not self._segmenter._armed and not self._segmenter._awaiting_lift:
                self._segmenter.rearm_continuous()

        accepted = None
        status = self._segmenter.status
        if clip is not None:
            self.scored_clip = clip
            self.last_segment_bounds = (clip.start_ms, clip.end_ms)
            if self.is_body_aware:
                window_list = list(self._holistic_window)
                if self.continuous:
                    (
                        features, decision, conf_dec, used_start, used_end, consistent_ok, consistency_reason,
                    ) = self._select_best_episode_decision(window_list, aspect, clip.start_ms, clip.end_ms)
                    self.last_segment_bounds = (used_start, used_end)
                    self.last_decision = decision
                    self.last_confidence_decision = conf_dec
                    if not consistent_ok and self.last_confidence_decision.state is RecognitionState.CONFIRMED:
                        self.last_confidence_decision = ConfidenceDecision(
                            state=RecognitionState.TENTATIVE,
                            label=None,
                            candidate=decision.candidate,
                            confidence=self.last_confidence_decision.confidence,
                            raw_score=self.last_confidence_decision.raw_score,
                            runner_up=decision.runner_up,
                            runner_up_confidence=self.last_confidence_decision.runner_up_confidence,
                            margin=self.last_confidence_decision.margin,
                            reason=consistency_reason or "awaiting_temporal_consistency",
                            promotion_progress=0.75,
                        )
                else:
                    used_start, used_end = clip.start_ms, clip.end_ms
                    features, decision = self._evaluate_body_window(window_list, aspect, used_start, used_end)
                    if decision.label is None:
                        act_s, act_e = trim_active_word_bounds(
                            window_list, aspect, clip.start_ms, clip.end_ms, min_duration_ms=self.model.min_duration_ms,
                        )
                        if (act_s, act_e) != (used_start, used_end):
                            t_feat, t_dec = self._evaluate_body_window(window_list, aspect, act_s, act_e)
                            if t_dec.label is not None or ((t_dec.confidence or 0.0) > (decision.confidence or 0.0) and t_dec.reason != "word_incomplete"):
                                features, decision = t_feat, t_dec
                                used_start, used_end = act_s, act_e
                                self.last_segment_bounds = (used_start, used_end)
                    self.last_decision = decision
                    self.last_confidence_decision = word_confidence_decision(decision, self.model)
                    consistent_ok = decision.label is not None
                    consistency_reason = None if consistent_ok else decision.reason

                self.last_confidence = decision.confidence
                self.last_predicted_word = decision.label or decision.candidate
                self.last_rejection_reason = (
                    None if (decision.label is not None and consistent_ok)
                    else (consistency_reason or decision.reason)
                )
                self.last_features_status = (
                    f"ready:{decision.evidence}:active_hands={features.active_hand_count}/{features.hand_count}"
                    if features is not None else "unusable_features"
                )
                self._distance = decision.distance
                self._status = "stable" if (decision.label is not None and consistent_ok) else (consistency_reason or decision.reason)
                self._until = time_ms + 1_100
                if self.diagnostics:
                    _LOG.info("live_word %s", json.dumps({
                        "time_ms": time_ms,
                        "start_ms": used_start,
                        "end_ms": used_end,
                        "boundary": self._segmenter.boundary,
                        "hands": clip.hands,
                        "active_hands": features.active_hand_count if features is not None else 0,
                        "features_status": self.last_features_status,
                        "face_coverage": round(features.face_coverage, 3) if features is not None else 0.0,
                        "body_coverage": round(features.body_coverage, 3) if features is not None else 0.0,
                        "label": decision.label if consistent_ok else None,
                        "candidate": decision.candidate,
                        "confidence": decision.confidence,
                        "distance": decision.distance,
                        "runner_up": decision.runner_up,
                        "runner_up_distance": decision.runner_up_distance,
                        "ood_distance": decision.ood_distance,
                        "reason": consistency_reason if (decision.label is not None and not consistent_ok) else decision.reason,
                        "evidence": decision.evidence,
                        "modalities_used": list(decision.modalities_used),
                        "channel_probs": decision.channel_probs,
                        "channel_ood": decision.channel_ood,
                    }, separators=(",", ":"), allow_nan=False))
                if decision.label is not None and consistent_ok:
                    accepted = self._accept_body_event(
                        decision, features,
                        start_ms=used_start, end_ms=used_end,
                        frame_count=clip.frames, hands_count=clip.hands, time_ms=time_ms,
                    )
                    if accepted is not None:
                        self.lifecycle_state = "CONFIRMED"
                        self._confirmed_hold_until_ms = time_ms + 900
                        self._confirmed_hold_dec = self.last_confidence_decision
                        self._confirmed_hold_event = accepted
                        if self._segmenter.boundary == "held_after_motion":
                            self._segmenter.confirm_end_hold()
                        if self.continuous:
                            self._segmenter.rearm_continuous(
                                require_lift=(self._segmenter.boundary == "lowered_to_rest"),
                            )
                    else:
                        self.lifecycle_state = "REARMING"
                        if self.continuous:
                            self._reset_continuous_stroke(None)
                            self._segmenter.rearm_continuous(
                                require_lift=(self._segmenter.boundary == "lowered_to_rest"),
                            )
                else:
                    self.lifecycle_state = "REARMING"
                    if self.continuous:
                        self._reset_continuous_stroke(None)
                        if not self._segmenter._armed:
                            self._segmenter.rearm_continuous(
                                require_lift=(self._segmenter.boundary == "lowered_to_rest"),
                            )
                self._word = accepted
                if accepted is not None:
                    if self.continuous:
                        self._pause_finalized_at_ms = time_ms
                    return self._word, accepted, "stable", self._distance
            else:
                if self.model.face_context is not None:
                    clip = replace(clip, face=face_descriptor(self._positions, clip.start_ms, clip.end_ms))
                self.scored_clip = clip
                decision = self.model.predict(clip)
                self.last_rejection_reason = None if decision.label is not None else decision.reason
                self.last_predicted_word = decision.label or decision.candidate
                self._distance = decision.distance
                self._status = "stable" if decision.label is not None else decision.reason
                self._until = time_ms + 900
                if self.diagnostics:
                    limit = (self.model.face_context.limits[decision.candidate]
                             if decision.evidence == "hands_and_face"
                             else self.model.limit_for(decision.candidate))
                    _LOG.info("live_word %s", json.dumps({
                        "time_ms": time_ms, "start_ms": clip.start_ms,
                        "end_ms": clip.end_ms, "boundary": self._segmenter.boundary,
                        "hands": clip.hands, "face_window_available": clip.face is not None,
                        "distance_limit": limit,
                        "hand_only_vote": (asdict(self.model.predict(replace(clip, face=None)))
                                           if clip.face is not None else None),
                        **asdict(decision),
                    }, separators=(",", ":")))
                if decision.label is not None:
                    if self._segmenter.boundary == "held_after_motion":
                        self._segmenter.confirm_end_hold()
                    duration = clip.end_ms - clip.start_ms
                    accepted = SignEvent(decision.label, clip.start_ms, clip.end_ms, duration,
                                         clip.frames, duration, None, clip.hands)
                self._word = accepted
        elif status == "word_incomplete":
            self._word, self._distance = None, None
            self.last_rejection_reason = "word_incomplete"
            self.last_confidence_decision = word_confidence_decision(None, self.model, fallback_status="word_incomplete")
            self.lifecycle_state = "REARMING"
            self._status, self._until = status, time_ms + 900
            if self.continuous and valid and hands:
                self._reset_continuous_stroke(time_ms)
                self._segmenter.rearm_continuous()
        elif status not in ("word_ready", "word_wait_release", "word_wait_lift"):
            self._until = -1

        # Clear completed GREEN display hold as soon as user starts actively lifting/signing a new gesture.
        if (
            not self._segmenter._awaiting_lift
            and hands
            and self._stroke_excursion_palms() >= 0.28
            and self._motion_resumed_since_confirm
        ):
            self._confirmed_hold_until_ms = -1
            self._confirmed_hold_dec = None
            self._confirmed_hold_event = None

        # In continuous live sessions:
        # Surface GREY CANDIDATE / SIGNING preview while the gesture is actively unfolding
        # (never confirming mid-stroke or adding to Sentence Builder before completion!).
        if (
            self.continuous
            and self.is_body_aware
            and clip is None
            and valid
            and hands
            and not self._segmenter._awaiting_lift
            and time_ms >= self._cooldown_until_ms
            and self._stroke_start_ms is not None
            and self._window_duration_ms >= self.model.min_duration_ms
            and self._window_frames >= 6
            and (time_ms - self._last_eval_ms) >= 150
        ):
            self._last_eval_ms = time_ms
            window_list = list(self._holistic_window)
            seg_start = self._segmenter._rows[0][0] if self._segmenter._rows else self._stroke_start_ms
            raw_start = seg_start if self._segmenter._rows else self._stroke_start_ms
            eval_start, _ = trim_active_word_bounds(
                window_list, aspect, raw_start, time_ms, min_duration_ms=self.model.min_duration_ms,
            )
            if time_ms - eval_start >= self.model.min_duration_ms:
                feat_c, dec_c = self._evaluate_body_window(window_list, aspect, eval_start, time_ms)
                if feat_c is not None:
                    self._stroke_votes.append((time_ms, dec_c.candidate, float(dec_c.confidence or 0.0)))
                    if dec_c.candidate is not None and (dec_c.confidence or 0.0) >= 0.42:
                        self._episode_windows.append((eval_start, time_ms, dec_c, feat_c))
                    self.last_decision = dec_c
                    self.last_confidence = dec_c.confidence
                    self.last_predicted_word = dec_c.label or dec_c.candidate
                    self.last_rejection_reason = None if dec_c.label is not None else dec_c.reason
                    self.last_segment_bounds = (eval_start, time_ms)
                    self._distance = dec_c.distance
                    self.last_features_status = (
                        f"preview:{dec_c.evidence}:active_hands={feat_c.active_hand_count}/{feat_c.hand_count}"
                    )
                    raw_cd = word_confidence_decision(dec_c, self.model)
                    if raw_cd.state is RecognitionState.CONFIRMED:
                        raw_cd = ConfidenceDecision(
                            state=RecognitionState.TENTATIVE,
                            label=None,
                            candidate=dec_c.candidate,
                            confidence=raw_cd.confidence,
                            raw_score=raw_cd.raw_score,
                            runner_up=dec_c.runner_up,
                            runner_up_confidence=raw_cd.runner_up_confidence,
                            margin=raw_cd.margin,
                            reason="awaiting_sign_completion",
                            promotion_progress=round(min(0.9, max(0.35, ((time_ms - eval_start) / 1_100))), 3),
                        )
                    self.lifecycle_state = "CANDIDATE" if raw_cd.candidate else "SIGNING"
                    self.last_confidence_decision = raw_cd
                    self._last_eval_status = raw_cd.reason
                    self._last_eval_until_ms = time_ms + 320
                    return None, None, raw_cd.reason, self._distance

        if self._confirmed_hold_until_ms >= time_ms and self._confirmed_hold_dec is not None:
            self.lifecycle_state = "CONFIRMED"
            self.last_confidence_decision = self._confirmed_hold_dec
            return self._confirmed_hold_event, None, "stable", self._distance

        if time_ms <= self._until:
            self.lifecycle_state = "CONFIRMED" if self._word is not None else "REARMING"
            return self._word, accepted, self._status, self._distance
        if self.continuous and time_ms <= self._last_eval_until_ms and self.last_confidence_decision is not None:
            self.lifecycle_state = "CANDIDATE" if self.last_confidence_decision.candidate else "SIGNING"
            return None, accepted, self._last_eval_status, self._distance
        self.lifecycle_state = "SIGNING" if (valid and hands and self._window_frames > 0) else "WAITING"
        self.last_confidence_decision = word_confidence_decision(None, self.model, fallback_status=status) if self.model is not None else None
        return None, accepted, status, None


def _build_word_diagnostics(
    *,
    hands: tuple[TrackedHand, ...],
    valid: bool,
    face_landmarks: FaceLandmarks | None,
    face_status: str,
    face_held: bool,
    upper_body: UpperBodyLandmarks | None,
    pose_status: str,
    pose_held: bool,
    words: _LiveWords,
    stage_ms: dict[str, float],
    body_aware_active: bool,
) -> tuple[str, dict]:
    hand_status = f"detected:{len(hands)}" if (valid and hands) else ("invalid_frame" if not valid else "no_hands")
    anchors = {
        "nose": face_landmarks is not None,
        "chin": face_landmarks is not None,
        "mouth_center": face_landmarks is not None,
        "mouth_corners": face_landmarks is not None,
        "shoulders": upper_body is not None,
        "shoulder_midpoint": upper_body is not None,
        "elbows": bool(upper_body is not None and upper_body.elbows_available),
        "chest": upper_body is not None,
        "chest_source": upper_body.chest_source if upper_body is not None else "unavailable",
    }
    mode_tag = "Body-aware active" if body_aware_active else "Body-aware degraded"
    summary = (
        f"{mode_tag} · Hands {len(hands)} · Face {face_status} · "
        f"Body {upper_body.chest_source if upper_body is not None else pose_status}"
    )
    dec = words.last_decision
    payload = {
        "body_aware_active": body_aware_active,
        "hand_status": hand_status,
        "face_status": face_status,
        "face_held": face_held,
        "pose_status": pose_status,
        "pose_held": pose_held,
        "anchors": anchors,
        "segment_status": words._segmenter.status,
        "boundary": words._segmenter.boundary,
        "segment_bounds_ms": words.last_segment_bounds,
        "features_status": words.last_features_status,
        "predicted_word": dec.label if dec is not None else words.last_predicted_word,
        "candidate": dec.candidate if dec is not None else words.last_predicted_word,
        "confidence": dec.confidence if dec is not None else None,
        "rejection_reason": words.last_rejection_reason,
        "modalities_used": list(dec.modalities_used) if dec is not None else [],
        "stage_ms": stage_ms,
    }
    return summary, payload


def _vote_fields(decision: PoseDecision | None) -> dict | None:
    if decision is None:
        return None
    label, scores = decision.vote.label, decision.vote.probabilities
    runner_up = max((candidate for candidate in scores if candidate != label), key=scores.__getitem__, default=None)
    return {"raw_label": label, "score": decision.score, "margin": decision.margin,
            "runner_up_label": runner_up, "runner_up_score": scores.get(runner_up), "rejection": decision.rejection}


def _log_frame(
    row: FramePrediction, trace: LiveFrameTrace, hands: tuple[TrackedHand, ...], *,
    gap_ms: int | None, error: AnalysisError | None,
    evidence_rejection: str | None, update: LiveUpdate | None = None,
    support: tuple[int, int, int] | None = None,
    vocabulary: str | None = None,
    stabilization_status: str = "idle",
    dynamic_status: dict | None = None,
) -> None:
    detected = "unknown" if row.detected_hands is None else "yes" if row.detected_hands else "no"
    display_candidate = update.current_label if update is not None else None
    accepted = update.accepted if update is not None else None
    waiting = evidence_rejection is None and row.predicted_label != display_candidate
    tracking_status = (
        f"error:{error.code}" if error is not None
        else f"hands:{len(hands)}" if row.detected_hands
        else ("invalid_frame" if row.detected_hands is None else "no_hands")
    )
    _LOG.info("live_frame %s", json.dumps({
        "mode": "alphabet",
        "vocabulary": vocabulary,
        "frame": row.frame_index,
        "time_ms": row.timestamp_ms,
        "frame_gap_ms": gap_ms,
        "tracking_status": tracking_status,
        "hand_detected": detected,
        "detected_hands": row.detected_hands,
        "tracked_hands": [
            {"track_id": hand.track_id, "handedness": hand.observation.handedness,
             "handedness_confidence": hand.observation.handedness_confidence,
             "landmark_count": len(hand.observation.landmarks)}
            for hand in hands
        ],
        "feature_extraction": ("success" if trace.features_extracted else
                               "failure" if trace.stage == "feature_extraction" else "skipped"),
        "feature_vector": ("success" if trace.feature_count is not None else
                           "failure" if trace.stage == "feature_vector" else "skipped"),
        "feature_count": trace.feature_count,
        "feature_slot_track_ids": trace.feature_slot_track_ids,
        "failure_stage": (trace.stage or error.code) if error is not None else None,
        "error": error.message if error is not None else None,
        "legacy_vote": _vote_fields(trace.legacy),
        "alphabet_status": trace.alphabet_status,
        "alphabet_vote": _vote_fields(trace.alphabet),
        "alphabet_score_floor": trace.alphabet_score_floor,
        "routing_status": row.status,
        "routed_label": row.predicted_label,
        "routed_model": trace.routed_model,
        "stabilization_status": stabilization_status,
        "rejection_reason": evidence_rejection or ("insufficient_stable_support" if waiting else None),
        "support": dict(zip(("frames", "ms", "span_ms"), support, strict=True)) if support is not None else None,
        "display_candidate": display_candidate,
        "display_state": update.display_state if update is not None else None,
        "accepted_event": asdict(accepted) if accepted is not None else None,
        "dynamic_status": dynamic_status,
        "motion_note": update.motion_note if update is not None else None,
        "sequence_additions": update.sequence_additions if update is not None else None,
    }, separators=(",", ":")))


def run_live_camera(
    settings: LiveCameraSettings, stop: Event, publish: Callable[[LiveUpdate], None],
) -> None:
    """Process frames sequentially and hand each update to the caller."""
    if stop.is_set():
        return
    alphabet = warning = dynamic = words = alphabet_path = None
    if settings.mode is LiveMode.WORD:
        try:
            word_model = WordModel.load(settings.word_model)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            word_model = None
            warning = f"Word model unavailable at {settings.word_model}. Run train-words using the public video steps in README.md. {error}"
        words = _LiveWords(word_model, settings.diagnostics, end_hold=settings.word_end_hold)
        supported_labels = word_model.labels if word_model is not None else ()
    else:
        numbers_v1 = None
        try:
            legacy = load_static_sign_model(MODEL_PATH)
        except (OSError, ValueError) as error:
            raise ValueError(f"Could not load the eight-class model at {MODEL_PATH}. {error}") from error
        if settings.vocabulary is LiveVocabulary.NUMBERS:
            try:
                numbers_v1 = load_numbers_v1_model()
            except (OSError, ValueError) as error:
                warning = f"0–9 digit model unavailable; using fallback 1–5 digits. {error}"
        else:
            alphabet_path = settings.alphabet_model or ALPHABET_MODEL_PATH
            try:
                alphabet = load_alphabet_model(alphabet_path)
            except (OSError, ValueError) as error:
                warning = f"Alphabet model unavailable at {alphabet_path}. Using the eight-class model. {error}"
            if settings.dynamic_model is not None:
                try:
                    dynamic = _LiveMotion(DynamicModel.load(settings.dynamic_model), settings.diagnostics)
                except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
                    warning = (f"J/Z motion model unavailable at {settings.dynamic_model}. "
                               f"Run train-dynamic with confirmed webcam sessions. {error}") + (f" {warning}" if warning else "")
        counts = vocabulary_hand_counts(
            settings.vocabulary,
            alphabet_ready=alphabet is not None,
            numbers_0_9_ready=numbers_v1 is not None,
        )
        supported_labels = tuple(counts)
        raw_classify = partial(
            classify_live_pose, legacy=legacy, alphabet=alphabet, vocabulary=settings.vocabulary,
            minimum_score=settings.stabilization.min_model_score, numbers_v1=numbers_v1,
        )
        last_pose_holder: list[PoseDecision | None] = [None]

        def classify(frame_feat, *, trace=None):
            dec = raw_classify(frame_feat, trace=trace)
            last_pose_holder[0] = dec
            return dec

        stabilizer = LiveSignStabilizer(settings.stabilization, hand_counts=counts)
        conf_accumulator = TemporalConfidenceAccumulator()
        hybrid_temp = TemporalHybridTracker()
        extractor = FeatureExtractor()

    if settings.diagnostics:
        _LOG.info("live_session %s", json.dumps({
            "camera_index": settings.index, "vocabulary": settings.vocabulary.value, "mode": settings.mode.value,
            "detector_mode": "VIDEO", "input_mirrored_by_app": False,
            "alphabet_loaded": alphabet is not None, "dynamic_loaded": dynamic is not None,
            "alphabet_model": str(alphabet_path) if alphabet_path is not None else None,
            "dynamic_model": str(settings.dynamic_model) if settings.dynamic_model is not None else None,
            "word_loaded": words is not None and words.model is not None, "model_warning": warning,
            "word_model": str(settings.word_model) if words is not None else None,
            "word_body_aware": bool(words is not None and words.is_body_aware),
            "word_end_hold_requested": settings.word_end_hold,
            "word_body_diagnostics": settings.word_body_diagnostics,
            "show_landmarks": settings.show_landmarks,
            "minimum_vote_margin": MIN_VOTE_MARGIN, "stabilization": asdict(settings.stabilization),
        }, separators=(",", ":")))

    camera = Webcam(settings.index, width=settings.width, height=settings.height)
    fps = FrameRate()
    aspect = settings.height / settings.width
    origin_ms = monotonic_ns() // 1_000_000
    timestamp_ms = -1
    frame_index = failures = 0
    if stop.is_set():
        return
    with camera, HandDetector(
        settings.hand_model, min_detection_confidence=settings.min_detection,
        min_presence_confidence=settings.min_presence, min_tracking_confidence=settings.min_tracking,
    ) as detector, ExitStack() as resources:
        face_tracker = upper_body_tracker = anchor_stabilizer = body_tracker = body_trace = None
        body_aware_active = False
        f_held = p_held = False
        if words is not None and words.model is not None and words.is_body_aware:
            degraded = []
            try:
                if not FACE_MODEL.is_file() or file_digest(FACE_MODEL) != FACE_MODEL_SHA256:
                    raise ValueError("Install the pinned face asset in model/assets/README.md.")
                face_tracker = resources.enter_context(FaceTracker(FACE_MODEL, full_frame_fallback=True))
            except (ImportError, OSError, ValueError, RuntimeError, AttributeError) as error:
                degraded.append(f"face tracking ({error})")
            try:
                if not POSE_MODEL.is_file() or file_digest(POSE_MODEL) != POSE_SHA256:
                    raise ValueError("Install the pinned pose asset in model/assets/README.md.")
                upper_body_tracker = resources.enter_context(UpperBodyTracker(POSE_MODEL))
            except (ImportError, OSError, ValueError, RuntimeError, AttributeError) as error:
                degraded.append(f"upper-body tracking ({error})")
            anchor_stabilizer = AnchorStabilizer()
            body_aware_active = face_tracker is not None and upper_body_tracker is not None
            if degraded:
                msg = f"Body-aware tracking degraded ({'; '.join(degraded)}). Not running full hand+face+body mode."
                warning = f"{warning} {msg}" if warning else msg
                _LOG.warning("%s", msg)
        elif words is not None and words.model is not None and words.model.face_context is not None:
            try:
                if not FACE_MODEL.is_file() or file_digest(FACE_MODEL) != FACE_MODEL_SHA256:
                    raise ValueError("Install the pinned asset in model/assets/README.md.")
                face_tracker = resources.enter_context(FaceTracker())
            except (ImportError, OSError, ValueError, RuntimeError, AttributeError) as error:
                warning = f"Face tracking unavailable. Using the hand-only word model. {error}"
                _LOG.warning("%s", warning)
        if words is not None and words.model is not None and not words.is_body_aware and settings.word_body_diagnostics:
            try:
                if not POSE_MODEL.is_file() or file_digest(POSE_MODEL) != POSE_SHA256:
                    raise ValueError("Install the pinned pose asset in model/assets/README.md.")
                body_tracker = resources.enter_context(BodyTracker())
                body_trace = LiveBodyTrace()
            except (ImportError, OSError, ValueError, RuntimeError, AttributeError) as error:
                message = f"Shoulder diagnostics unavailable. {error}"
                warning = f"{warning} {message}" if warning else message
                _LOG.warning("%s", message)
        while not stop.is_set():
            image = camera.read()
            if stop.is_set():
                break
            started = perf_counter()
            captured_at_ns = monotonic_ns()
            previous_ms = timestamp_ms
            timestamp_ms = max(timestamp_ms + 1, captured_at_ns // 1_000_000 - origin_ms)
            valid = is_valid_frame(image)
            failures = 0 if valid else failures + 1
            if failures >= 20:
                raise CameraError("The camera stopped providing frames. Check its connection and try Start Camera again.")
            gap_ms = timestamp_ms - previous_ms if previous_ms >= 0 else None
            emitted = motion_distance = None
            trace = error = prediction = conf_dec = hybrid_mods = None
            face_landmarks = upper_body = word_diag = tracking_summary = word_conf = None
            if words is not None:
                if valid:
                    aspect = image.shape[0] / image.shape[1]
                t_hand = perf_counter()
                hands = detector.detect(image, timestamp_ms=timestamp_ms) if valid else ()
                hand_ms = (perf_counter() - t_hand) * 1000
                detected_hands = len(hands) if valid else None
                if words.is_body_aware:
                    t_face = perf_counter()
                    raw_face = (face_tracker.observe_landmarks(image, timestamp_ms)
                                if (valid and face_tracker is not None) else None)
                    raw_f_status = (face_tracker.status if (valid and face_tracker is not None) else
                                    ("invalid_frame" if not valid else "unavailable"))
                    face_ms = (perf_counter() - t_face) * 1000

                    t_pose = perf_counter()
                    raw_body = (upper_body_tracker.observe(image, timestamp_ms)
                                if (valid and upper_body_tracker is not None) else None)
                    raw_p_status = (upper_body_tracker.status if (valid and upper_body_tracker is not None) else
                                    ("invalid_frame" if not valid else "unavailable"))
                    pose_ms = (perf_counter() - t_pose) * 1000

                    shape = image.shape if valid else None
                    face_landmarks, f_status, f_held = anchor_stabilizer.stabilize_face(
                        raw_face, raw_f_status, timestamp_ms, shape, valid=valid,
                    )
                    upper_body, p_status, p_held = anchor_stabilizer.stabilize_body(
                        raw_body, raw_p_status, timestamp_ms, shape, valid=valid,
                    )
                    face = face_landmarks.anchors if face_landmarks is not None else None
                    current, accepted, status, motion_distance = words.update(
                        timestamp_ms, hands, aspect, valid=valid,
                        face=face, face_landmarks=face_landmarks, upper_body=upper_body,
                    )
                    conf_dec = words.last_confidence_decision
                    word_conf = (words.last_confidence if (words.last_confidence is not None and timestamp_ms <= words._until)
                                 else None)
                    stage_ms = {
                        "hand_ms": round(hand_ms, 2),
                        "face_ms": round(face_ms, 2),
                        "pose_ms": round(pose_ms, 2),
                    }
                    tracking_summary, word_diag = _build_word_diagnostics(
                        hands=hands, valid=valid, face_landmarks=face_landmarks, face_status=f_status,
                        face_held=f_held, upper_body=upper_body, pose_status=p_status, pose_held=p_held,
                        words=words, stage_ms=stage_ms, body_aware_active=body_aware_active,
                    )
                    hybrid_mods = tuple(
                        m for m, ok_flag in (
                            ("hands", bool(hands)),
                            ("face", face_landmarks is not None),
                            ("body", upper_body is not None),
                        ) if ok_flag
                    )
                    if settings.diagnostics:
                        segmenter = words._segmenter
                        _LOG.info("live_word_frame %s", json.dumps({
                            "mode": "word",
                            "time_ms": timestamp_ms, "frame_gap_ms": gap_ms, "valid_frame": valid,
                            "tracking_status": tracking_summary,
                            "track_ids": [h.track_id for h in hands], "detected_hands": detected_hands,
                            "face_anchor": face is not None, "face_status": f_status, "face_held": f_held,
                            "pose_status": p_status, "pose_held": p_held,
                            "anchors": word_diag["anchors"],
                            "segment_state": segmenter.status, "boundary": segmenter.boundary,
                            "stabilization_status": segmenter.status,
                            "reset_reason": segmenter.reset_reason, "encoding": segmenter.encoding_reason,
                            "scored": words.scored_clip is not None,
                            "features_status": words.last_features_status,
                            "word_status": status, "displayed": current.label if current else None,
                            "accepted": accepted.label if accepted else None,
                            "predicted_word": word_diag["predicted_word"],
                            "confidence": word_diag["confidence"],
                            "rejection_reason": word_diag["rejection_reason"],
                            "body_status": p_status,
                            "stage_ms": stage_ms,
                        }, separators=(",", ":"), allow_nan=False))
                else:
                    face = face_tracker.observe(image, timestamp_ms) if face_tracker is not None else None
                    current, accepted, status, motion_distance = words.update(
                        timestamp_ms, hands, aspect, valid=valid, face=face,
                    )
                    tracking_summary = f"Hand-only fallback (v5) · Hands {len(hands)}"
                    body_hands, body_summary = (), None
                    if body_tracker is not None:
                        reference = body_tracker.observe(image, timestamp_ms)
                        body_hands, body_summary = body_trace.update(
                            timestamp_ms, hands, reference, aspect, words.scored_clip,
                        )
                    if settings.diagnostics:
                        segmenter = words._segmenter
                        _LOG.info("live_word_frame %s", json.dumps({
                            "mode": "word",
                            "time_ms": timestamp_ms, "frame_gap_ms": gap_ms, "valid_frame": valid,
                            "tracking_status": tracking_summary,
                            "track_ids": [h.track_id for h in hands], "detected_hands": detected_hands,
                            "face_anchor": face is not None, "segment_state": segmenter.status,
                            "stabilization_status": segmenter.status,
                            "boundary": segmenter.boundary, "reset_reason": segmenter.reset_reason,
                            "encoding": segmenter.encoding_reason, "scored": words.scored_clip is not None,
                            "word_status": status, "displayed": current.label if current else None,
                            "accepted": accepted.label if accepted else None,
                            "predicted_word": words.last_predicted_word,
                            "rejection_reason": words.last_rejection_reason,
                            "body_status": (body_tracker.status if body_tracker is not None else
                                            "unavailable" if settings.word_body_diagnostics else "off"),
                            "body_hands": [asdict(h) for h in body_hands], "body_window": body_summary,
                        }, separators=(",", ":"), allow_nan=False))
            else:
                if words is None and settings.enable_hybrid_tracking:
                    if anchor_stabilizer is None:
                        anchor_stabilizer = AnchorStabilizer()
                    if face_tracker is None and FACE_MODEL.is_file() and file_digest(FACE_MODEL) == FACE_MODEL_SHA256:
                        try:
                            face_tracker = resources.enter_context(FaceTracker(full_frame_fallback=True))
                        except (ImportError, OSError, ValueError, RuntimeError):
                            face_tracker = None
                    if upper_body_tracker is None and POSE_MODEL.is_file() and file_digest(POSE_MODEL) == POSE_SHA256:
                        try:
                            upper_body_tracker = resources.enter_context(UpperBodyTracker(POSE_MODEL))
                        except (ImportError, OSError, ValueError, RuntimeError):
                            upper_body_tracker = None
                    if valid and face_tracker is not None and anchor_stabilizer is not None:
                        rf = face_tracker.observe_landmarks(image, timestamp_ms)
                        face_landmarks, _, f_held = anchor_stabilizer.stabilize_face(
                            rf, face_tracker.status, timestamp_ms, image.shape, valid=True,
                        )
                    if valid and upper_body_tracker is not None and anchor_stabilizer is not None:
                        rb = upper_body_tracker.observe(image, timestamp_ms)
                        upper_body, _, p_held = anchor_stabilizer.stabilize_body(
                            rb, upper_body_tracker.status, timestamp_ms, image.shape, valid=True,
                        )
                last_pose_holder[0] = None
                trace = LiveFrameTrace() if settings.diagnostics else None
                prediction, hands, error = observe_classified_frame(
                    OfflineFrame(image, frame_index, timestamp_ms, None, None, "monotonic"),
                    detector, extractor, partial(classify, trace=trace) if trace is not None else classify, trace=trace,
                )
                if error is not None and error.fatal:
                    if trace is not None:
                        _log_frame(prediction, trace, hands, gap_ms=gap_ms, error=error,
                                   evidence_rejection=prediction.status,
                                   vocabulary=settings.vocabulary.value,
                                   stabilization_status=stabilizer.stabilization_status)
                    raise HandTrackingError(error.message)
                raw_conf_dec = static_pose_confidence(
                    last_pose_holder[0], vocabulary=settings.vocabulary, status=prediction.status,
                )
                conf_dec, promoted_ev = conf_accumulator.update(
                    timestamp_ms, raw_conf_dec, detected_hands=len(hands),
                )
                accepted = stabilizer.update(prediction) or promoted_ev
                current = accepted or stabilizer.current_event
                if dynamic is not None:
                    if valid:
                        aspect = image.shape[0] / image.shape[1]
                    current, emitted = dynamic.update(timestamp_ms, hands, aspect, current, accepted)
                    accepted = emitted[-1] if emitted else None
                    if current is not None and current.label in MOTION_LETTERS:
                        motion_distance = dynamic.distance
                    if dynamic.last_decision is not None and dynamic.last_decision.label is not None:
                        conf_dec = dynamic_motion_confidence(dynamic.last_decision, dynamic.model)
                status = prediction.status
                detected_hands = prediction.detected_hands
                if current is not None and (
                    current.label in MOTION_LETTERS
                    or (status == "predicted" and prediction.predicted_label == current.label)
                    or conf_dec.reason == "tentative_promoted"
                ):
                    status = "stable"
                    if conf_dec.state is not RecognitionState.CONFIRMED:
                        conf_dec = ConfidenceDecision(
                            state=RecognitionState.CONFIRMED,
                            label=current.label,
                            candidate=current.label,
                            confidence=conf_dec.confidence or current.average_model_score,
                            raw_score=conf_dec.raw_score,
                            runner_up=conf_dec.runner_up,
                            runner_up_confidence=conf_dec.runner_up_confidence,
                            margin=conf_dec.margin,
                            reason="confirmed",
                            promotion_progress=1.0,
                        )
                if valid:
                    hybrid_temp.update(timestamp_ms, hands, body=upper_body, face=face_landmarks, aspect=image.shape[0] / image.shape[1])
                hybrid_mods = tuple(
                    m for m, flag in (
                        ("hands", bool(hands)),
                        ("body", upper_body is not None),
                        ("face", face_landmarks is not None),
                    ) if flag
                )
            label = current.label if current is not None else None
            rendered = _preview_image(image) if valid else None
            show_overlay = (settings.overlay_visible.is_set()
                            if settings.overlay_visible is not None else settings.show_landmarks)
            if rendered is not None and show_overlay:
                if (words is not None and words.is_body_aware) or face_landmarks is not None or upper_body is not None:
                    draw_holistic_overlay(
                        rendered, hands=hands, face=face_landmarks, upper_body=upper_body,
                        face_held=f_held, pose_held=p_held, show_links=settings.show_hand_body_links,
                    )
                else:
                    draw_hands(rendered, hands)
            finished = perf_counter()
            if word_diag is not None:
                word_diag["stage_ms"]["total_ms"] = round((finished - started) * 1000, 2)
            update = LiveUpdate(
                rendered, timestamp_ms, detected_hands, label, accepted,
                status, fps.update(finished) if valid else 0.0, (finished - started) * 1000 if valid else None,
                prediction, captured_at_ns, current.average_model_score if current is not None else None,
                supported_labels, warning, emitted, dynamic.note if dynamic is not None else None, motion_distance,
                body_aware_active, tracking_summary, word_diag, word_conf,
                conf_dec.state.value if conf_dec is not None else None,
                conf_dec.confidence if conf_dec is not None else None,
                conf_dec.candidate if conf_dec is not None else None,
                conf_dec.runner_up if conf_dec is not None else None,
                conf_dec.margin if conf_dec is not None else None,
                conf_dec.reason if conf_dec is not None else None,
                conf_dec.promotion_progress if conf_dec is not None else None,
                hybrid_mods,
            )
            publish(update)
            if trace is not None and prediction is not None:
                rejection = frame_evidence_rejection(prediction, settings.stabilization, hand_counts=counts)
                support = (stabilizer.support_counts(prediction.predicted_label)
                           if rejection is None and prediction.predicted_label is not None else None)
                dyn_status = (
                    {
                        "enabled": True,
                        "segment_status": dynamic.segmenter.status,
                        "note": dynamic.note,
                        "last_decision": asdict(dynamic.last_decision) if dynamic.last_decision is not None else None,
                    }
                    if dynamic is not None else {"enabled": False}
                )
                _log_frame(prediction, trace, hands, gap_ms=gap_ms, error=error, evidence_rejection=rejection,
                           update=update, support=support, vocabulary=settings.vocabulary.value,
                           stabilization_status=stabilizer.stabilization_status, dynamic_status=dyn_status)
            frame_index += 1
            if failures:
                stop.wait(0.05)
