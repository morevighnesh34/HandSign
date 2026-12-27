"""Segment webcam motion and match complete J/Z trajectories."""

from collections import Counter, deque
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from config.paths import model_path
from hand_tracking.landmarks import TrackedHand

LETTERS = ("J", "Z")
PROMPTS = (*LETTERS, "OTHER")
DEFAULT_MODEL = model_path("trained", "dynamic_jz_v1")
_ORIGINAL_DEFAULT_MODEL = DEFAULT_MODEL
DEFAULT_V2_MODEL = model_path("trained", "dynamic_jz_v2")
DEFAULT_V3_MODEL = model_path("trained", "dynamic_jz_v3")


def default_dynamic_model_path() -> Path:
    """Return the active dynamic J/Z model directory, preferring v3, then v2, then v1."""
    if DEFAULT_MODEL != _ORIGINAL_DEFAULT_MODEL:
        return DEFAULT_MODEL
    if (DEFAULT_V3_MODEL / "model.json").is_file():
        return DEFAULT_V3_MODEL
    if (DEFAULT_V2_MODEL / "model.json").is_file():
        return DEFAULT_V2_MODEL
    return DEFAULT_MODEL
REST_MS = 300
MAX_GAP_MS = 180
MIN_MOTION_MS = 260
MAX_MOTION_MS = 4_500
MAX_TAKE_MS = 9_000
_WINDOW_MS = 90
_MIN_SPEED = 0.9
_MIN_EXCURSION = 0.25
_RELATIVE_MARGIN = 0.08
MAX_TEMPLATE_DISTANCE = 0.75
_STEPS = 24
_POINT_COUNT = 6  # wrist and five fingertips
_FEATURES = 2 * (_POINT_COUNT + _POINT_COUNT - 1)
_POINTS = (0, 4, 8, 12, 16, 20)


@dataclass(frozen=True, slots=True)
class Motion:
    start_ms: int
    end_ms: int
    frames: int
    hand_count: int
    trajectory: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class _Observation:
    timestamp_ms: int
    points: NDArray[np.float64]
    scale: float
    hand_count: int


def _observe(hand: TrackedHand, timestamp_ms: int, aspect: float, count: int) -> _Observation | None:
    points = hand.observation.landmarks
    palm = np.array([(points[i].x, points[i].y * aspect) for i in (0, 5, 9, 17)])
    scale = float((np.linalg.norm(palm[2] - palm[0]) + np.linalg.norm(palm[3] - palm[1])) / 2)
    if scale < 0.015:
        return None
    coordinates = np.array([(points[i].x, points[i].y * aspect) for i in _POINTS])
    return _Observation(timestamp_ms, coordinates, scale, count)


def _signature(rows: list[_Observation]) -> Motion | None:
    start, end = rows[0].timestamp_ms, rows[-1].timestamp_ms
    if len(rows) < 6 or end - start < MIN_MOTION_MS:
        return None
    count, support = Counter(row.hand_count for row in rows).most_common(1)[0]
    if support / len(rows) < 0.70:
        return None
    points = np.stack([row.points for row in rows])
    scale = float(np.median([row.scale for row in rows]))
    displacement = (points - points[0]) / scale
    if np.sqrt(np.mean(displacement ** 2, axis=(1, 2))).max() < _MIN_EXCURSION:
        return None
    # Keep the motion of each tip and a small amount of wrist-relative shape.
    # This separates finger motion from translation of the whole hand.
    shape = (points[:, 1:] - points[:, :1]) / scale
    features = np.concatenate((displacement, 0.3 * shape), axis=1).reshape(len(rows), _FEATURES)
    times = [row.timestamp_ms for row in rows]
    steps = np.linspace(start, end, _STEPS)
    trajectory = np.stack([np.interp(steps, times, column) for column in features.T], axis=1)
    return Motion(start, end, len(rows), count, trajectory)


class MotionSegmenter:
    """Follow one moving track, ending a candidate only after a visible pause."""

    def __init__(self, *, rest_ms: int = REST_MS) -> None:
        self.status = "waiting_for_motion"
        self._rest_ms = max(120, int(rest_ms))
        self._timestamp_ms = -1
        self._aspect = None
        self._history: dict[int, deque[_Observation]] = {}
        self._track: int | None = None
        self._rows: list[_Observation] = []
        self._last_movement = -1
        self._rest_until = -1

    @property
    def in_progress(self) -> bool:
        return self._track is not None

    def preview_motion(self) -> Motion | None:
        """Build a preview trajectory while a stroke is in progress without closing it."""
        if not self._rows or len(self._rows) < 6:
            return None
        return _signature(self._rows)

    def _clear(self, status: str) -> None:
        self._track = None
        self._rows.clear()
        self._history.clear()
        self.status = status

    def update(
        self, timestamp_ms: int, hands: tuple[TrackedHand, ...], *, aspect: float,
    ) -> Motion | None:
        if timestamp_ms <= self._timestamp_ms or not isfinite(aspect) or aspect <= 0:
            raise ValueError("Motion requires increasing timestamps and a positive frame aspect.")
        self._timestamp_ms = timestamp_ms
        if self._aspect is not None and aspect != self._aspect:
            self._clear("frame_size_changed")
        self._aspect = aspect
        positions = {
            hand.track_id: sample for hand in hands
            if (sample := _observe(hand, timestamp_ms, aspect, len(hands))) is not None
        }
        self._history = {key: frames for key, frames in self._history.items()
                         if timestamp_ms - frames[-1].timestamp_ms <= MAX_GAP_MS}
        speeds = {}
        for key, sample in positions.items():
            frames = self._history.setdefault(key, deque())
            frames.append(sample)
            while len(frames) > 1 and timestamp_ms - frames[1].timestamp_ms >= _WINDOW_MS:
                frames.popleft()
            earlier = frames[0]
            elapsed = timestamp_ms - earlier.timestamp_ms
            if elapsed >= _WINDOW_MS:
                rms_delta = float(np.sqrt(np.mean((sample.points - earlier.points) ** 2)))
                tip_delta = float(np.max(np.linalg.norm(sample.points[1:] - earlier.points[1:], axis=1)))
                delta = max(rms_delta, 0.42 * tip_delta)
                speeds[key] = 1_000 * delta / (elapsed * ((sample.scale + earlier.scale) / 2))

        if self._track is None:
            fastest = max(speeds, key=speeds.__getitem__, default=None)
            moving = fastest is not None and speeds[fastest] >= _MIN_SPEED
            if self._rest_until >= timestamp_ms:
                if moving:
                    self._rest_until = timestamp_ms + self._rest_ms
                self.status = "pause_before_next"
            elif moving:
                self._track = fastest
                self._rows = list(self._history[fastest])
                self._last_movement = timestamp_ms
                self.status = "moving"
            else:
                self.status = "waiting_for_motion" if positions else "no_hands"
            return None

        sample = positions.get(self._track)
        if timestamp_ms - self._rows[-1].timestamp_ms > MAX_GAP_MS:
            self._clear("tracking_lost")
            self._rest_until = timestamp_ms + self._rest_ms
            return None
        if sample is None:
            self.status = "tracking_gap"
            return None
        self._rows.append(sample)
        if timestamp_ms - self._rows[0].timestamp_ms > MAX_MOTION_MS:
            self._clear("motion_too_long")
            self._rest_until = timestamp_ms + self._rest_ms
            return None

        speed = speeds.get(self._track)
        if speed is None or speed >= _MIN_SPEED:
            self._last_movement = timestamp_ms
            self.status = "moving"
            return None
        if timestamp_ms - self._last_movement < self._rest_ms:
            self.status = "settling"
            return None

        motion = _signature([row for row in self._rows if row.timestamp_ms <= self._last_movement])
        self._clear("completed" if motion is not None else "motion_too_small")
        return motion


@dataclass(frozen=True, slots=True)
class Template:
    label: str
    hand_count: int
    trajectory: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class MotionDecision:
    label: str | None
    candidate: str | None
    distance: float | None
    runner_up: str | None
    runner_up_distance: float | None
    reason: str


def _template_distance(expected: NDArray[np.float64], observed: NDArray[np.float64]) -> float:
    error = (expected - observed) ** 2
    return float(np.sqrt(error.mean()) + 0.30 * np.sqrt(error[-1].mean()))


def _shape_distance(expected: NDArray[np.float64], observed: NDArray[np.float64]) -> float:
    """Compute wrist-relative finger handshape RMS distance independent of translation."""
    shape_offset = 2 * _POINT_COUNT
    return float(np.sqrt(np.mean(((expected[:, shape_offset:] - observed[:, shape_offset:]) / 0.3) ** 2)))


def motion_metrics(motion: Motion) -> tuple[int, float]:
    """Return (duration_ms, max_index_or_pinky_tip_path_in_palm_scales) for a motion."""
    disp = motion.trajectory[:, : 2 * _POINT_COUNT].reshape(_STEPS, _POINT_COUNT, 2)
    step_paths = np.linalg.norm(np.diff(disp, axis=0), axis=2).sum(axis=0)
    # _POINTS = (0=wrist, 4=thumb, 8=index, 12=middle, 16=ring, 20=pinky)
    return int(motion.end_ms - motion.start_ms), float(max(step_paths[2], step_paths[5]))


class DynamicModel:
    def __init__(
        self,
        templates: tuple[Template, ...],
        max_distance: float,
        *,
        other_templates: tuple[Template, ...] = (),
        other_margin: float = 0.0,
        max_shape_distance: dict[str, float] | None = None,
        min_tip_path: dict[str, float] | None = None,
        min_duration_ms: dict[str, int] | None = None,
    ) -> None:
        if not 0 <= max_distance <= MAX_TEMPLATE_DISTANCE or {item.label for item in templates} != set(LETTERS):
            raise ValueError("The dynamic model needs J and Z templates and a valid distance limit.")
        if other_margin < 0:
            raise ValueError("Invalid negative control distance margin.")
        for item in (*templates, *other_templates):
            if (item.hand_count not in (1, 2) or item.trajectory.shape != (_STEPS, _FEATURES)
                    or not np.isfinite(item.trajectory).all()):
                raise ValueError("Invalid dynamic trajectory template.")
        self.templates = templates
        self.max_distance = max_distance
        self.other_templates = other_templates
        self.other_margin = other_margin
        self.max_shape_distance: dict[str, float] = {
            k: float(v) for k, v in (max_shape_distance or {}).items()
        }
        self.min_tip_path: dict[str, float] = {
            k: float(v) for k, v in (min_tip_path or {}).items()
        }
        self.min_duration_ms: dict[str, int] = {
            k: int(v) for k, v in (min_duration_ms or {}).items()
        }

    def predict(self, motion: Motion) -> MotionDecision:
        distances: dict[str, float] = {}
        best_templates: dict[str, Template] = {}
        for item in self.templates:
            if item.hand_count != motion.hand_count:
                continue
            distance = _template_distance(item.trajectory, motion.trajectory)
            if item.label not in distances or distance < distances[item.label]:
                distances[item.label] = distance
                best_templates[item.label] = item
        ranked = sorted(distances, key=lambda label: (distances[label], label))
        if not ranked:
            return MotionDecision(None, None, None, None, None, "incompatible_hand_count")
        best = ranked[0]
        second = ranked[1] if len(ranked) > 1 else None
        distance = distances[best]
        runner = distances.get(second) if second is not None else None
        shape_dist = _shape_distance(best_templates[best].trajectory, motion.trajectory)
        duration_ms, tip_path = motion_metrics(motion)
        other_dist = min(
            (_template_distance(item.trajectory, motion.trajectory)
             for item in self.other_templates if item.hand_count == motion.hand_count),
            default=None,
        )
        if runner is not None and runner - distance <= _RELATIVE_MARGIN * runner:
            reason = "ambiguous_trajectory"
        elif distance > self.max_distance:
            reason = "trajectory_too_far"
        elif best in self.max_shape_distance and shape_dist > self.max_shape_distance[best]:
            reason = "handshape_mismatch"
        elif best in self.min_duration_ms and duration_ms < self.min_duration_ms[best]:
            reason = "motion_too_short"
        elif best in self.min_tip_path and tip_path < self.min_tip_path[best]:
            reason = "motion_too_small"
        elif other_dist is not None and distance + self.other_margin >= other_dist:
            reason = "unrelated_motion"
        else:
            reason = "recognized"
        return MotionDecision(best if reason == "recognized" else None, best, distance, second, runner, reason)

    def document(self) -> dict:
        doc = {"version": 1, "max_distance": self.max_distance, "templates": [
            {"label": item.label, "hand_count": item.hand_count, "trajectory": item.trajectory.tolist()}
            for item in self.templates
        ]}
        if self.other_templates:
            doc["other_margin"] = self.other_margin
            doc["other_templates"] = [
                {"label": item.label, "hand_count": item.hand_count, "trajectory": item.trajectory.tolist()}
                for item in self.other_templates
            ]
        if self.max_shape_distance:
            doc["max_shape_distance"] = dict(sorted(self.max_shape_distance.items()))
        if self.min_tip_path:
            doc["min_tip_path"] = dict(sorted(self.min_tip_path.items()))
        if self.min_duration_ms:
            doc["min_duration_ms"] = dict(sorted(self.min_duration_ms.items()))
        return doc

    @classmethod
    def load(cls, directory: Path) -> "DynamicModel":
        payload = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        if payload.get("version") != 1:
            raise ValueError("Unsupported dynamic model version.")
        other = tuple(
            Template(row["label"], row["hand_count"], np.array(row["trajectory"], dtype=float))
            for row in payload.get("other_templates", ())
        )
        return cls(
            tuple(Template(row["label"], row["hand_count"], np.array(row["trajectory"], dtype=float))
                  for row in payload["templates"]),
            float(payload["max_distance"]),
            other_templates=other,
            other_margin=float(payload.get("other_margin", 0.0)),
            max_shape_distance=payload.get("max_shape_distance"),
            min_tip_path=payload.get("min_tip_path"),
            min_duration_ms=payload.get("min_duration_ms"),
        )
