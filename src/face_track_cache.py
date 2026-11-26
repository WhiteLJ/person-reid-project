"""Bounded per-Track Face observations and one-task-per-frame scheduling."""

from __future__ import annotations

from dataclasses import dataclass
from logging import getLogger
from time import perf_counter
from typing import Any, Collection, Sequence

import numpy as np

from .config import FaceIdentityConfig
from .face_identity import FaceObservation
from .models import Track
from .gallery_snapshot import crop_track_from_frame


LOGGER = getLogger(__name__)


@dataclass
class FaceTrackCacheEntry:
    track_id: int
    last_seen_frame: int
    last_attempt_frame: int | None = None
    last_valid_frame: int | None = None
    observation: FaceObservation | None = None


class FaceTrackCache:
    """Keep Face results short-lived and never transfer them across Track IDs."""

    def __init__(self) -> None:
        self._entries: dict[int, FaceTrackCacheEntry] = {}
        self.detector_calls = 0
        self.recognizer_calls = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.face_inference_ms = 0.0
        self.face_detector_ms = 0.0
        self.face_recognizer_ms = 0.0

    def begin_frame(self, tracks: Sequence[Track], frame_index: int) -> None:
        visible = {int(track.track_id) for track in tracks}
        for track_id in tuple(self._entries):
            if track_id not in visible:
                del self._entries[track_id]
        for track in tracks:
            entry = self._entries.get(track.track_id)
            if entry is None:
                self._entries[track.track_id] = FaceTrackCacheEntry(
                    track_id=track.track_id, last_seen_frame=frame_index
                )
            else:
                entry.last_seen_frame = frame_index

    def observation(
        self,
        track_id: int,
        frame_index: int,
        max_age_frames: int,
    ) -> FaceObservation | None:
        entry = self._entries.get(int(track_id))
        if entry is None or entry.observation is None:
            return None
        if entry.last_valid_frame is None or frame_index - entry.last_valid_frame > max_age_frames:
            return None
        self.cache_hits += 1
        return entry.observation

    def update_one(
        self,
        frame: np.ndarray,
        tracks: Sequence[Track],
        frame_index: int,
        backend: Any,
        config: FaceIdentityConfig,
        priority_track_ids: Collection[int] = (),
    ) -> int | None:
        """Run at most one new Face detector/recognizer task this frame."""

        self.begin_frame(tracks, frame_index)
        by_id = {track.track_id: track for track in tracks}
        ordered_ids = [track_id for track_id in priority_track_ids if track_id in by_id]
        for track_id in ordered_ids:
            entry = self._entries[track_id]
            if entry.last_attempt_frame is not None:
                age = frame_index - entry.last_attempt_frame
                if entry.observation is None:
                    if age < config.negative_cache_frames:
                        continue
                elif age < config.inference_interval_frames:
                    continue
            entry.last_attempt_frame = frame_index
            track = by_id[track_id]
            try:
                crop = crop_track_from_frame(frame, track.bbox)
                top_height = max(1, int(round(crop.shape[0] * config.person_roi_top_ratio)))
                crop = crop[:top_height]
                started = perf_counter()
                observation = backend.extract_best_from_person_crop(
                    crop, track_id=track_id, frame_index=frame_index
                )
                self.face_inference_ms += (perf_counter() - started) * 1000.0
                self.detector_calls += 1
                self.recognizer_calls += int(observation is not None)
                self.face_detector_ms += float(getattr(backend, "last_detector_ms", 0.0))
                self.face_recognizer_ms += float(getattr(backend, "last_recognizer_ms", 0.0))
            except Exception:
                # A single bad crop/model result must not stop the Body ReID
                # pipeline.  Keep the negative-cache behavior, but retain a
                # diagnostic with the Track/frame that caused the failure.
                LOGGER.exception(
                    "PERSON_FACE_INFERENCE_FAILED track=%d frame=%d",
                    track_id,
                    frame_index,
                )
                self.face_inference_ms += 0.0
                observation = None
            entry.observation = observation
            entry.last_valid_frame = frame_index if observation is not None else None
            self.cache_misses += 1
            return track_id
        return None

    def forget(self, track_ids: Collection[int]) -> None:
        for track_id in track_ids:
            self._entries.pop(int(track_id), None)

    def clear(self) -> None:
        self._entries.clear()

    def stats(self) -> dict[str, float | int]:
        return {
            "face_detector_calls": self.detector_calls,
            "face_recognizer_calls": self.recognizer_calls,
            "face_cache_hits": self.cache_hits,
            "face_cache_misses": self.cache_misses,
            "face_inference_ms": self.face_inference_ms,
            "face_detector_ms": self.face_detector_ms,
            "face_recognizer_ms": self.face_recognizer_ms,
        }

