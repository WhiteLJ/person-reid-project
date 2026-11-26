"""Bounded per-Track Face observations and one-task-per-frame scheduling."""

from __future__ import annotations

from dataclasses import dataclass
from logging import getLogger
from time import perf_counter
from typing import Any, Collection, Sequence

import numpy as np

from .config import FaceIdentityConfig
from .face_identity import FaceObservation, crop_person_face_roi
from .models import Track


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
        *,
        active_enrichment_track_ids: Collection[int] = (),
        maintain_lifecycle: bool = True,
    ) -> int | None:
        """Run the configured bounded number of new Face tasks this frame.

        ``maintain_lifecycle`` keeps the old direct-call API useful for small
        callers/tests.  The runtime calls :meth:`begin_frame` explicitly every
        frame and disables this compatibility path so cache lifetime is not
        accidentally tied to whether a Face task happened to run.
        """

        if maintain_lifecycle:
            self.begin_frame(tracks, frame_index)
        by_id = {track.track_id: track for track in tracks}
        active_ids = {int(track_id) for track_id in active_enrichment_track_ids}
        ordered_ids = list(
            dict.fromkeys(int(track_id) for track_id in priority_track_ids if track_id in by_id)
        )
        max_tasks = max(1, int(config.max_live_tracks_per_frame))
        processed_track_id: int | None = None
        processed = 0
        for track_id in ordered_ids:
            if processed >= max_tasks:
                break
            entry = self._entries[track_id]
            if entry.last_attempt_frame is not None:
                age = frame_index - entry.last_attempt_frame
                if entry.observation is None:
                    interval = (
                        config.active_enrichment_interval_frames
                        if track_id in active_ids
                        else config.negative_cache_frames
                    )
                    if age < interval:
                        continue
                else:
                    interval = (
                        config.active_enrichment_interval_frames
                        if track_id in active_ids
                        else config.inference_interval_frames
                    )
                    if age < interval:
                        continue
            entry.last_attempt_frame = frame_index
            track = by_id[track_id]
            before_detector = getattr(backend, "detector_calls", None)
            before_recognizer = getattr(backend, "recognizer_calls", None)
            started = perf_counter()
            try:
                crop = crop_person_face_roi(
                    frame,
                    track.bbox,
                    config.person_roi_top_ratio,
                )
                observation = backend.extract_best_from_person_crop(
                    crop, track_id=track_id, frame_index=frame_index
                )
                self.face_inference_ms += (perf_counter() - started) * 1000.0
                after_detector = getattr(backend, "detector_calls", None)
                after_recognizer = getattr(backend, "recognizer_calls", None)
                self.detector_calls += (
                    max(0, int(after_detector) - int(before_detector))
                    if before_detector is not None and after_detector is not None
                    else 1
                )
                self.recognizer_calls += (
                    max(0, int(after_recognizer) - int(before_recognizer))
                    if before_recognizer is not None and after_recognizer is not None
                    else int(observation is not None)
                )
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
                self.face_inference_ms += (perf_counter() - started) * 1000.0
                after_detector = getattr(backend, "detector_calls", None)
                after_recognizer = getattr(backend, "recognizer_calls", None)
                if before_detector is not None and after_detector is not None:
                    self.detector_calls += max(
                        0, int(after_detector) - int(before_detector)
                    )
                if before_recognizer is not None and after_recognizer is not None:
                    self.recognizer_calls += max(
                        0, int(after_recognizer) - int(before_recognizer)
                    )
                observation = None
            entry.observation = observation
            entry.last_valid_frame = frame_index if observation is not None else None
            self.cache_misses += 1
            processed += 1
            if processed_track_id is None:
                processed_track_id = track_id
        return processed_track_id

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

