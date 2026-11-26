"""Face-first Gallery Recognition for Person identities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from logging import getLogger

import numpy as np

from .config import FaceIdentityConfig, GalleryRecognitionConfig, ReIDConfig, ReIDQualityConfig
from .face_track_cache import FaceTrackCache
from .gallery import TargetGallery
from .gallery_snapshot import crop_track_from_frame
from .models import Track
from .reid import cosine_similarity
from .reid_quality import assess_reid_quality
from .target_manager import TargetManager


LOGGER = getLogger(__name__)


@dataclass(frozen=True)
class FaceRecognitionMatch:
    person_id: int
    candidate: Track
    face_embedding: np.ndarray
    body_embedding: np.ndarray
    similarity: float
    target_id: int
    modality: str = "face"

    @property
    def identity_id(self) -> int:
        return self.person_id


@dataclass
class _PendingFaceBinding:
    hits: int
    first_frame: int
    last_observation_frame: int
    similarity: float


class PersonFaceRecognitionCoordinator:
    def __init__(
        self,
        target_manager: TargetManager,
        gallery: TargetGallery,
        face_cache: FaceTrackCache,
        face_config: FaceIdentityConfig,
        body_extractor,
        body_config: ReIDConfig,
        *,
        person_class_id: int = 0,
        body_quality_config: ReIDQualityConfig | None = None,
        recognition_config: GalleryRecognitionConfig | None = None,
    ) -> None:
        self.target_manager = target_manager
        self.gallery = gallery
        self.face_cache = face_cache
        self.config = face_config
        self.body_extractor = body_extractor
        self.body_config = body_config
        self.body_quality_config = body_quality_config
        self.recognition_config = recognition_config
        self.person_class_id = person_class_id
        self._pending: dict[tuple[int, int], _PendingFaceBinding] = {}
        self.recognized_count = 0
        self.last_provisional_track_ids: frozenset[int] = frozenset()

    @property
    def protected_track_ids(self) -> frozenset[int]:
        """Tracks with a current valid Face assignment proposal.

        Runtime Body Recognition must not claim such a track while Face is
        waiting for Body-quality evidence or a second Face observation.
        Negative/missing Face evidence never enters this set, so normal Body
        fallback remains available.
        """

        return self.last_provisional_track_ids

    def forget_tracks(self, track_ids: Sequence[int]) -> None:
        ids = {int(value) for value in track_ids}
        for key in tuple(self._pending):
            if key[1] in ids:
                del self._pending[key]

    def notify_gallery_changed(self) -> None:
        attached = self.gallery.attached_person_ids()
        for key in tuple(self._pending):
            if self.gallery.get(key[0]) is None or key[0] in attached:
                del self._pending[key]

    def _clear_stale_pending(
        self,
        *,
        frame_index: int,
        visible_track_ids: set[int],
        eligible_identity_ids: set[int],
        matched_keys: set[tuple[int, int]],
    ) -> None:
        for key, pending in tuple(self._pending.items()):
            if key[0] not in eligible_identity_ids or key[1] not in visible_track_ids:
                del self._pending[key]
                continue
            if key not in matched_keys:
                # A fresh observation that no longer satisfies the full
                # threshold/margin assignment invalidates the confirmation.
                del self._pending[key]
                continue
            if frame_index - pending.first_frame > self.config.pending_max_age_frames:
                del self._pending[key]

    def eligible_track_ids(self, tracks: Sequence[Track], frame_index: int) -> tuple[int, ...]:
        if self.recognition_config is not None and not self.recognition_config.enabled:
            return ()
        result: list[int] = []
        attached = self.gallery.attached_person_ids()
        for identity in self.gallery.all_people():
            if not identity.recognition_enabled or not identity.has_face_features:
                continue
            if identity.person_id in attached:
                continue
            for track in tracks:
                if track.class_id != self.person_class_id:
                    continue
                target = self.target_manager.target_for_track(track.track_id)
                if target is not None and self.gallery.person_for_session_target(target.target_id) is not None:
                    continue
                result.append(track.track_id)
        return tuple(dict.fromkeys(result))

    def process_frame(
        self,
        frame: np.ndarray,
        tracks: Sequence[Track],
        frame_index: int,
    ) -> list[FaceRecognitionMatch]:
        if self.recognition_config is not None and not self.recognition_config.enabled:
            self._pending.clear()
            self.last_provisional_track_ids = frozenset()
            return []
        identities = [
            identity
            for identity in self.gallery.all_people()
            if identity.recognition_enabled
            and identity.has_face_features
            and identity.person_id not in self.gallery.attached_person_ids()
        ]
        if not identities:
            self._pending.clear()
            self.last_provisional_track_ids = frozenset()
            return []
        candidates: list[tuple[Track, np.ndarray]] = []
        for track in tracks:
            if track.class_id != self.person_class_id:
                continue
            target = self.target_manager.target_for_track(track.track_id)
            if target is not None and self.gallery.person_for_session_target(target.target_id) is not None:
                continue
            observation = self.face_cache.observation(track.track_id, frame_index, self.config.cache_max_age_frames)
            if observation is not None:
                candidates.append((track, observation.embedding))
        if not candidates:
            self._clear_stale_pending(
                frame_index=frame_index,
                visible_track_ids={track.track_id for track in tracks},
                eligible_identity_ids={identity.person_id for identity in identities},
                matched_keys=set(),
            )
            self.last_provisional_track_ids = frozenset()
            return []
        scores: dict[tuple[int, int], float] = {}
        for i, identity in enumerate(identities):
            for j, (_track, embedding) in enumerate(candidates):
                scores[(i, j)] = cosine_similarity(identity.face_centroid, embedding)
        pairs = _assign(scores, identities, candidates, self.config.match_threshold, self.config.match_margin)
        matched_keys = {
            (identities[identity_index].person_id, candidates[candidate_index][0].track_id)
            for _score, identity_index, candidate_index in pairs
        }
        self.last_provisional_track_ids = frozenset(
            candidates[candidate_index][0].track_id
            for _score, _identity_index, candidate_index in pairs
        )
        self._clear_stale_pending(
            frame_index=frame_index,
            visible_track_ids={track.track_id for track in tracks},
            eligible_identity_ids={identity.person_id for identity in identities},
            matched_keys=matched_keys,
        )
        result: list[FaceRecognitionMatch] = []
        for score, identity_index, candidate_index in pairs:
            identity = identities[identity_index]
            track, face_embedding = candidates[candidate_index]
            key = (identity.person_id, track.track_id)
            observation = self.face_cache.observation(
                track.track_id, frame_index, self.config.cache_max_age_frames
            )
            if observation is None:
                self._pending.pop(key, None)
                continue
            observation_frame = (
                frame_index
                if observation.frame_index is None
                else int(observation.frame_index)
            )
            pending = self._pending.get(key)
            if pending is None:
                pending = _PendingFaceBinding(
                    hits=1,
                    first_frame=frame_index,
                    last_observation_frame=observation_frame,
                    similarity=float(score),
                )
                self._pending[key] = pending
            elif observation_frame > pending.last_observation_frame:
                pending.hits += 1
                pending.last_observation_frame = observation_frame
                pending.similarity = float(score)
            if pending.hits < self.config.recognition_confirmation_hits:
                continue

            if self.body_quality_config is not None:
                quality = assess_reid_quality(
                    frame,
                    track,
                    tracks,
                    self.body_config,
                    self.body_quality_config,
                    person_class_id=self.person_class_id,
                )
                if not quality.accepted or quality.crop is None:
                    LOGGER.debug(
                        "PERSON_FACE_BIND_DEFERRED person=%d track=%d reason=%s",
                        identity.person_id,
                        track.track_id,
                        quality.reason,
                    )
                    continue
                body_crop = quality.crop
            else:
                body_crop = crop_track_from_frame(frame, track.bbox)

            existing_target = self.target_manager.target_for_track(track.track_id)
            try:
                body_embedding = np.asarray(self.body_extractor.extract(body_crop), dtype=np.float32)
                target = self.target_manager.select(track, body_embedding, frame_index)
                self.gallery.attach_session_target(target.target_id, identity.person_id)
            except Exception:
                LOGGER.exception("PERSON_FACE_RECOGNITION_BIND_FAILED person=%d track=%d", identity.person_id, track.track_id)
                if existing_target is None:
                    # select() may have created a new SessionTarget before an
                    # attachment conflict or persistence-side validation
                    # failed.  Do not leave an unowned target behind.
                    created_target = self.target_manager.target_for_track(track.track_id)
                    if created_target is not None:
                        self.target_manager.remove_by_target_id(created_target.target_id)
                continue
            self._pending.pop(key, None)
            result.append(
                FaceRecognitionMatch(
                    person_id=identity.person_id,
                    candidate=track,
                    face_embedding=face_embedding.copy(),
                    body_embedding=body_embedding.copy(),
                    similarity=float(score),
                    target_id=target.target_id,
                )
            )
            self.recognized_count += 1
            LOGGER.info(
                "PERSON_FACE_RECOGNIZED person=%d track=%d target=%d similarity=%.4f",
                identity.person_id,
                track.track_id,
                target.target_id,
                score,
            )
        return result


def _assign(scores, identities, candidates, threshold, margin):
    eligible = []
    for identity_index in range(len(identities)):
        ranking = sorted(
            ((score, candidate_index) for (row, candidate_index), score in scores.items() if row == identity_index),
            key=lambda value: (-value[0], candidates[value[1]][0].track_id),
        )
        if not ranking or ranking[0][0] < threshold:
            continue
        best, candidate_index = ranking[0]
        if len(ranking) > 1 and best - ranking[1][0] < margin:
            continue
        reverse = sorted(
            ((score, row) for (row, column), score in scores.items() if column == candidate_index),
            key=lambda value: (-value[0], identities[value[1]].person_id),
        )
        if len(reverse) > 1 and best - reverse[1][0] < margin:
            continue
        eligible.append((best, identity_index, candidate_index))
    eligible.sort(key=lambda value: (-value[0], identities[value[1]].person_id, candidates[value[2]][0].track_id))
    used_i, used_c = set(), set()
    result = []
    for value in eligible:
        if value[1] in used_i or value[2] in used_c:
            continue
        used_i.add(value[1])
        used_c.add(value[2])
        result.append(value)
    return result

