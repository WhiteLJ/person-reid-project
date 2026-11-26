"""Face-first Gallery Recognition for Person identities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from logging import getLogger

import numpy as np

from .config import FaceIdentityConfig, ReIDConfig
from .face_track_cache import FaceTrackCache
from .gallery import TargetGallery
from .gallery_snapshot import crop_track_from_frame
from .models import Track
from .reid import cosine_similarity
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
    ) -> None:
        self.target_manager = target_manager
        self.gallery = gallery
        self.face_cache = face_cache
        self.config = face_config
        self.body_extractor = body_extractor
        self.body_config = body_config
        self.person_class_id = person_class_id
        self._pending: dict[tuple[int, int], int] = {}
        self.recognized_count = 0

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

    def eligible_track_ids(self, tracks: Sequence[Track], frame_index: int) -> tuple[int, ...]:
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
        identities = [
            identity
            for identity in self.gallery.all_people()
            if identity.recognition_enabled
            and identity.has_face_features
            and identity.person_id not in self.gallery.attached_person_ids()
        ]
        if not identities:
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
            return []
        scores: dict[tuple[int, int], float] = {}
        for i, identity in enumerate(identities):
            for j, (_track, embedding) in enumerate(candidates):
                scores[(i, j)] = cosine_similarity(identity.face_centroid, embedding)
        pairs = _assign(scores, identities, candidates, self.config.match_threshold, self.config.match_margin)
        result: list[FaceRecognitionMatch] = []
        for score, identity_index, candidate_index in pairs:
            identity = identities[identity_index]
            track, face_embedding = candidates[candidate_index]
            key = (identity.person_id, track.track_id)
            hits = self._pending.get(key, 0) + 1
            if hits < self.config.recognition_confirmation_hits:
                self._pending[key] = hits
                continue
            existing_target = self.target_manager.target_for_track(track.track_id)
            try:
                body_crop = crop_track_from_frame(frame, track.bbox)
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
                self._pending.pop(key, None)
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

