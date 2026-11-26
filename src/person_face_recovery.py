"""Face-first recovery for Gallery-bound Person SessionTargets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from logging import getLogger

import numpy as np

from .config import FaceIdentityConfig
from .face_track_cache import FaceTrackCache
from .gallery import TargetGallery
from .models import SessionTarget, TargetState, Track
from .reid import cosine_similarity
from .target_manager import TargetManager


LOGGER = getLogger(__name__)


@dataclass(frozen=True)
class FaceRecoveryCandidate:
    track: Track
    embedding: np.ndarray


@dataclass(frozen=True)
class FaceRecoveryMatch:
    target_id: int
    candidate: FaceRecoveryCandidate
    similarity: float
    modality: str = "face"


@dataclass
class _PendingFaceRecovery:
    hits: int
    first_frame: int
    last_observation_frame: int


class PersonFaceRecoveryCoordinator:
    def __init__(
        self,
        target_manager: TargetManager,
        gallery: TargetGallery,
        face_cache: FaceTrackCache,
        config: FaceIdentityConfig,
        *,
        person_class_id: int = 0,
    ) -> None:
        self.target_manager = target_manager
        self.gallery = gallery
        self.face_cache = face_cache
        self.config = config
        self.person_class_id = person_class_id
        self._pending: dict[tuple[int, int], _PendingFaceRecovery] = {}
        self.last_recovered_track_ids: frozenset[int] = frozenset()
        self.recovered_count = 0

    def forget_targets(self, target_ids: Sequence[int]) -> None:
        ids = {int(value) for value in target_ids}
        for key in tuple(self._pending):
            if key[0] in ids:
                del self._pending[key]

    def notify_gallery_changed(self) -> None:
        """Drop pending pairs whose target no longer has a valid Face identity."""

        for key in tuple(self._pending):
            target = self.target_manager.targets.get(key[0])
            person = self.gallery.person_for_session_target(key[0])
            if target is None or person is None or not person.has_face_features:
                del self._pending[key]

    def process_frame(
        self,
        tracks: Sequence[Track],
        frame_index: int,
        *,
        visibility_already_updated: bool = True,
    ) -> list[FaceRecoveryMatch]:
        self.last_recovered_track_ids = frozenset()
        if not visibility_already_updated:
            self.target_manager.update_visibility(
                tracks, lost_grace_frames=1, frame_index=frame_index
            )
        visible = [track for track in tracks if track.class_id == self.person_class_id]
        candidates: list[FaceRecoveryCandidate] = []
        legal_candidates = self.target_manager.recovery_candidates(visible)
        for track in legal_candidates:
            observation = self.face_cache.observation(
                track.track_id, frame_index, self.config.cache_max_age_frames
            )
            if observation is not None:
                candidates.append(FaceRecoveryCandidate(track, observation.embedding.copy()))
        targets: list[SessionTarget] = []
        for target in self.target_manager.lost_targets():
            person = self.gallery.person_for_session_target(target.target_id)
            if person is not None and person.has_face_features:
                targets.append(target)
        if not targets or not candidates:
            visible_ids = {candidate.track.track_id for candidate in candidates}
            valid_target_ids = {target.target_id for target in targets}
            for key in tuple(self._pending):
                if key[0] not in valid_target_ids or key[1] not in visible_ids:
                    del self._pending[key]
            return []

        matches = _assign_face_matches(
            targets,
            candidates,
            self.gallery,
            self.config.match_threshold,
            self.config.match_margin,
        )
        accepted: list[FaceRecoveryMatch] = []
        accepted_keys = {(match.target_id, match.candidate.track.track_id) for match in matches}
        for match in matches:
            key = (match.target_id, match.candidate.track.track_id)
            observation = self.face_cache.observation(
                match.candidate.track.track_id,
                frame_index,
                self.config.cache_max_age_frames,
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
                pending = _PendingFaceRecovery(
                    hits=1,
                    first_frame=frame_index,
                    last_observation_frame=observation_frame,
                )
                self._pending[key] = pending
            elif observation_frame > pending.last_observation_frame:
                pending.hits += 1
                pending.last_observation_frame = observation_frame
            if pending.hits < self.config.recovery_confirmation_hits:
                continue
            target = self.target_manager.targets.get(match.target_id)
            if target is None or target.state is not TargetState.LOST:
                self._pending.pop(key, None)
                continue
            self.target_manager.recover(
                target_id=match.target_id,
                track=match.candidate.track,
                embedding=target.centroid if target.centroid.size else match.candidate.embedding,
                similarity=match.similarity,
                frame_index=frame_index,
                max_reference_embeddings=1,
                reference_update_threshold=1.0,
            )
            self._pending.pop(key, None)
            accepted.append(match)
            self.recovered_count += 1
        for key in tuple(self._pending):
            pending = self._pending[key]
            if key not in accepted_keys or frame_index - pending.first_frame > self.config.pending_max_age_frames:
                del self._pending[key]
        self.last_recovered_track_ids = frozenset(
            match.candidate.track.track_id for match in accepted
        )
        if accepted:
            LOGGER.info(
                "PERSON_FACE_RECOVERY frame=%d matches=%s",
                frame_index,
                tuple((m.target_id, m.candidate.track.track_id, round(m.similarity, 4)) for m in accepted),
            )
        return accepted


def _assign_face_matches(
    targets: Sequence[SessionTarget],
    candidates: Sequence[FaceRecoveryCandidate],
    gallery: TargetGallery,
    threshold: float,
    margin: float,
) -> list[FaceRecoveryMatch]:
    scores: dict[tuple[int, int], float] = {}
    for target_index, target in enumerate(targets):
        person = gallery.person_for_session_target(target.target_id)
        if person is None or not person.has_face_features:
            continue
        for candidate_index, candidate in enumerate(candidates):
            scores[(target_index, candidate_index)] = cosine_similarity(
                person.face_centroid, candidate.embedding
            )
    target_rankings = {
        index: sorted(
            ((score, column) for (row, column), score in scores.items() if row == index),
            key=lambda value: (-value[0], candidates[value[1]].track.track_id),
        )
        for index in range(len(targets))
    }
    candidate_rankings = {
        index: sorted(
            ((score, row) for (row, column), score in scores.items() if column == index),
            key=lambda value: (-value[0], targets[value[1]].target_id),
        )
        for index in range(len(candidates))
    }
    eligible: list[tuple[float, int, int]] = []
    for row, ranking in target_rankings.items():
        if not ranking or ranking[0][0] < threshold:
            continue
        best, column = ranking[0]
        if len(ranking) > 1 and best - ranking[1][0] < margin:
            continue
        other = candidate_rankings[column]
        if len(other) > 1 and best - other[1][0] < margin:
            continue
        eligible.append((best, row, column))
    eligible.sort(key=lambda value: (-value[0], targets[value[1]].target_id, candidates[value[2]].track.track_id))
    used_targets: set[int] = set()
    used_candidates: set[int] = set()
    result: list[FaceRecoveryMatch] = []
    for score, row, column in eligible:
        if row in used_targets or column in used_candidates:
            continue
        used_targets.add(row)
        used_candidates.add(column)
        result.append(
            FaceRecoveryMatch(
                targets[row].target_id,
                candidates[column],
                float(score),
            )
        )
    return result

