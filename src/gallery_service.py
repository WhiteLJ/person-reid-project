"""Application-level coordination between TargetGallery and SQLite."""

from __future__ import annotations

from collections.abc import Iterable
from logging import getLogger

import numpy as np

from .database import GalleryRepository, RepositoryError
from .config import FaceIdentityConfig, GalleryEnrichmentConfig
from .gallery import GalleryPerson, TargetGallery
from .gallery_reference_bank import (
    normalized_centroid,
    update_persistent_reference_bank,
)
from .models import SessionTarget, TargetState
from .target_recovery import ReferenceUpdateEvent
from .gallery_snapshot import encode_track_snapshot
from .reid import cosine_similarity


LOGGER = getLogger(__name__)


class GalleryPersistenceService:
    """Keep the in-memory Gallery and its Repository changes coordinated.

    TargetGallery remains a persistence-agnostic domain object.  This service
    owns the ordering needed by the application when a disk operation is
    involved.
    """

    def __init__(
        self,
        gallery: TargetGallery,
        repository: GalleryRepository,
        enrichment_config: GalleryEnrichmentConfig | None = None,
        face_config: FaceIdentityConfig | None = None,
    ) -> None:
        self.gallery = gallery
        self.repository = repository
        self.enrichment_config = enrichment_config or GalleryEnrichmentConfig()
        self.face_config = face_config or FaceIdentityConfig()
        self._explicitly_enrolled_target_ids: set[int] = set()
        self._post_recovery_blocked: set[int] = set()
        self._stable_active_frames: dict[int, int] = {}
        self._runtime_targets_by_id: dict[int, SessionTarget] = {}

    def load(self) -> tuple[GalleryPerson, ...]:
        """Restore people only; never restore old SessionTarget mappings."""

        people = self.repository.load_all()
        next_person_id = self.repository.load_next_person_id()
        self.gallery.restore_people(people, next_person_id=next_person_id)
        self._explicitly_enrolled_target_ids.clear()
        self._post_recovery_blocked.clear()
        self._stable_active_frames.clear()
        self._runtime_targets_by_id.clear()
        return self.gallery.all_people()

    def is_explicitly_enrolled(self, target_id: int) -> bool:
        """Whether this runtime target was explicitly saved by the user."""

        return int(target_id) in self._explicitly_enrolled_target_ids

    def face_enrichment_allowed(self, target_id: int) -> bool:
        """Return whether active Face evidence may be persisted now."""

        target_id = int(target_id)
        if target_id not in self._explicitly_enrolled_target_ids:
            return False
        runtime_target = self._runtime_targets_by_id.get(target_id)
        if runtime_target is not None and runtime_target.state is not TargetState.ACTIVE:
            return False
        return target_id not in self._post_recovery_blocked

    def enroll(self, session_target: SessionTarget) -> GalleryPerson:
        """Enroll and persist a target, rolling back only a new person on error."""

        existing = self.gallery.person_for_session_target(session_target.target_id)
        if existing is not None:
            # Idempotent enrollment must not rewrite or remove the existing
            # persisted person, even if a repository failure is injected.
            self._mark_explicit_enrollment(session_target.target_id)
            return existing

        person = self.gallery.enroll(session_target)
        try:
            self.repository.save_person(person)
        except Exception:
            # This person and its mapping were created by this call.  Removing
            # it cannot damage a prior enrollment belonging to another target.
            self.gallery.remove(person.person_id)
            raise
        self._mark_explicit_enrollment(session_target.target_id)
        return person

    def enroll_with_snapshot(
        self,
        session_target: SessionTarget,
        source_frame,
        track_bbox,
        face_embedding=None,
    ) -> GalleryPerson:
        """Enroll a target and persist a clean source-frame crop."""

        existing = self.gallery.person_for_session_target(session_target.target_id)
        if existing is not None:
            self._mark_explicit_enrollment(session_target.target_id)
            if self.repository.load_snapshot(existing.person_id) is None:
                self.repository.save_snapshot(
                    existing.person_id,
                    encode_track_snapshot(source_frame, track_bbox),
                )
            return existing
        person = self.gallery.enroll(
            session_target,
            () if face_embedding is None else (face_embedding,),
        )
        snapshot = encode_track_snapshot(source_frame, track_bbox)
        try:
            saver = getattr(self.repository, "save_person_with_snapshot", None)
            if saver is not None:
                saver(person, snapshot)
            else:
                self.repository.save_person(person)
                self.repository.save_snapshot(person.person_id, snapshot)
        except Exception:
            self.gallery.remove(person.person_id)
            raise
        self._mark_explicit_enrollment(session_target.target_id)
        return person

    def import_external_identity(
        self,
        embedding=None,
        snapshot_jpeg: bytes = b"",
        *,
        face_embedding=None,
    ) -> GalleryPerson:
        """Persist one external crop without creating SessionTarget state."""

        person = self.gallery.create_external_identity(
            embedding,
            face_embedding=face_embedding,
        )
        try:
            saver = getattr(self.repository, "save_person_with_snapshot", None)
            if saver is not None:
                saver(person, snapshot_jpeg)
            else:
                self.repository.save_person(person)
                self.repository.save_snapshot(person.person_id, snapshot_jpeg)
        except Exception:
            # The allocator remains monotonic, but the failed identity must not
            # remain visible in memory without a matching database row.
            self.gallery.remove(person.person_id)
            raise
        return person

    def enrich_face_reference(
        self,
        person_id: int,
        face_embedding,
    ) -> bool:
        """Persist one accepted Face reference without changing Body data."""

        person = self.gallery.get(person_id)
        if person is None:
            return False
        target_id = self.gallery.session_target_for_person_id(person_id)
        if target_id is None or target_id not in self._explicitly_enrolled_target_ids:
            LOGGER.debug(
                "GALLERY_FACE_ENRICHMENT_SKIPPED person=%d reason=not_explicitly_enrolled",
                person_id,
            )
            return False
        if not self.face_enrichment_allowed(target_id):
            LOGGER.debug(
                "GALLERY_FACE_ENRICHMENT_SKIPPED person=%d reason=runtime_safety_gate",
                person_id,
            )
            return False
        candidate = np.asarray(face_embedding, dtype=np.float32)
        if candidate.ndim != 1:
            return False
        if person.has_face_features and cosine_similarity(person.face_centroid, candidate) < self.face_config.match_threshold:
            LOGGER.debug(
                "GALLERY_FACE_ENRICHMENT_SKIPPED person=%d reason=centroid_gate",
                person_id,
            )
            return False
        references, changed = update_persistent_reference_bank(
            person.face_reference_embeddings,
            candidate,
            max_reference_embeddings=self.face_config.max_reference_embeddings,
            duplicate_similarity_threshold=self.face_config.duplicate_similarity_threshold,
        )
        if not changed:
            return False
        snapshot = self.gallery.face_feature_snapshot(person_id, references)
        try:
            self.repository.update_person_face_features(
                person_id, snapshot.face_reference_embeddings
            )
        except Exception:
            LOGGER.exception(
                "GALLERY_FACE_ENRICHMENT_FAILED person=%d target=%d",
                person_id,
                target_id,
            )
            return False
        try:
            self.gallery.apply_face_feature_snapshot(snapshot)
        except Exception:
            LOGGER.exception("GALLERY_FACE_ENRICHMENT_MEMORY_APPLY_FAILED person=%d", person_id)
            persisted = self.repository.load_person(person_id)
            if persisted is not None:
                self.gallery.restore_person(persisted)
            return False
        return True

    def bootstrap_body_features(self, person_id: int, body_embedding) -> bool:
        """Add a first live Body feature to a Face-only Gallery identity."""

        person = self.gallery.get(person_id)
        if person is None or person.has_body_features:
            return False
        self.repository.bootstrap_person_body_features(person_id, body_embedding)
        try:
            self.gallery.bootstrap_body_features(person_id, body_embedding)
        except Exception:
            LOGGER.exception("GALLERY_BODY_BOOTSTRAP_MEMORY_APPLY_FAILED person=%d", person_id)
            persisted = self.repository.load_person(person_id)
            if persisted is not None:
                self.gallery.restore_person(persisted)
            return False
        return True

    def set_recognition_enabled(
        self, person_id: int, enabled: bool
    ) -> GalleryPerson:
        """Atomically update the opt-in flag for future recognition."""

        person = self.gallery.get(person_id)
        if person is None:
            raise KeyError(f"unknown Gallery person: {person_id}")
        self.repository.update_recognition_enabled(person_id, enabled)
        try:
            return self.gallery.update_recognition_enabled(person_id, enabled)
        except Exception:
            LOGGER.exception(
                "GALLERY_RECOGNITION_FLAG_MEMORY_APPLY_FAILED person_id=%d",
                person_id,
            )
            persisted = self.repository.load_person(person_id)
            if persisted is None:
                raise
            return self.gallery.apply_feature_snapshot(persisted)

    def update_runtime_state(
        self,
        targets: Iterable[SessionTarget],
        frame_index: int,
    ) -> None:
        """Advance the in-memory post-recovery enrichment cooldown."""

        targets_by_id = {target.target_id: target for target in targets}
        self._runtime_targets_by_id = dict(targets_by_id)
        for target_id in list(self._explicitly_enrolled_target_ids):
            if target_id not in targets_by_id:
                self._explicitly_enrolled_target_ids.discard(target_id)
                self._post_recovery_blocked.discard(target_id)
                self._stable_active_frames.pop(target_id, None)

        for target_id in self._explicitly_enrolled_target_ids:
            target = targets_by_id[target_id]
            # Recovery is authoritative for starting the cooldown.  It may
            # happen in the same frame as ACTIVE -> LOST -> ACTIVE, so this
            # check must precede the state check and cannot depend on having
            # observed LOST on an earlier call.
            if target.last_recovery_frame == frame_index:
                self._post_recovery_blocked.add(target_id)
                self._stable_active_frames[target_id] = 0
                continue

            if target.state is not TargetState.ACTIVE:
                self._post_recovery_blocked.add(target_id)
                self._stable_active_frames[target_id] = 0
                continue

            if target_id not in self._post_recovery_blocked:
                continue
            # A target can remain ACTIVE during the TargetManager grace period
            # while its current Track is temporarily missing.  Those frames
            # are not stable evidence for persistent feature enrichment.
            if target.missing_frames > 0:
                self._stable_active_frames[target_id] = 0
                continue
            stable_frames = self._stable_active_frames.get(target_id, 0) + 1
            stable_frames = min(
                stable_frames,
                self.enrichment_config.post_recovery_stable_frames,
            )
            self._stable_active_frames[target_id] = stable_frames
            if (
                stable_frames
                >= self.enrichment_config.post_recovery_stable_frames
            ):
                self._post_recovery_blocked.discard(target_id)

    def enrich_reference_update(self, event: ReferenceUpdateEvent) -> bool:
        """Persist one accepted reference using the persistent bank policy.

        ``event.reference_embeddings`` is the complete bounded runtime bank and
        intentionally is not copied into persistent storage.  Only the newly
        accepted embedding is considered as an incremental candidate so the
        runtime FIFO policy cannot evict useful long-term Gallery references.
        """

        target_id = event.target_id
        if target_id not in self._explicitly_enrolled_target_ids:
            LOGGER.debug(
                "GALLERY_ENRICHMENT_SKIPPED target=%d reason=not_explicitly_enrolled",
                target_id,
            )
            return False
        if event.target_state is not TargetState.ACTIVE:
            LOGGER.debug(
                "GALLERY_ENRICHMENT_SKIPPED target=%d reason=target_not_active",
                target_id,
            )
            return False
        if target_id in self._post_recovery_blocked:
            LOGGER.debug(
                "GALLERY_ENRICHMENT_SKIPPED target=%d reason=post_recovery_cooldown",
                target_id,
            )
            return False

        person = self.gallery.person_for_session_target(target_id)
        if person is None:
            return False

        try:
            persistent_references, changed = update_persistent_reference_bank(
                person.reference_embeddings,
                event.accepted_embedding,
                max_reference_embeddings=(
                    self.enrichment_config.max_reference_embeddings
                ),
                duplicate_similarity_threshold=(
                    self.enrichment_config.duplicate_similarity_threshold
                ),
            )
            if not changed:
                LOGGER.debug(
                    "GALLERY_ENRICHMENT_SKIPPED target=%d person=%d "
                    "reason=duplicate_or_not_more_diverse",
                    target_id,
                    person.person_id,
                )
                return False
            snapshot = self.gallery.feature_snapshot(
                person.person_id,
                persistent_references,
                normalized_centroid(persistent_references),
            )
        except (KeyError, TypeError, ValueError) as exc:
            LOGGER.error(
                "GALLERY_ENRICHMENT_REJECTED target=%d person=%d reason=%s",
                target_id,
                person.person_id,
                exc,
            )
            return False

        try:
            self.repository.update_person_features(
                snapshot.person_id,
                snapshot.reference_embeddings,
                snapshot.centroid,
            )
        except Exception:
            LOGGER.exception(
                "GALLERY_ENRICHMENT_FAILED target=%d person=%d",
                target_id,
                person.person_id,
            )
            return False

        try:
            self.gallery.apply_feature_snapshot(snapshot)
        except Exception:
            LOGGER.exception(
                "GALLERY_ENRICHMENT_CONSISTENCY_ERROR target=%d person=%d",
                target_id,
                person.person_id,
            )
            try:
                persisted = self.repository.load_person(person.person_id)
                if persisted is None:
                    raise RepositoryError(
                        f"updated person disappeared: {person.person_id}"
                    )
                self.gallery.restore_person(persisted)
            except Exception:
                LOGGER.exception(
                    "GALLERY_ENRICHMENT_CONSISTENCY_RESTORE_FAILED person=%d",
                    person.person_id,
                )
            return False

        LOGGER.debug(
            "GALLERY_ENRICHED person=%d target=%d references=%d",
            snapshot.person_id,
            target_id,
            len(snapshot.reference_embeddings),
        )
        return True

    def enrich_reference_updates(
        self,
        events: Iterable[ReferenceUpdateEvent],
    ) -> int:
        """Apply a batch of already accepted, one-time reference events."""

        return sum(self.enrich_reference_update(event) for event in events)

    def detach_session_target(self, target_id: int) -> bool:
        """Detach a runtime target while preserving Person Gallery data."""

        detached = self.gallery.detach_session_target(target_id)
        self._explicitly_enrolled_target_ids.discard(target_id)
        self._post_recovery_blocked.discard(target_id)
        self._stable_active_frames.pop(target_id, None)
        self._runtime_targets_by_id.pop(target_id, None)
        return detached

    def _mark_explicit_enrollment(self, target_id: int) -> None:
        if target_id in self._explicitly_enrolled_target_ids:
            return
        self._explicitly_enrolled_target_ids.add(target_id)
        # Initial G enrollment is explicitly exempt from the post-recovery
        # cooldown.  A target that later becomes LOST will be blocked again by
        # update_runtime_state().
        self._post_recovery_blocked.discard(target_id)
        self._stable_active_frames[target_id] = (
            self.enrichment_config.post_recovery_stable_frames
        )

    def remove(self, person_id: int) -> bool:
        """Delete a person from disk first, then remove it from memory."""

        in_memory = self.gallery.get(person_id)
        target_id = self.gallery.session_target_for_person_id(person_id)
        deleted = self.repository.delete_person(person_id)
        if not deleted:
            if in_memory is not None:
                raise RepositoryError(
                    f"Gallery memory/database mismatch for person_id={person_id}"
                )
            return False
        self.gallery.remove(person_id)
        if target_id is not None:
            self._explicitly_enrolled_target_ids.discard(target_id)
            self._post_recovery_blocked.discard(target_id)
            self._stable_active_frames.pop(target_id, None)
            self._runtime_targets_by_id.pop(target_id, None)
        return True

    def remove_many(self, person_ids: Iterable[int]) -> tuple[int, ...]:
        ids = tuple(int(person_id) for person_id in person_ids)
        target_ids = {
            person_id: self.gallery.session_target_for_person_id(person_id)
            for person_id in ids
        }
        deleted = self.repository.delete_people(ids)
        for person_id in deleted:
            self.gallery.remove(person_id)
            target_id = target_ids.get(person_id)
            if target_id is not None:
                self._explicitly_enrolled_target_ids.discard(target_id)
                self._post_recovery_blocked.discard(target_id)
                self._stable_active_frames.pop(target_id, None)
                self._runtime_targets_by_id.pop(target_id, None)
        return deleted

    def clear(self) -> None:
        """Clear persisted people first, then clear the in-memory Gallery."""

        self.repository.clear()
        self.gallery.clear()
        self._explicitly_enrolled_target_ids.clear()
        self._post_recovery_blocked.clear()
        self._stable_active_frames.clear()
        self._runtime_targets_by_id.clear()
