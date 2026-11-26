from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from src.database import GalleryRepository, RepositoryError
from src.config import GalleryEnrichmentConfig
from src.gallery import TargetGallery
from src.gallery_service import GalleryPersistenceService
from src.models import SessionTarget, TargetState
from src.target_recovery import ReferenceUpdateEvent


_TEST_TEMP_PARENT = Path(__file__).resolve().parents[1] / ".test_tmp"
_TEST_TEMP_PARENT.mkdir(parents=True, exist_ok=True)


def _remove_database_files(path: Path) -> None:
    for candidate in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
        candidate.unlink(missing_ok=True)


def _embedding() -> np.ndarray:
    value = np.zeros((512,), dtype=np.float32)
    value[0] = 1.0
    return value


def _target(target_id: int) -> SessionTarget:
    embedding = _embedding()
    return SessionTarget(
        target_id=target_id,
        current_track_id=target_id + 10,
        last_track_id=target_id + 10,
        state=TargetState.ACTIVE,
        reference_embeddings=[embedding.copy()],
        centroid=embedding.copy(),
    )


class FailingRepository:
    def __init__(self) -> None:
        self.save_calls = 0

    def save_person(self, person) -> None:
        self.save_calls += 1
        raise RepositoryError("forced save failure")


class FailingUpdateRepository:
    def __init__(self, delegate: GalleryRepository) -> None:
        self.delegate = delegate

    def save_person(self, person) -> None:
        self.delegate.save_person(person)

    def update_person_features(self, person_id, reference_embeddings, centroid) -> None:
        del person_id, reference_embeddings, centroid
        raise RepositoryError("forced update failure")

    def load_person(self, person_id):
        return self.delegate.load_person(person_id)


def _second_embedding() -> np.ndarray:
    value = np.zeros((512,), dtype=np.float32)
    value[1] = 1.0
    return value


def _basis_embedding(index: int) -> np.ndarray:
    value = np.zeros((512,), dtype=np.float32)
    value[index] = 1.0
    return value


def _event(
    target: SessionTarget,
    references: list[np.ndarray],
    accepted: np.ndarray | None = None,
) -> ReferenceUpdateEvent:
    accepted_embedding = references[-1] if accepted is None else accepted
    return ReferenceUpdateEvent(
        target_id=target.target_id,
        frame_index=20,
        reference_embeddings=tuple(reference.copy() for reference in references),
        centroid=references[-1].copy(),
        accepted_embedding=accepted_embedding.copy(),
        target_state=TargetState.ACTIVE,
    )


class GalleryPersistenceServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.database_path = _TEST_TEMP_PARENT / "gallery_service_tests.db"
        _remove_database_files(self.database_path)
        self.repository = GalleryRepository(self.database_path)
        self.gallery = TargetGallery()
        self.service = GalleryPersistenceService(self.gallery, self.repository)

    def tearDown(self) -> None:
        _remove_database_files(self.database_path)

    def test_new_enrollment_is_saved_and_duplicate_is_not_written_again(self) -> None:
        target = _target(1)
        first = self.service.enroll(target)
        second = self.service.enroll(target)

        self.assertIs(first, second)
        self.assertEqual(tuple(p.person_id for p in self.repository.load_all()), (1,))

    def test_new_enrollment_failure_rolls_back_only_new_person(self) -> None:
        failing_service = GalleryPersistenceService(TargetGallery(), FailingRepository())

        with self.assertRaises(RepositoryError):
            failing_service.enroll(_target(1))

        self.assertEqual(failing_service.gallery.all_people(), ())
        self.assertIsNone(failing_service.gallery.person_for_session_target(1))

    def test_external_import_persists_without_session_target_mapping(self) -> None:
        snapshot = b"external-person-jpeg"
        person = self.service.import_external_identity(_embedding(), snapshot)

        self.assertEqual(person.person_id, 1)
        self.assertIsNone(self.gallery.person_for_session_target(999))
        self.assertEqual(self.repository.load_snapshot(person.person_id), snapshot)

        restarted_gallery = TargetGallery()
        restarted_service = GalleryPersistenceService(
            restarted_gallery,
            GalleryRepository(self.database_path),
        )
        restarted_service.load()
        restored = restarted_gallery.get(person.person_id)
        self.assertIsNotNone(restored)
        self.assertEqual(self.repository.load_snapshot(person.person_id), snapshot)
        self.assertIsNone(restarted_gallery.person_for_session_target(999))

    def test_external_import_failure_rolls_back_memory_identity(self) -> None:
        class FailingExternalRepository:
            def save_person_with_snapshot(self, person, image_jpeg) -> None:
                del person, image_jpeg
                raise RepositoryError("forced external import failure")

        gallery = TargetGallery()
        service = GalleryPersistenceService(gallery, FailingExternalRepository())

        with self.assertRaises(RepositoryError):
            service.import_external_identity(_embedding(), b"jpeg")

        self.assertEqual(gallery.all_people(), ())

    def test_external_import_and_manual_enrollment_share_allocator(self) -> None:
        external = self.service.import_external_identity(_embedding(), b"jpeg")
        manual = self.service.enroll(_target(2))

        self.assertEqual(external.person_id, 1)
        self.assertEqual(manual.person_id, 2)

    def test_duplicate_enrollment_failure_does_not_remove_existing_person(self) -> None:
        gallery = TargetGallery()
        target = _target(1)
        existing = gallery.enroll(target)
        repository = FailingRepository()
        service = GalleryPersistenceService(gallery, repository)

        result = service.enroll(target)

        self.assertIs(result, existing)
        self.assertEqual(repository.save_calls, 0)
        self.assertIs(gallery.get(existing.person_id), existing)
        self.assertIs(gallery.person_for_session_target(target.target_id), existing)

    def test_remove_deletes_database_then_memory(self) -> None:
        target = _target(1)
        person = self.service.enroll(target)

        self.assertTrue(self.service.remove(person.person_id))

        self.assertIsNone(self.gallery.get(person.person_id))
        self.assertEqual(self.repository.load_all(), ())

    def test_clear_deletes_database_then_memory(self) -> None:
        self.service.enroll(_target(1))
        self.service.enroll(_target(2))

        self.service.clear()

        self.assertEqual(self.gallery.all_people(), ())
        self.assertEqual(self.repository.load_all(), ())

    def test_accepted_reference_enriches_explicit_gallery_person(self) -> None:
        target = _target(1)
        person = self.service.enroll(target)
        updated = self.service.enrich_reference_update(
            _event(target, [_embedding(), _second_embedding()])
        )

        self.assertTrue(updated)
        persisted = self.repository.load_all()[0]
        self.assertEqual(persisted.person_id, person.person_id)
        self.assertEqual(len(persisted.reference_embeddings), 2)
        in_memory = self.gallery.get(person.person_id)
        assert in_memory is not None
        self.assertEqual(len(in_memory.reference_embeddings), 2)

    def test_enrichment_uses_only_the_new_accepted_embedding(self) -> None:
        target = _target(1)
        person = self.service.enroll(target)
        unrelated_runtime_reference = np.zeros((512,), dtype=np.float32)
        unrelated_runtime_reference[2] = 1.0

        updated = self.service.enrich_reference_update(
            _event(
                target,
                [_embedding(), unrelated_runtime_reference],
                accepted=_second_embedding(),
            )
        )

        self.assertTrue(updated)
        persisted = self.repository.load_all()[0]
        self.assertEqual(len(persisted.reference_embeddings), 2)
        self.assertTrue(
            np.allclose(persisted.reference_embeddings[0], _embedding())
        )
        self.assertTrue(
            np.allclose(persisted.reference_embeddings[1], _second_embedding())
        )
        self.assertFalse(
            np.allclose(
                persisted.reference_embeddings[1], unrelated_runtime_reference
            )
        )
        self.assertEqual(persisted.person_id, person.person_id)

    def test_persistent_representatives_survive_restart(self) -> None:
        target = _target(1)
        person = self.service.enroll(target)

        # Simulate accepted runtime events from several distinct pose
        # clusters.  The event's runtime bank is deliberately irrelevant to
        # persistent enrichment; only accepted_embedding is consumed.
        for index in range(1, 8):
            candidate = _basis_embedding(index)
            self.assertTrue(
                self.service.enrich_reference_update(
                    _event(target, [_embedding(), candidate], accepted=candidate)
                )
            )

        # Repeated late-pose samples are rejected as duplicates and cannot
        # replace the representative bank's anchor or varied references.
        late_pose = _basis_embedding(7)
        late_pose[8] = 0.01
        late_pose /= np.linalg.norm(late_pose)
        self.assertFalse(
            self.service.enrich_reference_update(
                _event(target, [_embedding(), late_pose], accepted=late_pose)
            )
        )

        persisted_before_restart = self.repository.load_all()[0]
        self.assertEqual(persisted_before_restart.person_id, person.person_id)
        self.assertEqual(len(persisted_before_restart.reference_embeddings), 8)

        restarted_repository = GalleryRepository(self.database_path)
        restarted_gallery = TargetGallery()
        restarted_service = GalleryPersistenceService(
            restarted_gallery,
            restarted_repository,
        )
        restarted_service.load()
        restored = restarted_gallery.get(person.person_id)

        assert restored is not None
        self.assertEqual(len(restored.reference_embeddings), 8)
        self.assertTrue(np.allclose(restored.reference_embeddings[0], _embedding()))
        self.assertTrue(
            all(
                any(
                    np.allclose(reference, _basis_embedding(index))
                    for reference in restored.reference_embeddings
                )
                for index in range(1, 8)
            )
        )
        self.assertTrue(
            np.allclose(
                restored.centroid,
                persisted_before_restart.centroid,
            )
        )
        self.assertIsNone(restarted_gallery.person_for_session_target(target.target_id))

    def test_enrichment_respects_post_recovery_stable_cooldown(self) -> None:
        service = GalleryPersistenceService(
            self.gallery,
            self.repository,
            enrichment_config=GalleryEnrichmentConfig(
                post_recovery_stable_frames=2
            ),
        )
        target = _target(1)
        service.enroll(target)

        target.state = TargetState.LOST
        target.current_track_id = None
        service.update_runtime_state([target], 1)
        target.state = TargetState.ACTIVE
        target.current_track_id = 11
        target.last_recovery_frame = 2
        service.update_runtime_state([target], 2)
        self.assertFalse(
            service.enrich_reference_update(
                _event(target, [_embedding(), _second_embedding()])
            )
        )

        service.update_runtime_state([target], 3)
        self.assertFalse(
            service.enrich_reference_update(
                _event(target, [_embedding(), _second_embedding()])
            )
        )
        service.update_runtime_state([target], 4)
        self.assertTrue(
            service.enrich_reference_update(
                _event(target, [_embedding(), _second_embedding()])
            )
        )

        target.state = TargetState.LOST
        target.current_track_id = None
        service.update_runtime_state([target], 5)
        target.state = TargetState.ACTIVE
        target.current_track_id = 12
        target.last_recovery_frame = 6
        service.update_runtime_state([target], 6)
        self.assertFalse(
            service.enrich_reference_update(
                _event(target, [_embedding(), _second_embedding()])
            )
        )

    def test_same_frame_recovery_starts_cooldown_without_prior_lost_snapshot(self) -> None:
        service = GalleryPersistenceService(
            self.gallery,
            self.repository,
            enrichment_config=GalleryEnrichmentConfig(
                post_recovery_stable_frames=2
            ),
        )
        target = _target(1)
        person = service.enroll_with_snapshot(
            target,
            np.zeros((80, 80, 3), dtype=np.uint8),
            (0, 0, 40, 70),
            face_embedding=_embedding(),
        )

        # The service never saw LOST.  This is the same-frame final state
        # produced by TargetManager after a successful recovery.
        target.last_recovery_frame = 100
        service.update_runtime_state([target], 100)
        self.assertFalse(service.face_enrichment_allowed(target.target_id))
        self.assertFalse(
            service.enrich_reference_update(
                _event(target, [_embedding(), _second_embedding()])
            )
        )
        face_candidate = _embedding()
        face_candidate[1] = 0.5
        self.assertFalse(
            service.enrich_face_reference(person.person_id, face_candidate)
        )

        service.update_runtime_state([target], 101)
        self.assertFalse(service.face_enrichment_allowed(target.target_id))
        service.update_runtime_state([target], 102)
        self.assertTrue(service.face_enrichment_allowed(target.target_id))
        self.assertTrue(
            service.enrich_face_reference(person.person_id, face_candidate)
        )

    def test_missing_active_grace_frame_does_not_count_as_stable(self) -> None:
        service = GalleryPersistenceService(
            self.gallery,
            self.repository,
            enrichment_config=GalleryEnrichmentConfig(
                post_recovery_stable_frames=2
            ),
        )
        target = _target(1)
        service.enroll(target)
        target.state = TargetState.LOST
        target.current_track_id = None
        service.update_runtime_state([target], 1)

        target.state = TargetState.ACTIVE
        target.current_track_id = 11
        target.last_recovery_frame = 2
        target.missing_frames = 0
        service.update_runtime_state([target], 2)

        target.missing_frames = 1
        service.update_runtime_state([target], 3)
        target.missing_frames = 0
        service.update_runtime_state([target], 4)
        self.assertFalse(
            service.enrich_reference_update(
                _event(target, [_embedding(), _second_embedding()])
            )
        )

        service.update_runtime_state([target], 5)
        self.assertTrue(
            service.enrich_reference_update(
                _event(target, [_embedding(), _second_embedding()])
            )
        )

    def test_auto_recognized_target_requires_explicit_g_before_enrichment(self) -> None:
        target = _target(1)
        person = self.service.enroll(target)
        self.gallery.detach_session_target(target.target_id)

        # Simulate a new-process auto-recognized target mapping without G.
        auto_target = _target(2)
        self.gallery.attach_session_target(auto_target.target_id, person.person_id)
        event = _event(auto_target, [_embedding(), _second_embedding()])
        self.assertFalse(self.service.enrich_reference_update(event))
        self.assertEqual(len(self.repository.load_all()[0].reference_embeddings), 1)

        # A later explicit G is idempotent: it marks provenance but does not
        # save/insert a second GalleryPerson.
        enrolled = self.service.enroll(auto_target)
        self.assertEqual(enrolled.person_id, person.person_id)
        self.assertTrue(self.service.enrich_reference_update(event))
        self.assertEqual(
            tuple(p.person_id for p in self.repository.load_all()),
            (person.person_id,),
        )
        self.assertEqual(len(self.repository.load_all()[0].reference_embeddings), 2)

    def test_failed_enrichment_keeps_memory_and_database_old_features(self) -> None:
        target = _target(1)
        person = self.service.enroll(target)
        failing_service = GalleryPersistenceService(
            self.gallery,
            FailingUpdateRepository(self.repository),
        )
        # Establish explicit provenance in the service under test without a
        # second INSERT: the existing mapping is already present.
        failing_service.enroll(target)

        self.assertFalse(
            failing_service.enrich_reference_update(
                _event(target, [_embedding(), _second_embedding()])
            )
        )
        in_memory = self.gallery.get(person.person_id)
        persisted = self.repository.load_all()[0]
        assert in_memory is not None
        self.assertEqual(len(in_memory.reference_embeddings), 1)
        self.assertEqual(len(persisted.reference_embeddings), 1)


if __name__ == "__main__":
    unittest.main()
