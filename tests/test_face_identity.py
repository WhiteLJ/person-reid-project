from __future__ import annotations

from pathlib import Path
import sqlite3
import unittest
from dataclasses import replace

import cv2
import numpy as np

from src.config import FaceIdentityConfig, ReIDConfig, ReIDQualityConfig
from src.database import GalleryRepository
from src.face_identity import (
    align_face,
    decode_scrfd_outputs,
    preprocess_arcface,
    preprocess_scrfd_image,
)
from src.face_track_cache import FaceTrackCache
from src.gallery import TargetGallery
from src.models import TargetState, Track
from src.person_face_recovery import PersonFaceRecoveryCoordinator
from src.person_face_recognition import PersonFaceRecognitionCoordinator
from src.target_manager import TargetManager


TEST_ROOT = Path(__file__).resolve().parents[1] / ".test_tmp"
TEST_ROOT.mkdir(parents=True, exist_ok=True)


def _embedding(index: int = 0) -> np.ndarray:
    value = np.zeros((512,), dtype=np.float32)
    value[index] = 1.0
    return value


class _FakeFaceBackend:
    def __init__(self, embedding: np.ndarray | None) -> None:
        self.embedding = embedding

    def extract_best_from_person_crop(self, image, *, track_id=None, frame_index=None):
        del image
        if self.embedding is None:
            return None
        from src.face_identity import FaceObservation

        return FaceObservation(
            track_id=track_id,
            frame_index=frame_index,
            bbox=(10.0, 10.0, 50.0, 60.0),
            landmarks=np.zeros((5, 2), dtype=np.float32),
            detection_confidence=0.99,
            sharpness=100.0,
            embedding=self.embedding.copy(),
        )


class _FakeBodyExtractor:
    def extract(self, image):
        del image
        return _embedding(1)


class FacePreprocessingTests(unittest.TestCase):
    def test_scrfd_preprocess_is_fixed_nchw_and_arcface_is_fixed_nchw(self) -> None:
        image = np.zeros((100, 60, 3), dtype=np.uint8)
        tensor, scale, padding = preprocess_scrfd_image(image)
        self.assertEqual(tensor.shape, (1, 3, 320, 320))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertGreater(scale, 0.0)
        self.assertEqual(len(padding), 2)
        self.assertEqual(preprocess_arcface(image).shape, (1, 3, 112, 112))

    def test_arcface_alignment_uses_five_points(self) -> None:
        image = np.full((160, 160, 3), 127, dtype=np.uint8)
        landmarks = np.asarray(
            ((38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366), (41.5493, 92.3655), (70.7299, 92.2041)),
            dtype=np.float32,
        )
        aligned = align_face(image, landmarks)
        self.assertEqual(aligned.shape, (112, 112, 3))

    def test_scrfd_nine_output_decode(self) -> None:
        outputs = []
        for stride in (8, 16, 32):
            grid = 320 // stride
            count = grid * grid * 2
            score = np.zeros((1, count, 1), dtype=np.float32)
            box = np.ones((1, count, 4), dtype=np.float32) * 2.0
            kps = np.zeros((1, count, 10), dtype=np.float32)
            if stride == 8:
                score[0, 0, 0] = 0.99
            outputs.append(score)
            outputs.append(box)
            outputs.append(kps)
        # The model contract is scores x3, boxes x3, landmarks x3.
        ordered = [outputs[0], outputs[3], outputs[6], outputs[1], outputs[4], outputs[7], outputs[2], outputs[5], outputs[8]]
        detections = decode_scrfd_outputs(ordered)
        self.assertGreaterEqual(len(detections), 1)
        self.assertGreaterEqual(detections[0].confidence, 0.99)

    def test_scrfd_anchor_center_uses_grid_origin_without_half_stride(self) -> None:
        outputs = []
        for stride in (8, 16, 32):
            grid = 320 // stride
            count = grid * grid * 2
            score = np.zeros((1, count, 1), dtype=np.float32)
            box = np.zeros((1, count, 4), dtype=np.float32)
            kps = np.zeros((1, count, 10), dtype=np.float32)
            if stride == 8:
                score[0, 0, 0] = 0.99
                box[0, 0] = 2.0
                kps[0, 0] = 1.0
            outputs.append(score)
            outputs.append(box)
            outputs.append(kps)
        ordered = [
            outputs[0], outputs[3], outputs[6],
            outputs[1], outputs[4], outputs[7],
            outputs[2], outputs[5], outputs[8],
        ]
        detections = decode_scrfd_outputs(ordered, nms_threshold=1.0)
        first = detections[0]
        self.assertEqual(first.bbox, (-16.0, -16.0, 16.0, 16.0))
        np.testing.assert_allclose(first.landmarks[0], (8.0, 8.0))


class FaceCacheAndCoordinatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = FaceIdentityConfig()
        self.frame = np.zeros((200, 120, 3), dtype=np.uint8)
        self.track = Track(1, (0, 0, 100, 180), 0.99, 0)

    def test_cache_runs_at_most_one_face_task_per_update(self) -> None:
        cache = FaceTrackCache()
        backend = _FakeFaceBackend(_embedding())
        cache.update_one(self.frame, (self.track,), 1, backend, self.config, priority_track_ids=(1,))
        self.assertEqual(cache.detector_calls, 1)

    def test_active_enrichment_uses_low_frequency_for_negative_face_result(self) -> None:
        cache = FaceTrackCache()
        config = replace(
            self.config,
            negative_cache_frames=1,
            active_enrichment_interval_frames=50,
        )
        backend = _FakeFaceBackend(None)
        cache.update_one(
            self.frame,
            (self.track,),
            1,
            backend,
            config,
            priority_track_ids=(1,),
            active_enrichment_track_ids=(1,),
        )
        cache.update_one(
            self.frame,
            (self.track,),
            2,
            backend,
            config,
            priority_track_ids=(1,),
            active_enrichment_track_ids=(1,),
        )
        self.assertEqual(cache.detector_calls, 1)

    def test_cache_removes_missing_track_before_id_reuse(self) -> None:
        cache = FaceTrackCache()
        backend = _FakeFaceBackend(_embedding())
        cache.update_one(self.frame, (self.track,), 1, backend, self.config, priority_track_ids=(1,))
        cache.begin_frame((), 2)
        replacement = Track(1, (0, 0, 100, 180), 0.99, 0)
        self.assertIsNone(cache.observation(1, 2, self.config.cache_max_age_frames))
        cache.update_one(self.frame, (replacement,), 2, backend, self.config, priority_track_ids=(1,))
        self.assertIsNotNone(cache.observation(1, 2, self.config.cache_max_age_frames))
        cache.update_one(self.frame, (self.track,), 2, backend, self.config, priority_track_ids=(1,))
        self.assertEqual(cache.detector_calls, 2)

    def test_face_only_recognition_creates_body_session_target(self) -> None:
        gallery = TargetGallery()
        person = gallery.create_external_identity(None, face_embedding=_embedding())
        gallery.update_recognition_enabled(person.person_id, True)
        manager = TargetManager()
        cache = FaceTrackCache()
        cache.update_one(self.frame, (self.track,), 1, _FakeFaceBackend(_embedding()), self.config, priority_track_ids=(1,))
        coordinator = PersonFaceRecognitionCoordinator(
            manager, gallery, cache, self.config, _FakeBodyExtractor(),
            # The coordinator only uses the extractor in this test.
            body_config=type("BodyConfig", (), {})(),
        )
        matches = coordinator.process_frame(self.frame, (self.track,), 1)
        self.assertEqual(len(matches), 1)
        target = manager.target_for_track(1)
        self.assertIsNotNone(target)
        self.assertEqual(len(target.reference_embeddings), 1)
        self.assertEqual(len(person.face_reference_embeddings), 1)

    def test_face_confirmation_does_not_count_same_cached_observation_twice(self) -> None:
        gallery = TargetGallery()
        person = gallery.create_external_identity(None, face_embedding=_embedding())
        gallery.update_recognition_enabled(person.person_id, True)
        manager = TargetManager()
        cache = FaceTrackCache()
        config = replace(
            self.config,
            inference_interval_frames=1,
            recognition_confirmation_hits=2,
        )
        backend = _FakeFaceBackend(_embedding())
        cache.update_one(self.frame, (self.track,), 1, backend, config, priority_track_ids=(1,))
        coordinator = PersonFaceRecognitionCoordinator(
            manager, gallery, cache, config, _FakeBodyExtractor(), body_config=type("BodyConfig", (), {})()
        )
        self.assertEqual(coordinator.process_frame(self.frame, (self.track,), 1), [])
        self.assertEqual(coordinator.process_frame(self.frame, (self.track,), 2), [])
        cache.update_one(self.frame, (self.track,), 2, backend, config, priority_track_ids=(1,))
        self.assertEqual(len(coordinator.process_frame(self.frame, (self.track,), 2)), 1)

    def test_face_recognition_body_quality_rejection_keeps_target_unbound(self) -> None:
        gallery = TargetGallery()
        person = gallery.create_external_identity(None, face_embedding=_embedding())
        gallery.update_recognition_enabled(person.person_id, True)
        manager = TargetManager()
        cache = FaceTrackCache()
        cache.update_one(
            self.frame,
            (self.track,),
            1,
            _FakeFaceBackend(_embedding()),
            self.config,
            priority_track_ids=(1,),
        )
        body_config = ReIDConfig("test", Path("test"), 256, 128, 10, 10)
        coordinator = PersonFaceRecognitionCoordinator(
            manager,
            gallery,
            cache,
            self.config,
            _FakeBodyExtractor(),
            body_config=body_config,
            body_quality_config=ReIDQualityConfig(),
        )
        self.assertEqual(coordinator.process_frame(self.frame, (self.track,), 1), [])
        self.assertIsNone(manager.target_for_track(1))

    def test_global_gallery_recognition_switch_disables_face_recognition(self) -> None:
        gallery = TargetGallery()
        person = gallery.create_external_identity(None, face_embedding=_embedding())
        gallery.update_recognition_enabled(person.person_id, True)
        manager = TargetManager()
        cache = FaceTrackCache()
        cache.update_one(
            self.frame,
            (self.track,),
            1,
            _FakeFaceBackend(_embedding()),
            self.config,
            priority_track_ids=(1,),
        )
        coordinator = PersonFaceRecognitionCoordinator(
            manager,
            gallery,
            cache,
            self.config,
            _FakeBodyExtractor(),
            body_config=type("BodyConfig", (), {})(),
            recognition_config=type("RecognitionConfig", (), {"enabled": False})(),
        )
        self.assertEqual(coordinator.process_frame(self.frame, (self.track,), 1), [])
        self.assertIsNone(manager.target_for_track(1))

    def test_face_recovery_does_not_depend_on_recognition_enabled(self) -> None:
        gallery = TargetGallery()
        manager = TargetManager()
        target = manager.select(self.track, _embedding(1), 1)
        person = gallery.enroll(target, (_embedding(),))
        self.assertFalse(person.recognition_enabled)
        manager.invalidate_active_binding(target.target_id)
        cache = FaceTrackCache()
        candidate = Track(2, (0, 0, 100, 180), 0.99, 0)
        cache.update_one(self.frame, (candidate,), 2, _FakeFaceBackend(_embedding()), self.config, priority_track_ids=(2,))
        coordinator = PersonFaceRecoveryCoordinator(manager, gallery, cache, self.config)
        matches = coordinator.process_frame((candidate,), 2)
        self.assertEqual(len(matches), 1)
        self.assertIs(manager.target_for_track(2), target)


class FacePersistenceTests(unittest.TestCase):
    def test_face_only_and_body_bootstrap_round_trip(self) -> None:
        path = TEST_ROOT / "face_identity.db"
        for suffix in ("", "-wal", "-shm"):
            Path(f"{path}{suffix}").unlink(missing_ok=True)
        gallery = TargetGallery()
        repository = GalleryRepository(path)
        person = gallery.create_external_identity(None, face_embedding=_embedding())
        repository.save_person(person)
        restored = repository.load_all()[0]
        self.assertFalse(restored.has_body_features)
        self.assertTrue(restored.has_face_features)
        repository.bootstrap_person_body_features(1, _embedding(1))
        restored = repository.load_all()[0]
        self.assertTrue(restored.has_body_features)
        self.assertTrue(restored.has_face_features)

    def test_old_schema_migrates_without_losing_body_identity(self) -> None:
        path = TEST_ROOT / "face_old_schema.db"
        for suffix in ("", "-wal", "-shm"):
            Path(f"{path}{suffix}").unlink(missing_ok=True)
        connection = sqlite3.connect(path)
        body = _embedding().astype("<f4").tobytes()
        connection.executescript(
            """
            CREATE TABLE gallery_person(person_id INTEGER PRIMARY KEY, label TEXT NOT NULL, centroid BLOB NOT NULL, centroid_dim INTEGER NOT NULL, centroid_dtype TEXT NOT NULL);
            CREATE TABLE gallery_embedding(person_id INTEGER NOT NULL, embedding_index INTEGER NOT NULL, embedding BLOB NOT NULL, embedding_dim INTEGER NOT NULL, embedding_dtype TEXT NOT NULL, PRIMARY KEY(person_id, embedding_index));
            CREATE TABLE gallery_meta(key TEXT PRIMARY KEY, value INTEGER NOT NULL);
            CREATE TABLE gallery_person_snapshot(person_id INTEGER PRIMARY KEY, image_jpeg BLOB NOT NULL);
            """
        )
        connection.execute("INSERT INTO gallery_person VALUES(1, ?, ?, 512, 'float32')", ('Target P001', body))
        connection.execute("INSERT INTO gallery_embedding VALUES(1, 0, ?, 512, 'float32')", (body,))
        connection.execute("INSERT INTO gallery_meta VALUES('next_person_id', 2)")
        connection.commit()
        connection.close()
        loaded = GalleryRepository(path).load_all()[0]
        self.assertEqual(loaded.person_id, 1)
        self.assertTrue(loaded.has_body_features)
        self.assertFalse(loaded.has_face_features)


if __name__ == "__main__":
    unittest.main()

