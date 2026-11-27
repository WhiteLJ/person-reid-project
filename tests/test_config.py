from __future__ import annotations

import unittest
from pathlib import Path

from src.config import load_config, parse_source, resolve_device


class ConfigTests(unittest.TestCase):
    def test_parse_source_supports_camera_index_and_path(self) -> None:
        self.assertEqual(parse_source(0), 0)
        self.assertEqual(parse_source("2"), 2)
        self.assertEqual(parse_source("videos/demo.mp4"), "videos/demo.mp4")

    def test_load_config_uses_zero_workers_by_default(self) -> None:
        config = load_config(Path("config/config.yaml"))
        self.assertEqual(config.runtime.num_workers, 0)
        self.assertEqual(config.video.source, 0)
        self.assertTrue(config.replay.enabled)
        self.assertEqual(
            config.replay.directory,
            Path("/home/HwHiAiUser/person_reid/replay").resolve(),
        )
        self.assertEqual(config.replay.segment_minutes, 10.0)
        self.assertEqual(config.replay.retention_segments, 4)
        self.assertEqual(config.replay.codec, "mp4v")
        self.assertEqual(config.replay.queue_size, 120)
        self.assertEqual(config.activity_feed.max_events, 100)
        self.assertEqual(config.activity_feed.alarm_flash_seconds, 8.0)
        self.assertEqual(config.activity_feed.alarm_flash_interval_ms, 500)
        self.assertEqual(config.recognition_log.max_events, 1000)
        self.assertEqual(config.inference.backend, "torch")
        self.assertEqual(config.ascend.device_id, 0)
        self.assertEqual(
            config.ascend.vehicle_reid_model,
            Path("weights/atlas/vehicle_sbs_r50_ibn.om").resolve(),
        )
        self.assertEqual(config.ascend.vehicle_reid_dynamic_batches, (1, 2, 4, 8))
        self.assertEqual(
            config.ascend.yolo_model,
            Path("weights/atlas/yolov8n.om").resolve(),
        )
        self.assertEqual(
            config.ascend.reid_model,
            Path("weights/atlas/osnet_x0_25.om").resolve(),
        )
        self.assertEqual(config.ascend.reid_dynamic_batches, (1, 2, 4, 8))
        self.assertEqual(
            config.tracking.tracker,
            str(Path("config/trackers/botsort_fixed_camera.yaml").resolve()),
        )
        self.assertTrue(config.tracking.persist)
        self.assertAlmostEqual(config.selection.min_iou, 0.20)
        self.assertEqual(config.reid.model_name, "osnet_x0_25")
        self.assertTrue(config.face_identity.enabled)
        self.assertEqual(config.face_identity.detector_input_size, 320)
        self.assertEqual(config.face_identity.max_live_tracks_per_frame, 1)
        self.assertEqual(config.face_identity.pending_max_age_frames, 30)
        self.assertEqual(config.face_identity.active_enrichment_interval_frames, 50)
        self.assertEqual(
            config.ascend.face_detector_model,
            Path("weights/atlas/face_det_2.5g.om").resolve(),
        )
        self.assertEqual(
            config.ascend.face_recognizer_model,
            Path("weights/atlas/face_w600k_r50.om").resolve(),
        )
        self.assertEqual(
            config.reid.weight,
            Path("weights/reid/osnet_x0_25_msmt17.pth").resolve(),
        )
        self.assertEqual((config.reid.image_height, config.reid.image_width), (256, 128))
        self.assertEqual((config.reid.min_crop_width, config.reid.min_crop_height), (40, 100))
        self.assertTrue(config.vehicle_reid.enabled)
        self.assertEqual(config.vehicle_reid.model_name, "sbs_R50-ibn")
        self.assertEqual(config.multiclass_tracking.vehicle_class_ids, (2, 5, 7))
        self.assertEqual(
            config.vehicle_reid.weight,
            Path("weights/vehicle_reid/veri_sbs_R50-ibn.pth").resolve(),
        )
        self.assertEqual(
            config.vehicle_reid.config,
            Path("config/vehicle_reid/sbs_R50-ibn.yml").resolve(),
        )
        self.assertEqual(
            (config.vehicle_reid.image_height, config.vehicle_reid.image_width),
            (256, 256),
        )
        self.assertEqual(config.vehicle_recovery.recovery_candidates_per_frame, 1)
        self.assertAlmostEqual(config.vehicle_recovery.recovery_threshold, 0.60)
        self.assertAlmostEqual(config.vehicle_recovery.recovery_margin, 0.08)
        self.assertAlmostEqual(
            config.vehicle_recovery.reference_update_threshold, 0.55
        )
        self.assertAlmostEqual(
            config.vehicle_recovery.recovery_reference_support_threshold, 0.55
        )
        self.assertEqual(config.vehicle_recovery.max_reference_embeddings, 8)
        self.assertAlmostEqual(
            config.vehicle_reid_quality.max_vehicle_overlap_ratio, 0.60
        )
        self.assertEqual(
            (
                config.vehicle_reid_quality.min_crop_width,
                config.vehicle_reid_quality.min_crop_height,
            ),
            (40, 40),
        )
        self.assertEqual(config.reid_recovery.lost_grace_frames, 5)
        self.assertEqual(config.reid_recovery.reference_update_interval_frames, 15)
        self.assertEqual(config.reid_recovery.recovery_interval_frames, 5)
        self.assertEqual(config.session_target.lost_retention_seconds, 600.0)
        self.assertEqual(config.reid_recovery.max_reference_embeddings, 8)
        self.assertAlmostEqual(config.reid_recovery.recovery_threshold, 0.85)
        self.assertAlmostEqual(config.reid_recovery.recovery_margin, 0.05)
        self.assertAlmostEqual(config.reid_recovery.reference_update_threshold, 0.80)
        self.assertAlmostEqual(
            config.reid_recovery.recovery_reference_support_threshold, 0.80
        )
        self.assertEqual(config.reid_recovery.recovery_reference_support_top_k, 3)
        self.assertEqual(config.reid_recovery.recovery_min_track_age_frames, 3)
        self.assertEqual(config.reid_recovery.recovery_confirmation_hits, 2)
        self.assertEqual(config.reid_recovery.recovery_pending_max_age_frames, 60)
        self.assertEqual(config.reid_recovery.recovery_candidates_per_frame, 3)
        self.assertEqual(config.gallery_enrichment.post_recovery_stable_frames, 30)
        self.assertEqual(config.gallery_enrichment.max_reference_embeddings, 8)
        self.assertAlmostEqual(
            config.gallery_enrichment.duplicate_similarity_threshold, 0.95
        )
        self.assertAlmostEqual(config.reid_quality.min_track_confidence, 0.35)
        self.assertAlmostEqual(config.reid_quality.max_edge_truncation_ratio, 0.30)
        self.assertAlmostEqual(config.reid_quality.max_person_overlap_ratio, 0.40)
        self.assertTrue(config.active_identity_guard.enabled)
        self.assertEqual(config.active_identity_guard.bbox_history_frames, 5)
        self.assertAlmostEqual(config.active_identity_guard.overlap_trigger_ratio, 0.15)
        self.assertEqual(config.active_identity_guard.confirmation_hits, 2)
        self.assertAlmostEqual(config.reid_quality.min_frame_edge_margin_ratio, 0.01)
        self.assertTrue(config.gallery_recognition.enabled)
        self.assertEqual(config.gallery_recognition.recognition_interval_frames, 10)
        self.assertEqual(config.gallery_recognition.min_track_age_frames, 5)
        self.assertAlmostEqual(config.gallery_recognition.recognition_threshold, 0.80)
        self.assertAlmostEqual(config.gallery_recognition.recognition_margin, 0.05)
        self.assertEqual(config.gallery_recognition.confirmation_hits, 2)
        self.assertEqual(config.gallery_recognition.recognition_candidates_per_frame, 3)
        self.assertEqual(config.gallery_recognition.unmatched_retry_interval_frames, 15)
        self.assertTrue(config.vehicle_gallery_recognition.enabled)
        self.assertEqual(
            config.vehicle_gallery_recognition.recognition_interval_frames, 5
        )
        self.assertEqual(config.vehicle_gallery_recognition.min_track_age_frames, 3)
        self.assertAlmostEqual(
            config.vehicle_gallery_recognition.recognition_threshold, 0.60
        )
        self.assertAlmostEqual(
            config.vehicle_gallery_recognition.recognition_margin, 0.08
        )
        self.assertEqual(config.vehicle_gallery_recognition.confirmation_hits, 2)
        self.assertEqual(
            config.vehicle_gallery_recognition.recognition_candidates_per_frame, 1
        )
        self.assertEqual(
            config.vehicle_gallery_recognition.unmatched_retry_interval_frames, 15
        )
        self.assertEqual(
            config.vehicle_gallery_enrichment.post_recovery_stable_frames, 30
        )
        self.assertEqual(
            config.vehicle_gallery_enrichment.max_reference_embeddings, 8
        )
        self.assertAlmostEqual(
            config.vehicle_gallery_enrichment.duplicate_similarity_threshold, 0.95
        )
        self.assertTrue(config.vehicle_plate.enabled)
        self.assertEqual(config.vehicle_plate.provider, "hyperlpr3")
        self.assertEqual(config.vehicle_plate.confirmation_hits, 2)
        self.assertEqual(config.vehicle_plate.max_new_plate_inferences_per_frame, 1)
        self.assertEqual(config.vehicle_plate.min_inference_interval_ms, 500)
        self.assertEqual(
            config.database.path,
            Path("database/person_reid.db").resolve(),
        )
        self.assertEqual(
            config.vehicle_database.path,
            Path("database/vehicle_reid.db").resolve(),
        )
        self.assertFalse(config.ui.show_unselected_tracks)
        self.assertEqual(config.ui.max_display_width, 1280)
        self.assertTrue(config.diagnostics.enabled)
        self.assertEqual(config.diagnostics.log_interval_frames, 300)

    def test_auto_device_is_supported(self) -> None:
        self.assertIn(resolve_device("auto"), {"cpu", "cuda"})

    def test_atlas_config_selects_ascend_without_changing_business_paths(self) -> None:
        config = load_config(Path("config/config_atlas.yaml"))

        self.assertEqual(config.inference.backend, "ascend")
        self.assertEqual(config.activity_feed.max_events, 100)
        self.assertEqual(config.activity_feed.alarm_flash_seconds, 8.0)
        self.assertEqual(config.activity_feed.alarm_flash_interval_ms, 500)
        self.assertEqual(config.recognition_log.max_events, 1000)
        self.assertEqual(config.model.device, "cpu")
        self.assertEqual(
            config.ascend.vehicle_reid_model,
            Path("weights/atlas/vehicle_sbs_r50_ibn.om").resolve(),
        )
        self.assertEqual(config.ascend.vehicle_reid_dynamic_batches, (1, 2, 4, 8))
        self.assertEqual(
            config.ascend.yolo_model,
            Path("weights/atlas/yolov8n.om").resolve(),
        )
        self.assertEqual(
            config.ascend.reid_model,
            Path("weights/atlas/osnet_x0_25.om").resolve(),
        )
        self.assertEqual(config.ascend.reid_dynamic_batches, (1, 2, 4, 8))
        self.assertEqual(config.reid_recovery.recovery_threshold, 0.83)
        self.assertEqual(config.reid_recovery.recovery_interval_frames, 1)
        self.assertEqual(config.reid_recovery.recovery_min_track_age_frames, 2)
        self.assertEqual(
            config.reid_recovery.recovery_reference_support_threshold, 0.78
        )
        self.assertEqual(config.reid_recovery.recovery_reference_support_top_k, 3)
        self.assertEqual(config.reid_recovery.recovery_candidates_per_frame, 3)
        self.assertEqual(config.session_target.lost_retention_seconds, 600.0)
        self.assertEqual(config.gallery_recognition.recognition_threshold, 0.78)
        self.assertEqual(config.gallery_recognition.recognition_interval_frames, 2)
        self.assertEqual(config.gallery_recognition.min_track_age_frames, 2)
        self.assertEqual(config.gallery_recognition.recognition_candidates_per_frame, 3)
        self.assertEqual(config.gallery_recognition.unmatched_retry_interval_frames, 3)
        self.assertEqual(config.vehicle_recovery.recovery_interval_frames, 1)
        self.assertEqual(config.vehicle_recovery.recovery_min_track_age_frames, 2)
        self.assertEqual(config.vehicle_recovery.recovery_threshold, 0.59)
        self.assertEqual(
            config.vehicle_recovery.recovery_reference_support_threshold, 0.54
        )
        self.assertEqual(
            config.vehicle_gallery_recognition.recognition_interval_frames, 1
        )
        self.assertEqual(
            config.vehicle_gallery_recognition.min_track_age_frames, 2
        )
        self.assertEqual(
            config.vehicle_gallery_recognition.unmatched_retry_interval_frames, 3
        )
        self.assertEqual(
            config.vehicle_gallery_recognition.recognition_threshold, 0.59
        )
        self.assertTrue(config.vehicle_plate.enabled)
        self.assertEqual(config.vehicle_plate.min_inference_interval_ms, 500)
        self.assertAlmostEqual(
            config.reid_quality.min_frame_edge_margin_ratio, 0.01
        )
        self.assertAlmostEqual(config.reid_quality.max_person_overlap_ratio, 0.40)
        self.assertAlmostEqual(config.active_identity_guard.clear_overlap_ratio, 0.15)
        self.assertFalse(config.ui.show_unselected_tracks)
        self.assertAlmostEqual(
            config.gallery_enrichment.duplicate_similarity_threshold, 0.95
        )
        self.assertEqual(
            config.vehicle_database.path,
            Path("database/vehicle_reid.db").resolve(),
        )


if __name__ == "__main__":
    unittest.main()
