"""Single-threaded application runtime owned by a Qt worker thread."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from logging import getLogger
from pathlib import Path
from time import monotonic, perf_counter
from typing import Any

import numpy as np
import cv2
from PyQt6.QtCore import QObject, QTimer, pyqtSignal, pyqtSlot

from src.active_identity_guard import ActiveIdentityGuard
from src.ascend_runtime import AscendRuntime
from src.config import AppConfig, parse_source
from src.database import GalleryRepository
from src.frame_source import FrameSource, SourceReadStatus
from src.gallery import TargetGallery, format_person_id
from src.gallery_recognition import GalleryRecognitionCoordinator
from src.gallery_service import GalleryPersistenceService
from src.gallery_snapshot import crop_track_from_frame, encode_snapshot_image
from src.face_identity import OnnxFaceBackend, crop_person_face_roi
from src.face_track_cache import FaceTrackCache
from src.person_face_recovery import PersonFaceRecoveryCoordinator
from src.person_face_recognition import PersonFaceRecognitionCoordinator
from src.models import Track
from src.reid import ReIDExtractor
from src.reid_frame_cache import ReIDFrameCache
from src.recognition_log_database import RecognitionLogRepository
from src.replay_recorder import RollingReplayRecorder
from src.roi_selector import find_track_by_roi, roi_xyxy_to_xywh
from src.source_factory import create_frame_source
from src.target_manager import TargetManager
from src.target_recovery import TargetRecoveryCoordinator
from src.vehicle_gallery import VehicleTargetGallery, format_vehicle_id
from src.vehicle_gallery_recognition import VehicleGalleryRecognitionCoordinator
from src.vehicle_gallery_service import VehicleGalleryPersistenceService
from src.vehicle_recovery import VehicleRecoveryCoordinator
from src.vehicle_plate import (
    PlateConfirmation,
    VehiclePlateCoordinator,
    VehiclePlateOCRWorker,
    create_plate_provider,
)
from src.time_utils import current_local_timestamp
from src.visualization import draw_multiclass_tracks
from ui.qt.models import (
    ActivityEventDTO,
    AppearanceLogRecordDTO,
    GalleryRecordDTO,
    RuntimeFrame,
    SelectionResultDTO,
)


LOGGER = getLogger(__name__)


class _FrozenTargetView:
    """Render-only selection snapshot for a frozen edit frame."""

    def __init__(self) -> None:
        self._targets_by_track: dict[int, object] = {}

    @property
    def selected_track_ids(self) -> frozenset[int]:
        return frozenset(self._targets_by_track)

    def target_for_track(self, track_id: int) -> object | None:
        return self._targets_by_track.get(track_id)

    def bind(self, track_id: int, target: object) -> None:
        self._targets_by_track[int(track_id)] = target

    def unbind(self, track_id: int) -> None:
        self._targets_by_track.pop(int(track_id), None)

    def clear(self) -> None:
        self._targets_by_track.clear()


class RuntimeWorker(QObject):
    """Own all mutable runtime/business objects outside the GUI thread."""

    runtime_ready = pyqtSignal()
    frame_ready = pyqtSignal(object)
    selection_ready = pyqtSignal(object)
    selection_failed = pyqtSignal(str)
    edit_started = pyqtSignal(str)
    edit_finished = pyqtSignal()
    gallery_rows_ready = pyqtSignal(object)
    appearance_log_rows_ready = pyqtSignal(object)
    appearance_log_changed = pyqtSignal()
    activity_event_ready = pyqtSignal(object)
    gallery_mutation_done = pyqtSignal(str)
    status_message = pyqtSignal(str)
    fatal_error = pyqtSignal(str)
    shutdown_complete = pyqtSignal()

    def __init__(self, config: AppConfig, source_override: str | None = None) -> None:
        super().__init__()
        self.config = config
        if source_override is not None:
            self.config = replace(
                config, video=replace(config.video, source=parse_source(source_override))
            )
        self._timer: QTimer | None = None
        self._source: FrameSource | None = None
        self._ascend_runtime: AscendRuntime | None = None
        self._tracking_pipeline: Any = None
        self._reid_extractor: Any = None
        self._face_backend: Any = None
        self._vehicle_reid_extractor: Any = None
        self._person_manager: TargetManager | None = None
        self._vehicle_manager: TargetManager | None = None
        self._person_gallery: TargetGallery | None = None
        self._vehicle_gallery: VehicleTargetGallery | None = None
        self._person_service: GalleryPersistenceService | None = None
        self._vehicle_service: VehicleGalleryPersistenceService | None = None
        self._person_repository: GalleryRepository | None = None
        self._vehicle_repository: Any = None
        self._recognition_log: RecognitionLogRepository | None = None
        self._person_recovery: TargetRecoveryCoordinator | None = None
        self._vehicle_recovery: VehicleRecoveryCoordinator | None = None
        self._person_recognition: GalleryRecognitionCoordinator | None = None
        self._person_face_recovery: PersonFaceRecoveryCoordinator | None = None
        self._person_face_recognition: PersonFaceRecognitionCoordinator | None = None
        self._vehicle_recognition: VehicleGalleryRecognitionCoordinator | None = None
        self._vehicle_plate: VehiclePlateCoordinator | None = None
        self._vehicle_plate_ocr_worker: VehiclePlateOCRWorker | None = None
        self._replay_recorder: RollingReplayRecorder | None = None
        self._pending_external_vehicle_imports: dict[
            str, tuple[np.ndarray, bytes, np.ndarray]
        ] = {}
        self._next_external_import_id = 1
        self._person_guard: ActiveIdentityGuard | None = None
        self._person_cache = ReIDFrameCache()
        self._face_cache = FaceTrackCache()
        self._vehicle_cache = ReIDFrameCache()
        self._vehicle_class_ids: tuple[int, ...] = ()
        self._frame_index = -1
        self._current_frame: np.ndarray | None = None
        self._person_tracks: tuple[Track, ...] = ()
        self._vehicle_tracks: tuple[Track, ...] = ()
        self._last_annotated: np.ndarray | None = None
        self._last_fps = 0.0
        self._frame_times: deque[float] = deque(maxlen=30)
        self._last_face_stats_log_frame = -1
        self._face_enrichment_observation_frames: dict[tuple[int, int], int] = {}
        self._next_source_reconnect_at = 0.0
        self._source_failure_status_sent = False
        self._paused = False
        self._editing = False
        self._edit_mode: str | None = None
        self._frozen_frame: np.ndarray | None = None
        self._frozen_frame_index: int | None = None
        self._frozen_tracks: tuple[Track, ...] = ()
        self._frozen_person_view = _FrozenTargetView()
        self._frozen_vehicle_view = _FrozenTargetView()
        self._frozen_person_gallery_labels_by_track: dict[int, str] = {}
        self._frozen_vehicle_gallery_labels_by_target: dict[int, str] = {}
        self._pending_selection: tuple[str, Any, Track, np.ndarray] | None = None
        self._closing = False
        self._activity_sequence = 0

    @pyqtSlot()
    def start(self) -> None:
        try:
            self._initialize_runtime()
            self._source = create_frame_source(self.config)
            self._source.open()
            self._start_replay_recorder()
            self._timer = QTimer(self)
            self._timer.setInterval(1)
            self._timer.timeout.connect(self.process_next_frame)
            self._timer.start()
            self._publish_gallery_rows()
            self.runtime_ready.emit()
            self.status_message.emit("运行中")
        except Exception as exc:
            LOGGER.exception("QT_RUNTIME_START_FAILED")
            self.fatal_error.emit(str(exc))

    def _initialize_runtime(self) -> None:
        config = self.config
        try:
            log_config = getattr(config, "recognition_log", None)
            if log_config is None:
                raise AttributeError("recognition_log configuration is missing")
            recognition_log = RecognitionLogRepository(
                log_config.path, max_events=log_config.max_events
            )
            recognition_log.initialize()
            self._recognition_log = recognition_log
        except Exception:
            # Event history is diagnostic/persistent enrichment only; it must
            # never prevent the live tracking pipeline from starting.
            LOGGER.exception(
                "RECOGNITION_LOG_INIT_FAILED path=%s",
                getattr(getattr(config, "recognition_log", None), "path", None),
            )
            self._recognition_log = None
        is_torch_pc = config.inference.backend == "torch"
        person_repository = GalleryRepository(config.database.path)
        person_repository.initialize()
        person_gallery = TargetGallery()
        person_service = GalleryPersistenceService(
            person_gallery,
            person_repository,
            enrichment_config=config.gallery_enrichment,
            face_config=config.face_identity,
        )
        person_service.load()

        person_manager = TargetManager()
        self._person_repository = person_repository
        self._person_gallery = person_gallery
        self._person_service = person_service
        self._person_manager = person_manager

        try:
            if is_torch_pc:
                from src.pc_multiclass_tracking import MultiClassTrackingPipeline
                from src.vehicle_reid import VehicleReIDExtractor

                self._tracking_pipeline = MultiClassTrackingPipeline(config)
                self._reid_extractor = ReIDExtractor(
                    config.reid, config.model.device, backend="torch"
                )
                if config.face_identity.enabled:
                    self._face_backend = OnnxFaceBackend(config.face_identity)
                self._vehicle_reid_extractor = VehicleReIDExtractor(config.vehicle_reid)
            else:
                from src.ascend_multiclass_tracking import AscendMultiClassTrackingPipeline
                from src.ascend_vehicle_reid import AscendVehicleReIDExtractor

                self._ascend_runtime = AscendRuntime(config.ascend.device_id)
                self._tracking_pipeline = AscendMultiClassTrackingPipeline(
                    config, self._ascend_runtime
                )
                self._reid_extractor = ReIDExtractor(
                    config.reid,
                    config.model.device,
                    backend=config.inference.backend,
                    ascend_config=config.ascend,
                    ascend_runtime=self._ascend_runtime,
                )
                if config.face_identity.enabled:
                    from src.ascend_face import AscendFaceBackend

                    self._face_backend = AscendFaceBackend(
                        config.face_identity,
                        config.ascend.face_detector_model,
                        config.ascend.face_recognizer_model,
                        self._ascend_runtime,
                    )
                self._vehicle_reid_extractor = AscendVehicleReIDExtractor(
                    config.vehicle_reid,
                    config.ascend.vehicle_reid_model,
                    config.ascend.vehicle_reid_dynamic_batches,
                    self._ascend_runtime,
                )

            from src.vehicle_database import VehicleGalleryRepository

            self._vehicle_class_ids = tuple(config.multiclass_tracking.vehicle_class_ids)
            vehicle_manager = TargetManager()
            vehicle_repository = VehicleGalleryRepository(config.vehicle_database.path)
            vehicle_repository.initialize()
            vehicle_gallery = VehicleTargetGallery()
            vehicle_service = VehicleGalleryPersistenceService(
                vehicle_gallery,
                vehicle_repository,
                enrichment_config=config.vehicle_gallery_enrichment,
            )
            vehicle_service.load()
            self._vehicle_manager = vehicle_manager
            self._vehicle_repository = vehicle_repository
            self._vehicle_gallery = vehicle_gallery
            self._vehicle_service = vehicle_service
            plate_provider = None
            plate_ocr_worker = None
            if config.vehicle_plate.enabled:
                plate_provider = create_plate_provider(config.vehicle_plate.provider)
                plate_ocr_worker = VehiclePlateOCRWorker(plate_provider)
                plate_ocr_worker.start()
                self._vehicle_plate_ocr_worker = plate_ocr_worker
            self._vehicle_plate = VehiclePlateCoordinator(
                config.vehicle_plate,
                plate_provider,
                vehicle_class_ids=self._vehicle_class_ids,
                ocr_worker=plate_ocr_worker,
            )
        except Exception:
            self._close_runtime()
            raise

        self._person_recovery = TargetRecoveryCoordinator(
            target_manager=person_manager,
            reid_extractor=self._reid_extractor,
            reid_config=config.reid,
            recovery_config=config.reid_recovery,
            embedding_cache=self._person_cache,
            quality_config=config.reid_quality,
            person_class_id=config.model.person_class_id,
        )
        self._person_recognition = GalleryRecognitionCoordinator(
            target_manager=person_manager,
            gallery=person_gallery,
            reid_extractor=self._reid_extractor,
            reid_config=config.reid,
            recognition_config=config.gallery_recognition,
            recovery_config=config.reid_recovery,
            person_class_id=config.model.person_class_id,
            embedding_cache=self._person_cache,
            quality_config=config.reid_quality,
            identity_enabled_filter=lambda person: bool(
                getattr(person, "recognition_enabled", True)
                and getattr(person, "has_body_features", True)
            ),
        )
        self._person_guard = ActiveIdentityGuard(
            target_manager=person_manager,
            reid_extractor=self._reid_extractor,
            reid_config=config.reid,
            recovery_config=config.reid_recovery,
            quality_config=config.reid_quality,
            guard_config=config.active_identity_guard,
            embedding_cache=self._person_cache,
            person_class_id=config.model.person_class_id,
        )
        if self._face_backend is not None:
            self._person_face_recovery = PersonFaceRecoveryCoordinator(
                target_manager=person_manager,
                gallery=person_gallery,
                face_cache=self._face_cache,
                config=config.face_identity,
                person_class_id=config.model.person_class_id,
            )
            self._person_face_recognition = PersonFaceRecognitionCoordinator(
                target_manager=person_manager,
                gallery=person_gallery,
                face_cache=self._face_cache,
                face_config=config.face_identity,
                body_extractor=self._reid_extractor,
                body_config=config.reid,
                person_class_id=config.model.person_class_id,
                body_quality_config=config.reid_quality,
                recognition_config=config.gallery_recognition,
            )
        self._vehicle_recovery = VehicleRecoveryCoordinator(
            target_manager=self._vehicle_manager,
            reid_extractor=self._vehicle_reid_extractor,
            reid_config=config.vehicle_reid,
            recovery_config=config.vehicle_recovery,
            quality_config=config.vehicle_reid_quality,
            vehicle_class_ids=self._vehicle_class_ids,
            embedding_cache=self._vehicle_cache,
            plate_coordinator=self._vehicle_plate,
        )
        self._vehicle_recognition = VehicleGalleryRecognitionCoordinator(
            target_manager=self._vehicle_manager,
            gallery=self._vehicle_gallery,
            reid_extractor=self._vehicle_reid_extractor,
            reid_config=config.vehicle_reid,
            recognition_config=config.vehicle_gallery_recognition,
            recovery_config=config.vehicle_recovery,
            quality_config=config.vehicle_reid_quality,
            vehicle_class_ids=self._vehicle_class_ids,
            embedding_cache=self._vehicle_cache,
            plate_coordinator=self._vehicle_plate,
        )

    @pyqtSlot()
    def process_next_frame(self) -> None:
        if self._closing or self._paused or self._source is None:
            return
        frame_started = perf_counter()
        try:
            frame = self._source.read()
        except RuntimeError:
            if not self._source_is_camera():
                raise
            self._handle_camera_read_failure()
            return
        if frame is None:
            if self._source_is_camera():
                self._handle_camera_read_failure()
                return
            LOGGER.info(
                "SOURCE_END type=%s source=%s status=%s",
                self._source_kind(),
                self._source.source_label,
                self._source_read_status(),
            )
            self.request_shutdown()
            return
        self._source_failure_status_sent = False
        self._next_source_reconnect_at = 0.0
        # Submit the untouched source frame before any detection, ReID, or
        # rendering work.  The recorder copies it into its bounded queue.
        if self._replay_recorder is not None:
            self._replay_recorder.submit(frame)
        self._frame_index += 1
        self._current_frame = frame.copy()
        result = self._tracking_pipeline.process(frame)
        self._person_tracks = tuple(result.person_tracks)
        self._vehicle_tracks = tuple(result.vehicle_tracks)

        # Face cache lifetime is a per-frame concern, not a side effect of
        # whether this frame happened to receive a Face inference task.
        self._face_cache.begin_frame(self._person_tracks, self._frame_index)

        face_track_ids = self._face_priority_track_ids()
        if self._face_backend is not None and face_track_ids:
            self._face_cache.update_one(
                frame,
                self._person_tracks,
                self._frame_index,
                self._face_backend,
                self.config.face_identity,
                priority_track_ids=face_track_ids,
                active_enrichment_track_ids=self._face_active_enrichment_track_ids(),
                maintain_lifecycle=False,
            )

        guard_result = self._person_guard.process_frame(
            frame, self._person_tracks, self._frame_index
        )
        self._person_manager.update_visibility(
            self._person_tracks,
            lost_grace_frames=self.config.reid_recovery.lost_grace_frames,
            frame_index=self._frame_index,
        )
        face_recovered_people = []
        if self._person_face_recovery is not None:
            face_recovered_people = self._person_face_recovery.process_frame(
                self._person_tracks,
                self._frame_index,
                visibility_already_updated=True,
            )
        recovered_people = self._person_recovery.process_frame(
            frame,
            self._person_tracks,
            self._frame_index,
            reference_update_blocked_target_ids=guard_result.blocked_reference_update_target_ids,
            visibility_already_updated=True,
        )
        recovered_vehicles = self._vehicle_recovery.process_frame(
            frame, self._vehicle_tracks, self._frame_index
        )
        for match in recovered_vehicles:
            if self._vehicle_plate is not None:
                self._vehicle_plate.bind_target_to_track(
                    match.target_id, match.candidate.track.track_id
                )

        self._log_recovery_events(
            "person", recovered_people, self._person_gallery, self._person_manager
        )
        self._log_recovery_events(
            "person", face_recovered_people, self._person_gallery, self._person_manager
        )
        self._log_recovery_events(
            "vehicle", recovered_vehicles, self._vehicle_gallery, self._vehicle_manager
        )

        # Recovery runs before plate scheduling so a recovered target's stable
        # plate is transferred to the new Track ID before OCR candidates are
        # selected.  This avoids re-running OCR merely because a Track ID
        # changed during a legitimate recovery.
        plate_confirmations: tuple[PlateConfirmation, ...] = ()
        if self._vehicle_plate is not None:
            plate_confirmations = self._vehicle_plate.process_frame(
                frame, self._vehicle_tracks, self._frame_index
            )
            self._sync_vehicle_plate_confirmations(plate_confirmations)
            self._finalize_external_vehicle_imports()

        self._person_service.update_runtime_state(
            self._person_manager.targets.values(), self._frame_index
        )
        # Both Face and Body persistent enrichment must see the post-Recovery
        # state for this frame.  In particular, a same-frame recovery must
        # start its cooldown before either enrichment path is attempted.
        self._enrich_active_person_faces()
        self._person_service.enrich_reference_updates(
            self._person_recovery.drain_reference_updates()
        )
        self._vehicle_service.update_runtime_state(
            self._vehicle_manager.targets.values(), self._frame_index
        )
        self._vehicle_service.enrich_reference_updates(
            self._vehicle_recovery.drain_reference_updates()
        )
        face_recognized_people = []
        if self._person_face_recognition is not None:
            face_recognized_people = self._person_face_recognition.process_frame(
                frame,
                self._person_tracks,
                self._frame_index,
            )
            for match in face_recognized_people:
                person = self._person_gallery.get(match.person_id)
                if person is not None and not person.has_body_features:
                    self._person_service.bootstrap_body_features(
                        match.person_id, match.body_embedding
                    )
        face_protected_track_ids = {
            match.candidate.track_id for match in face_recognized_people
        }
        if self._person_face_recognition is not None:
            face_protected_track_ids |= set(
                self._person_face_recognition.protected_track_ids
            )
        recognized_people = self._person_recognition.process_frame(
            frame,
            self._person_tracks,
            self._frame_index,
            protected_track_ids=(
                set(self._person_recovery.last_recovered_track_ids)
                | set(getattr(self._person_face_recovery, "last_recovered_track_ids", ()))
                | face_protected_track_ids
            ),
        )
        recognized = self._vehicle_recognition.process_frame(
            frame,
            self._vehicle_tracks,
            self._frame_index,
            protected_track_ids=self._vehicle_recovery.last_recovered_track_ids,
        )
        for match in recognized:
            target = self._vehicle_manager.target_for_track(match.candidate.track.track_id)
            if target is not None:
                self._vehicle_service.mark_auto_recognized(target.target_id)
                if self._vehicle_plate is not None:
                    vehicle = self._vehicle_gallery.get(match.person_id)
                    if vehicle is not None:
                        self._vehicle_plate.set_target_plate(
                            target.target_id, vehicle.plate_number
                        )
                        self._vehicle_plate.bind_target_to_track(
                            target.target_id, match.candidate.track.track_id
                        )

        self._log_recognition_events(
            "person", recognized_people, self._person_gallery, self._person_manager
        )
        self._log_recognition_events(
            "person", face_recognized_people, self._person_gallery, self._person_manager
        )
        self._log_recognition_events(
            "vehicle", recognized, self._vehicle_gallery, self._vehicle_manager
        )
        self._sync_active_vehicle_plates()

        # Recovery and recognition get the current frame first.  TTL cleanup
        # is deliberately last in the business pipeline so a LOST target can
        # still be recovered on the same frame that reaches its retention
        # deadline.
        self._expire_lost_session_targets()

        annotated = self._render(frame)
        elapsed = perf_counter() - frame_started
        self._frame_times.append(elapsed)
        self._last_fps = 1.0 / (sum(self._frame_times) / len(self._frame_times)) if self._frame_times else 0.0
        self._last_annotated = annotated
        # The live pipeline continues during editing, but the GUI keeps the
        # frozen frame used by the ROI session instead of replacing it with
        # live frames.
        if not self._editing:
            self.frame_ready.emit(self._runtime_frame(annotated))
        self._maybe_log_face_stats()

    def _maybe_log_face_stats(self) -> None:
        diagnostics = getattr(self.config, "diagnostics", None)
        if diagnostics is None or not diagnostics.enabled:
            return
        interval = max(1, int(diagnostics.log_interval_frames))
        if self._frame_index <= 0 or self._frame_index % interval != 0:
            return
        if self._last_face_stats_log_frame == self._frame_index:
            return
        self._last_face_stats_log_frame = self._frame_index
        stats = self._face_cache.stats()
        LOGGER.info(
            "PERSON_FACE_STATS frame=%d fps=%.3f detector_calls=%d "
            "recognizer_calls=%d detector_ms=%.2f recognizer_ms=%.2f "
            "total_inference_ms=%.2f cache_hits=%d cache_misses=%d",
            self._frame_index,
            self._last_fps,
            stats["face_detector_calls"],
            stats["face_recognizer_calls"],
            stats["face_detector_ms"],
            stats["face_recognizer_ms"],
            stats["face_inference_ms"],
            stats["face_cache_hits"],
            stats["face_cache_misses"],
        )

    def _face_priority_track_ids(self) -> tuple[int, ...]:
        """Return only Person tracks that currently need Face evidence."""

        if (
            self._face_backend is None
            or self._person_gallery is None
            or self._person_manager is None
        ):
            return ()
        ids: list[int] = []
        has_face_recovery_target = False
        for target in self._person_manager.lost_targets():
            person = self._person_gallery.person_for_session_target(target.target_id)
            if person is not None and person.has_face_features:
                has_face_recovery_target = True
        if has_face_recovery_target:
            ids.extend(
                track.track_id
                for track in self._person_manager.recovery_candidates(self._person_tracks)
                if track.class_id == self.config.model.person_class_id
            )
        if self._person_face_recognition is not None:
            ids.extend(
                self._person_face_recognition.eligible_track_ids(
                    self._person_tracks, self._frame_index
                )
            )
        ids.extend(self._face_active_enrichment_track_ids())
        return tuple(dict.fromkeys(ids))

    def _face_active_enrichment_track_ids(self) -> tuple[int, ...]:
        if self._person_manager is None or self._person_gallery is None or self._person_service is None:
            return ()
        ids: list[int] = []
        visible = {track.track_id for track in self._person_tracks}
        for target in self._person_manager.active_targets():
            track_id = target.current_track_id
            if track_id is None or track_id not in visible:
                continue
            if not self._person_service.is_explicitly_enrolled(target.target_id):
                continue
            person = self._person_gallery.person_for_session_target(target.target_id)
            if person is not None:
                ids.append(track_id)
        return tuple(dict.fromkeys(ids))

    def _enrich_active_person_faces(self) -> None:
        if self._person_face_backend_unavailable():
            return
        for target in self._person_manager.active_targets():
            if target.current_track_id is None:
                continue
            person = self._person_gallery.person_for_session_target(target.target_id)
            if person is None:
                continue
            if not self._person_service.is_explicitly_enrolled(target.target_id):
                continue
            observation = self._face_cache.observation(
                target.current_track_id,
                self._frame_index,
                self.config.face_identity.cache_max_age_frames,
            )
            if observation is None:
                continue
            observation_frame = (
                self._frame_index
                if observation.frame_index is None
                else int(observation.frame_index)
            )
            enrichment_key = (person.person_id, target.target_id)
            if self._face_enrichment_observation_frames.get(enrichment_key) == observation_frame:
                continue
            if not self._person_service.face_enrichment_allowed(target.target_id):
                continue
            self._person_service.enrich_face_reference(
                person.person_id, observation.embedding
            )
            self._face_enrichment_observation_frames[enrichment_key] = observation_frame

    def _person_face_backend_unavailable(self) -> bool:
        return (
            self._face_backend is None
            or self._person_manager is None
            or self._person_gallery is None
            or self._person_service is None
        )

    def _log_recovery_events(self, domain, matches, gallery, manager) -> None:
        if gallery is None:
            return
        for match in matches:
            target = manager.targets.get(match.target_id)
            if target is None:
                continue
            identity = (
                gallery.person_for_session_target(match.target_id)
                if domain == "person"
                else gallery.vehicle_for_session_target(match.target_id)
            )
            if identity is None:
                continue
            identity_id = identity.person_id if domain == "person" else identity.vehicle_id
            display_id = (
                format_person_id(identity_id)
                if domain == "person"
                else format_vehicle_id(identity_id)
            )
            if self._recognition_log is not None:
                self._write_recognition_event(
                    domain=domain,
                    identity_id=identity_id,
                    display_id=display_id,
                    event_type="recovery",
                    similarity=float(match.similarity),
                    track_id=int(match.candidate.track.track_id),
                )
            self._publish_activity_event(
                domain=domain,
                identity_id=identity_id,
                display_id=display_id,
                event_type="recovery",
                requires_attention=True,
            )

    def _log_recognition_events(self, domain, matches, gallery, manager) -> None:
        if gallery is None:
            return
        for match in matches:
            candidate = match.candidate
            track_id = int(
                candidate.track_id
                if isinstance(candidate, Track)
                else candidate.track.track_id
            )
            target = manager.target_for_track(track_id)
            if target is None:
                continue
            identity_id = int(match.identity_id)
            identity = gallery.get(identity_id)
            if identity is None:
                continue
            display_id = (
                format_person_id(identity_id)
                if domain == "person"
                else format_vehicle_id(identity_id)
            )
            if self._recognition_log is not None:
                self._write_recognition_event(
                    domain=domain,
                    identity_id=identity_id,
                    display_id=display_id,
                    event_type="recognition",
                    similarity=float(match.similarity),
                    track_id=track_id,
                )
            self._publish_activity_event(
                domain=domain,
                identity_id=identity_id,
                display_id=display_id,
                event_type="recognition",
                requires_attention=True,
            )

    def _publish_activity_event(
        self,
        *,
        domain: str,
        identity_id: int,
        display_id: str,
        event_type: str,
        plate_number: str | None = None,
        requires_attention: bool = False,
    ) -> None:
        repository = (
            self._person_repository
            if domain == "person"
            else self._vehicle_repository
        )
        snapshot = None
        if repository is not None:
            try:
                snapshot = repository.load_snapshot(int(identity_id))
            except Exception:
                LOGGER.exception(
                    "ACTIVITY_SNAPSHOT_LOAD_FAILED domain=%s identity_id=%d",
                    domain,
                    identity_id,
                )
        if domain == "vehicle" and plate_number is None and self._vehicle_gallery is not None:
            vehicle = self._vehicle_gallery.get(int(identity_id))
            plate_number = None if vehicle is None else vehicle.plate_number
        self._activity_sequence += 1
        self.activity_event_ready.emit(
            ActivityEventDTO(
                sequence_id=self._activity_sequence,
                event_time=current_local_timestamp(),
                domain=domain,
                identity_id=int(identity_id),
                display_id=display_id,
                event_type=event_type,
                snapshot_jpeg=snapshot,
                plate_number=plate_number,
                requires_attention=bool(requires_attention),
            )
        )

    def _write_recognition_event(
        self,
        *,
        domain: str,
        identity_id: int,
        display_id: str,
        event_type: str,
        similarity: float,
        track_id: int,
    ) -> None:
        if self._recognition_log is None:
            return
        plate_number = None
        if domain == "vehicle" and self._vehicle_plate is not None:
            plate_number = self._vehicle_plate.track_plate(track_id)
        try:
            self._recognition_log.record_event(
                event_time=current_local_timestamp(),
                domain=domain,
                identity_id=identity_id,
                display_id=display_id,
                event_type=event_type,
                similarity=similarity,
                track_id=track_id,
                frame_index=self._frame_index,
                source_label=(
                    self._source.source_label if self._source is not None else None
                ),
                plate_number=plate_number,
            )
            self.appearance_log_changed.emit()
        except Exception:
            LOGGER.exception(
                "RECOGNITION_LOG_WRITE_FAILED domain=%s identity_id=%d "
                "event_type=%s frame=%d",
                domain,
                identity_id,
                event_type,
                self._frame_index,
            )

    @pyqtSlot()
    def refresh_appearance_log(self) -> None:
        """Read the append-only event history and publish Qt DTOs."""

        if self._recognition_log is None:
            self.appearance_log_rows_ready.emit(())
            self.status_message.emit("\u51fa\u73b0\u8bb0\u5f55\u8bfb\u53d6\u5931\u8d25")
            return
        try:
            events = self._recognition_log.load_all()
            rows = tuple(
                AppearanceLogRecordDTO(
                    event_id=event.event_id,
                    event_time=event.event_time,
                    domain=event.domain,
                    identity_id=event.identity_id,
                    display_id=event.display_id,
                    event_type=event.event_type,
                    similarity=event.similarity,
                    track_id=event.track_id,
                    frame_index=event.frame_index,
                    source_label=event.source_label,
                    plate_number=event.plate_number,
                )
                for event in events
            )
        except Exception:
            LOGGER.exception("APPEARANCE_LOG_READ_FAILED")
            self.appearance_log_rows_ready.emit(())
            self.status_message.emit("\u51fa\u73b0\u8bb0\u5f55\u8bfb\u53d6\u5931\u8d25")
            return
        self.appearance_log_rows_ready.emit(rows)

    @pyqtSlot(str)
    def export_appearance_log(self, file_path: str) -> None:
        if self._recognition_log is None:
            self.status_message.emit("出现记录导出失败：数据库不可用")
            return
        try:
            events = self._recognition_log.load_all()
            output = Path(file_path)
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("w", encoding="utf-8-sig", newline="") as stream:
                stream.write("目标出现记录\n")
                stream.write(f"导出时间：{current_local_timestamp()}\n")
                stream.write(f"记录数量：{len(events)}\n\n")
                stream.write("时间\t类别\t目标ID\t事件\t车牌号\t相似度\t来源\n")
                for event in events:
                    domain = "人员" if event.domain == "person" else "车辆"
                    event_type = {
                        "recognition": "识别",
                        "recovery": "恢复",
                    }.get(event.event_type, event.event_type)
                    plate = "—" if event.domain == "person" else (event.plate_number or "NULL")
                    similarity = "—" if event.similarity is None else f"{event.similarity:.4f}"
                    stream.write(
                        "\t".join(
                            (
                                event.event_time,
                                domain,
                                event.display_id,
                                event_type,
                                plate,
                                similarity,
                                event.source_label or "—",
                            )
                        )
                        + "\n"
                    )
            self.status_message.emit(f"出现记录已导出：{output}")
        except Exception as exc:
            LOGGER.exception("APPEARANCE_LOG_EXPORT_FAILED path=%s", file_path)
            self.status_message.emit(f"出现记录导出失败：{exc}")

    def _sync_vehicle_plate_confirmations(
        self, confirmations: tuple[PlateConfirmation, ...]
    ) -> None:
        if self._vehicle_plate is None or self._vehicle_manager is None:
            return
        for confirmation in confirmations:
            target = self._vehicle_manager.target_for_track(confirmation.track_id)
            if target is None:
                continue
            self._vehicle_plate.bind_target_to_track(
                target.target_id, confirmation.track_id
            )
            self._sync_gallery_plate_for_target(target.target_id, confirmation.plate_number)

    def _sync_active_vehicle_plates(self) -> None:
        if self._vehicle_plate is None or self._vehicle_manager is None:
            return
        for target in self._vehicle_manager.targets.values():
            if target.current_track_id is None:
                continue
            plate = self._vehicle_plate.bind_target_to_track(
                target.target_id, target.current_track_id
            )
            if plate is not None:
                self._sync_gallery_plate_for_target(target.target_id, plate)

    def _sync_gallery_plate_for_target(
        self, target_id: int, plate_number: str | None
    ) -> None:
        if (
            self._vehicle_service is None
            or self._vehicle_gallery is None
            or plate_number is None
        ):
            return
        vehicle = self._vehicle_gallery.vehicle_for_session_target(target_id)
        if vehicle is None:
            return
        if vehicle.plate_number is not None:
            return
        updated = self._vehicle_service.update_vehicle_plate(
            vehicle.vehicle_id, plate_number
        )
        LOGGER.info(
            "VEHICLE_GALLERY_PLATE_UPDATED vehicle_id=%d plate=%s",
            updated.vehicle_id,
            updated.plate_number,
        )
        self._publish_gallery_rows()

    def _expire_lost_session_targets(self) -> None:
        """Remove expired LOST targets and clear all runtime-only state."""

        retention_seconds = self.config.session_target.lost_retention_seconds
        if retention_seconds <= 0.0:
            return

        domains = (
            (
                "person",
                self._person_manager,
                self._person_service,
                self._person_recovery,
                self._person_recognition,
            ),
            (
                "vehicle",
                self._vehicle_manager,
                self._vehicle_service,
                self._vehicle_recovery,
                self._vehicle_recognition,
            ),
        )
        for domain, manager, service, recovery, recognition in domains:
            if manager is None or service is None or recovery is None or recognition is None:
                continue
            expired = manager.expire_lost_targets(retention_seconds)
            if not expired:
                continue

            target_ids = tuple(target.target_id for target in expired)
            old_track_ids = tuple(
                target.last_track_id
                for target in expired
                if target.last_track_id is not None
            )
            for target_id in target_ids:
                # This detaches only the process-local Gallery association;
                # Gallery identities and SQLite records remain intact.
                service.detach_session_target(target_id)
                if domain == "vehicle" and self._vehicle_plate is not None:
                    self._vehicle_plate.forget_target(target_id)
            recovery.forget_targets(target_ids)
            recognition.forget_tracks(old_track_ids)
            recognition.notify_gallery_changed()
            if domain == "person":
                if self._person_face_recovery is not None:
                    self._person_face_recovery.forget_targets(target_ids)
                if self._person_face_recognition is not None:
                    self._person_face_recognition.forget_tracks(old_track_ids)
                self._face_cache.forget(old_track_ids)
                for key in tuple(self._face_enrichment_observation_frames):
                    if key[1] in target_ids:
                        self._face_enrichment_observation_frames.pop(key, None)
            for target in expired:
                LOGGER.info(
                    "SESSION_TARGET_EXPIRED domain=%s target_id=%d "
                    "last_track_id=%s retention_seconds=%.3f",
                    domain,
                    target.target_id,
                    target.last_track_id,
                    retention_seconds,
                )

    def _source_is_camera(self) -> bool:
        return bool(getattr(self._source, "is_camera", False))

    def _start_replay_recorder(self) -> None:
        if self._source is None or not self._source_is_camera():
            LOGGER.info(
                "REPLAY_SKIPPED reason=non_camera_source source=%s",
                getattr(self._source, "source_label", None),
            )
            return
        replay_config = getattr(self.config, "replay", None)
        if replay_config is None or not replay_config.enabled:
            LOGGER.info("REPLAY_SKIPPED reason=disabled")
            return
        try:
            recorder = RollingReplayRecorder(
                replay_config.directory,
                segment_minutes=replay_config.segment_minutes,
                retention_segments=replay_config.retention_segments,
                codec=replay_config.codec,
                fallback_fps=replay_config.fallback_fps,
                queue_size=replay_config.queue_size,
            )
            if recorder.start(getattr(self._source, "nominal_fps", None)):
                self._replay_recorder = recorder
            else:
                LOGGER.warning("REPLAY_DISABLED reason=start_failed")
        except Exception:
            LOGGER.exception("REPLAY_START_FAILED")
            self._replay_recorder = None

    def _source_kind(self) -> str:
        return str(getattr(self._source, "source_kind", "unknown"))

    def _source_read_status(self) -> str:
        return str(
            getattr(self._source, "read_status", SourceReadStatus.TEMPORARY_FAILURE)
        )

    def _handle_camera_read_failure(self) -> None:
        """Keep the worker alive and retry a failed USB-camera read."""

        failures = int(getattr(self._source, "consecutive_read_failures", 0))
        if not self._source_failure_status_sent:
            LOGGER.warning(
                "CAMERA_READ_WAIT source=%s failures=%d status=%s",
                self._source.source_label,
                failures,
                self._source_read_status(),
            )
            self.status_message.emit("摄像头读取失败，等待恢复")
            self._source_failure_status_sent = True

        now = monotonic()
        if now < self._next_source_reconnect_at:
            return
        self._next_source_reconnect_at = now + 1.0
        reconnect = getattr(self._source, "reconnect", None)
        if not callable(reconnect):
            return
        if reconnect():
            LOGGER.info("CAMERA_RECOVERY_WAIT source=%s", self._source.source_label)
            self.status_message.emit("摄像头已重新连接，等待新画面")

    def _render(
        self,
        frame: np.ndarray,
        *,
        person_tracks: tuple[Track, ...] | None = None,
        vehicle_tracks: tuple[Track, ...] | None = None,
        person_target_manager: object | None = None,
        vehicle_target_manager: object | None = None,
        person_gallery_labels_by_track: dict[int, str] | None = None,
        vehicle_gallery_labels_by_target: dict[int, str] | None = None,
    ) -> np.ndarray:
        render_person_tracks = (
            self._person_tracks if person_tracks is None else person_tracks
        )
        render_vehicle_tracks = (
            self._vehicle_tracks if vehicle_tracks is None else vehicle_tracks
        )
        render_person_manager = (
            self._person_manager
            if person_target_manager is None
            else person_target_manager
        )
        render_vehicle_manager = (
            self._vehicle_manager
            if vehicle_target_manager is None
            else vehicle_target_manager
        )
        if person_gallery_labels_by_track is None:
            person_labels = {}
            for target in self._person_manager.active_targets():
                if target.current_track_id is None:
                    continue
                person = self._person_gallery.person_for_session_target(
                    target.target_id
                )
                if person is not None:
                    person_labels[target.current_track_id] = format_person_id(
                        person.person_id
                    )
        else:
            person_labels = dict(person_gallery_labels_by_track)
        if vehicle_gallery_labels_by_target is None:
            vehicle_labels = {}
            for target in self._vehicle_manager.active_targets():
                if target.current_track_id is None:
                    continue
                vehicle = self._vehicle_gallery.vehicle_for_session_target(
                    target.target_id
                )
                if vehicle is not None:
                    vehicle_labels[target.target_id] = format_vehicle_id(
                        vehicle.vehicle_id
                    )
        else:
            vehicle_labels = dict(vehicle_gallery_labels_by_target)
        return draw_multiclass_tracks(
            frame,
            render_person_tracks,
            render_vehicle_tracks,
            render_person_manager,
            render_vehicle_manager,
            class_name=self._tracking_pipeline.class_name,
            show_class_name=self.config.ui.show_class_name,
            show_track_id=self.config.tracking.show_track_id,
            show_confidence=self.config.ui.show_confidence,
            show_unselected_tracks=self.config.ui.show_unselected_tracks,
            person_gallery_labels_by_track=person_labels,
            vehicle_gallery_labels_by_target=vehicle_labels,
        )

    def _runtime_frame(self, annotated: np.ndarray) -> RuntimeFrame:
        active_people = len(self._person_manager.active_targets())
        active_vehicles = len(self._vehicle_manager.active_targets())
        return RuntimeFrame(
            frame_index=self._frame_index,
            annotated_bgr=annotated.copy(),
            source_width=int(annotated.shape[1]),
            source_height=int(annotated.shape[0]),
            person_tracks=self._person_tracks,
            vehicle_tracks=self._vehicle_tracks,
            person_active_count=active_people,
            person_lost_count=len(self._person_manager.lost_targets()),
            vehicle_active_count=active_vehicles,
            vehicle_lost_count=len(self._vehicle_manager.lost_targets()),
            person_gallery_count=len(self._person_gallery.all_people()),
            vehicle_gallery_count=len(self._vehicle_gallery.all_vehicles()),
            fps=self._last_fps,
            source_label=self._source.source_label,
            backend=self.config.inference.backend.upper(),
        )

    @pyqtSlot(str)
    def start_edit(self, mode: str) -> None:
        if self._current_frame is None or self._editing:
            self.selection_failed.emit("当前没有可编辑的冻结画面")
            return
        if mode not in {"select", "remove"}:
            self.selection_failed.emit("不支持的编辑模式")
            return
        self._editing = True
        self._edit_mode = mode
        self._frozen_frame = self._current_frame.copy()
        self._frozen_frame_index = self._frame_index
        self._frozen_person_view = _FrozenTargetView()
        self._frozen_vehicle_view = _FrozenTargetView()
        self._frozen_person_gallery_labels_by_track = {}
        self._frozen_vehicle_gallery_labels_by_target = {}
        visible = (*self._person_tracks, *self._vehicle_tracks)
        if mode == "remove":
            visible = tuple(
                track
                for track in visible
                if (
                    self._person_manager.target_for_track(track.track_id)
                    if track.class_id == self.config.model.person_class_id
                    else self._vehicle_manager.target_for_track(track.track_id)
                )
                is not None
            )
        self._frozen_tracks = tuple(visible)
        for frozen_track in self._frozen_tracks:
            if frozen_track.class_id == self.config.model.person_class_id:
                target = self._person_manager.target_for_track(frozen_track.track_id)
                if target is not None:
                    self._frozen_person_view.bind(frozen_track.track_id, target)
                    person = self._person_gallery.person_for_session_target(
                        target.target_id
                    )
                    if person is not None:
                        self._frozen_person_gallery_labels_by_track[
                            frozen_track.track_id
                        ] = format_person_id(person.person_id)
            elif frozen_track.class_id in self._vehicle_class_ids:
                target = self._vehicle_manager.target_for_track(frozen_track.track_id)
                if target is not None:
                    self._frozen_vehicle_view.bind(frozen_track.track_id, target)
                    vehicle = self._vehicle_gallery.vehicle_for_session_target(
                        target.target_id
                    )
                    if vehicle is not None:
                        self._frozen_vehicle_gallery_labels_by_target[
                            target.target_id
                        ] = format_vehicle_id(vehicle.vehicle_id)
        self.status_message.emit("\u6846\u9009\u6a21\u5f0f" if mode == "select" else "\u64a4\u9500\u6a21\u5f0f")
        self.edit_started.emit(mode)
        self._emit_frozen_frame()

    @pyqtSlot()
    def finish_edit(self) -> None:
        self._editing = False
        self._edit_mode = None
        self._frozen_frame = None
        self._frozen_frame_index = None
        self._frozen_tracks = ()
        self._frozen_person_view.clear()
        self._frozen_vehicle_view.clear()
        self._frozen_person_gallery_labels_by_track.clear()
        self._frozen_vehicle_gallery_labels_by_target.clear()
        self._pending_selection = None
        self.status_message.emit("\u8fd0\u884c\u4e2d")
        self.edit_finished.emit()

    @pyqtSlot()
    def cancel_edit(self) -> None:
        self.finish_edit()

    @pyqtSlot(object)
    def submit_roi(self, roi) -> None:
        if not self._editing or self._frozen_frame is None:
            return
        try:
            roi_xywh = roi_xyxy_to_xywh(roi)
        except ValueError:
            self.selection_failed.emit("\u672a\u5339\u914d\u5230\u76ee\u6807\uff0c\u8bf7\u91cd\u65b0\u6846\u9009")
            return
        track = find_track_by_roi(roi_xywh, self._frozen_tracks, min_iou=self.config.selection.min_iou)
        if track is None:
            self.selection_failed.emit("\u672a\u5339\u914d\u5230\u76ee\u6807\uff0c\u8bf7\u91cd\u65b0\u6846\u9009")
            return
        is_person = track.class_id == self.config.model.person_class_id
        is_vehicle = track.class_id in self._vehicle_class_ids
        if not is_person and not is_vehicle:
            self.selection_failed.emit("目标类别不支持")
            return
        manager = self._person_manager if is_person else self._vehicle_manager
        if self._edit_mode == "remove":
            frozen_view = self._frozen_person_view if is_person else self._frozen_vehicle_view
            target = frozen_view.target_for_track(track.track_id)
            if target is None:
                self.selection_failed.emit("只能撤销当前SessionTarget")
                return
            if is_person:
                self._person_gallery.detach_session_target(target.target_id)
                self._person_recognition.notify_gallery_changed()
            else:
                self._vehicle_service.detach_session_target(target.target_id)
                self._vehicle_recognition.notify_gallery_changed()
                if self._vehicle_plate is not None:
                    self._vehicle_plate.forget_target(target.target_id)
            manager.remove_by_target_id(target.target_id)
            if is_person:
                self._frozen_person_view.unbind(track.track_id)
                self._frozen_person_gallery_labels_by_track.pop(track.track_id, None)
            else:
                self._frozen_vehicle_view.unbind(track.track_id)
                self._frozen_vehicle_gallery_labels_by_target.pop(target.target_id, None)
            self.status_message.emit("目标已撤销")
            self._emit_frozen_frame()
            return

        recovery = self._person_recovery if is_person else self._vehicle_recovery
        domain_tracks = tuple(
            frozen_track
            for frozen_track in self._frozen_tracks
            if (
                frozen_track.class_id == self.config.model.person_class_id
                if is_person
                else frozen_track.class_id in self._vehicle_class_ids
            )
        )
        target = recovery.select_from_track(
            self._frozen_frame, track, self._frame_index, tracks=domain_tracks
        )
        if target is None:
            self.selection_failed.emit("\u76ee\u6807\u8d28\u91cf\u4e0d\u8db3\uff0c\u8bf7\u91cd\u65b0\u6846\u9009")
            return
        if is_vehicle and self._vehicle_plate is not None:
            self._vehicle_plate.bind_target_to_track(target.target_id, track.track_id)
        if is_person:
            self._frozen_person_view.bind(track.track_id, target)
        else:
            self._frozen_vehicle_view.bind(track.track_id, target)
        LOGGER.info(
            "QT_TARGET_SELECTED snapshot_frame=%s created_frame=%d target_id=%d track_id=%d",
            self._frozen_frame_index,
            self._frame_index,
            target.target_id,
            track.track_id,
        )
        domain = "person" if is_person else "vehicle"
        self._pending_selection = (domain, target, track, self._frozen_frame.copy())
        self.selection_ready.emit(
            SelectionResultDTO(domain, target.target_id, track.track_id, track.bbox)
        )
        self._emit_frozen_frame()

    @pyqtSlot()
    def save_pending_selection(self) -> None:
        if self._pending_selection is None:
            return
        domain, target, track, frozen = self._pending_selection
        try:
            if domain == "person":
                face_embedding = None
                if self._face_backend is not None:
                    try:
                        face_crop = crop_person_face_roi(
                            frozen,
                            track.bbox,
                            self.config.face_identity.person_roi_top_ratio,
                        )
                        observation = self._face_backend.extract_best_from_person_crop(
                            face_crop,
                            track_id=track.track_id,
                            frame_index=self._frozen_frame_index,
                        )
                        face_embedding = None if observation is None else observation.embedding
                    except Exception:
                        LOGGER.exception("PERSON_FACE_SELECTION_EXTRACTION_FAILED track=%d", track.track_id)
                identity = self._person_service.enroll_with_snapshot(
                    target, frozen, track.bbox, face_embedding=face_embedding
                )
                display_id = format_person_id(identity.person_id)
                self._person_recognition.notify_gallery_changed()
                if self._person_face_recognition is not None:
                    self._person_face_recognition.notify_gallery_changed()
            else:
                plate = (
                    self._vehicle_plate.target_plate(target.target_id)
                    if self._vehicle_plate is not None
                    else None
                )
                identity = self._vehicle_service.enroll_with_snapshot(
                    target, frozen, track.bbox, plate_number=plate
                )
                display_id = format_vehicle_id(identity.vehicle_id)
                self._vehicle_recognition.notify_gallery_changed()
            if domain == "person":
                self._frozen_person_gallery_labels_by_track[track.track_id] = display_id
            else:
                self._frozen_vehicle_gallery_labels_by_target[target.target_id] = display_id
            self.status_message.emit(f"已保存 {display_id}")
            self._pending_selection = None
            self._publish_gallery_rows()
            self._publish_activity_event(
                domain=domain,
                identity_id=(
                    identity.person_id
                    if domain == "person"
                    else identity.vehicle_id
                ),
                display_id=display_id,
                event_type="enrollment",
                plate_number=(
                    None
                    if domain == "person"
                    else getattr(identity, "plate_number", None)
                ),
                requires_attention=False,
            )
            self._emit_frozen_frame()
        except Exception as exc:
            LOGGER.exception("QT_GALLERY_ENROLL_FAILED")
            self.selection_failed.emit(f"保存失败: {exc}")

    @pyqtSlot()
    def discard_pending_selection(self) -> None:
        if self._pending_selection is not None:
            self._pending_selection = None
            self.status_message.emit("目标已保留，未保存到数据库")
            self._emit_frozen_frame()

    @pyqtSlot(str, str)
    def import_gallery_file(self, domain: str, file_path: str) -> None:
        """Import one already-cropped image directly into a persistent Gallery."""

        if domain not in {"person", "vehicle"}:
            self.status_message.emit("导入失败：未知目标库")
            return
        try:
            path = Path(file_path)
            if not path.is_file():
                raise ValueError("图片读取失败：文件不存在")
            try:
                encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
            except OSError as exc:
                raise ValueError("图片读取失败：文件不可读") from exc
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("图片格式不支持或图片解码失败")
            if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
                raise ValueError("图片为空或不是三通道彩色图片")

            height, width = image.shape[:2]
            if domain == "person":
                if self._person_service is None:
                    raise RuntimeError("Person Gallery runtime is not initialized")
                face_observations = []
                if self._face_backend is not None:
                    face_observations = self._face_backend.extract_faces_from_external_image(image)
                    if len(face_observations) > 1:
                        raise ValueError("检测到多张人脸，请使用单人图片")
                face_embedding = (
                    None if not face_observations else face_observations[0].embedding
                )
                face_dominant = bool(
                    face_observations
                    and (face_observations[0].bbox[3] - face_observations[0].bbox[1])
                    / max(1.0, float(height))
                    >= self.config.face_identity.face_dominant_height_ratio
                )
                body_embedding = None
                body_valid = (
                    width >= self.config.reid.min_crop_width
                    and height >= self.config.reid.min_crop_height
                )
                if not face_dominant and body_valid:
                    if self._reid_extractor is None:
                        raise RuntimeError("Person ReID runtime is not initialized")
                    body_embedding = self._reid_extractor.extract(image)
                if body_embedding is None and face_embedding is None:
                    raise ValueError(
                        "图片无法生成有效身份特征：需要清晰人脸或足够大的全身图片"
                    )
                snapshot = encode_snapshot_image(image)
                identity = self._person_service.import_external_identity(
                    body_embedding,
                    snapshot,
                    face_embedding=face_embedding,
                )
                display_id = format_person_id(identity.person_id)
                if self._person_recognition is not None:
                    self._person_recognition.notify_gallery_changed()
                if self._person_face_recognition is not None:
                    self._person_face_recognition.notify_gallery_changed()
            else:
                min_width = self.config.vehicle_reid_quality.min_crop_width
                min_height = self.config.vehicle_reid_quality.min_crop_height
                if width < min_width or height < min_height:
                    raise ValueError(
                        "图片尺寸过小：车辆图片至少需要 "
                        f"{min_width}x{min_height}"
                    )
                if (
                    self._vehicle_reid_extractor is None
                    or self._vehicle_service is None
                ):
                    raise RuntimeError("Vehicle ReID runtime is not initialized")
                embedding = self._vehicle_reid_extractor.extract(image)
                snapshot = encode_snapshot_image(image)
                if (
                    self._vehicle_plate is not None
                    and self._vehicle_plate.enabled
                    and self._vehicle_plate_ocr_worker is not None
                ):
                    request_id = f"external-{self._next_external_import_id}"
                    self._next_external_import_id += 1
                    submitted = self._vehicle_plate.submit_external_task(
                        image, request_id
                    )
                    if submitted:
                        self._pending_external_vehicle_imports[request_id] = (
                            np.asarray(embedding).copy(),
                            bytes(snapshot),
                            image.copy(),
                        )
                        self.status_message.emit("正在识别车牌，完成后导入车辆库")
                        return
                    LOGGER.warning(
                        "VEHICLE_EXTERNAL_PLATE_FALLBACK_NULL request_id=%s",
                        request_id,
                    )
                identity = self._vehicle_service.import_external_identity(
                    embedding,
                    snapshot,
                    plate_number=None,
                )
                display_id = format_vehicle_id(identity.vehicle_id)
                if self._vehicle_recognition is not None:
                    self._vehicle_recognition.notify_gallery_changed()

            self._publish_gallery_rows()
            self.gallery_mutation_done.emit(f"已导入 {display_id}")
        except Exception as exc:
            LOGGER.exception(
                "QT_EXTERNAL_GALLERY_IMPORT_FAILED domain=%s path=%s",
                domain,
                file_path,
            )
            self.status_message.emit(f"导入失败：{exc}")

    def _finalize_external_vehicle_import(
        self,
        request_id: str,
        plate_number: str | None,
        error: str | None = None,
    ) -> None:
        payload = self._pending_external_vehicle_imports.pop(request_id, None)
        if payload is None:
            LOGGER.info(
                "VEHICLE_EXTERNAL_PLATE_RESULT_DROPPED request_id=%s reason=unknown_request",
                request_id,
            )
            return
        embedding, snapshot, _image = payload
        try:
            if self._vehicle_service is None:
                raise RuntimeError("Vehicle Gallery runtime is not initialized")
            identity = self._vehicle_service.import_external_identity(
                embedding,
                snapshot,
                plate_number=plate_number,
            )
            if self._vehicle_recognition is not None:
                self._vehicle_recognition.notify_gallery_changed()
            self._publish_gallery_rows()
            display_id = format_vehicle_id(identity.vehicle_id)
            self.gallery_mutation_done.emit(f"已导入 {display_id}")
            LOGGER.info(
                "VEHICLE_EXTERNAL_IMPORT_COMPLETED request_id=%s identity_id=%s plate=%s ocr_error=%s",
                request_id,
                display_id,
                plate_number,
                error or "none",
            )
        except Exception as exc:
            LOGGER.exception(
                "VEHICLE_EXTERNAL_IMPORT_FAILED request_id=%s", request_id
            )
            self.status_message.emit(f"车辆导入失败：{exc}")

    def _finalize_external_vehicle_imports(self) -> None:
        if self._vehicle_plate is None:
            return
        for result in self._vehicle_plate.drain_external_results():
            request_id = result.task.request_id
            if request_id is None:
                continue
            plate_number = None
            if result.error is None:
                payload = self._pending_external_vehicle_imports.get(request_id)
                if payload is not None:
                    try:
                        plate_number = self._vehicle_plate.best_external_plate(
                            payload[2], result.observations
                        )
                    except Exception:
                        LOGGER.exception(
                            "VEHICLE_EXTERNAL_PLATE_VALIDATION_FAILED request_id=%s",
                            request_id,
                        )
            self._finalize_external_vehicle_import(
                request_id,
                plate_number,
                result.error,
            )

    @pyqtSlot(str, int, bool)
    def set_gallery_recognition_enabled(
        self, domain: str, identity_id: int, enabled: bool
    ) -> None:
        """Persist a Gallery recognition flag without touching runtime targets."""

        try:
            if domain == "person" and self._person_service is not None:
                self._person_service.set_recognition_enabled(identity_id, enabled)
            elif domain == "vehicle" and self._vehicle_service is not None:
                self._vehicle_service.set_recognition_enabled(identity_id, enabled)
            else:
                raise ValueError(f"unknown Gallery domain: {domain}")
            if domain == "person" and self._person_recognition is not None:
                self._person_recognition.notify_gallery_changed()
            if domain == "person" and self._person_face_recognition is not None:
                self._person_face_recognition.notify_gallery_changed()
            if domain == "vehicle" and self._vehicle_recognition is not None:
                self._vehicle_recognition.notify_gallery_changed()
            self._publish_gallery_rows()
            self.gallery_mutation_done.emit(
                f"{domain} {identity_id} recognition={'on' if enabled else 'off'}"
            )
        except Exception as exc:
            LOGGER.exception(
                "GALLERY_RECOGNITION_FLAG_UPDATE_FAILED domain=%s identity_id=%d",
                domain,
                identity_id,
            )
            self._publish_gallery_rows()
            self.status_message.emit(f"更新识别开关失败：{exc}")

    @pyqtSlot()
    def clear_session(self) -> None:
        person_ids = tuple(self._person_manager.targets)
        for target_id in person_ids:
            self._person_service.detach_session_target(target_id)
        self._person_manager.clear()
        self._person_recognition.notify_gallery_changed()
        if self._person_face_recovery is not None:
            self._person_face_recovery.forget_targets(person_ids)
        if self._person_face_recognition is not None:
            self._person_face_recognition.notify_gallery_changed()
        self._face_cache.clear()
        self._face_enrichment_observation_frames.clear()
        vehicle_ids = tuple(self._vehicle_manager.targets)
        self._vehicle_service.detach_all_session_targets(vehicle_ids)
        self._vehicle_manager.clear()
        if self._vehicle_plate is not None:
            for target_id in vehicle_ids:
                self._vehicle_plate.forget_target(target_id)
        self._vehicle_recognition.notify_gallery_changed()
        self._frozen_person_view.clear()
        self._frozen_vehicle_view.clear()
        self._frozen_person_gallery_labels_by_track.clear()
        self._frozen_vehicle_gallery_labels_by_target.clear()
        self.status_message.emit("SessionTarget 已清空")
        self._emit_frozen_frame()

    @pyqtSlot(str, object, bool)
    def delete_gallery(self, domain: str, ids, batch: bool = False) -> None:
        del batch
        values = [int(ids)] if isinstance(ids, int) else [int(value) for value in ids]
        service = self._person_service if domain == "person" else self._vehicle_service
        deleted = service.remove_many(values)
        if domain == "person":
            deleted_ids = set(deleted)
            for key in tuple(self._face_enrichment_observation_frames):
                if key[0] in deleted_ids:
                    self._face_enrichment_observation_frames.pop(key, None)
            self._person_recognition.notify_gallery_changed()
            if self._person_face_recovery is not None:
                self._person_face_recovery.notify_gallery_changed()
            if self._person_face_recognition is not None:
                self._person_face_recognition.notify_gallery_changed()
        self._publish_gallery_rows()
        self.gallery_mutation_done.emit("数据库已更新")

    @pyqtSlot()
    def pause_toggle(self) -> None:
        self._paused = not self._paused
        self.status_message.emit("已暂停" if self._paused else "运行中")

    @pyqtSlot()
    def request_shutdown(self) -> None:
        if self._closing:
            return
        self._closing = True
        if self._timer is not None:
            self._timer.stop()
        # Stop replay first so all queued raw frames are flushed and the last
        # MP4 is released before the source and inference resources close.
        self._close_runtime()
        if self._source is not None:
            self._source.release()
        self.shutdown_complete.emit()

    def _close_runtime(self) -> None:
        if self._replay_recorder is not None:
            try:
                self._replay_recorder.close()
            except Exception:
                LOGGER.exception("REPLAY_CLOSE_FAILED")
            self._replay_recorder = None
        if self._vehicle_plate_ocr_worker is not None:
            self._vehicle_plate_ocr_worker.close()
            self._vehicle_plate_ocr_worker = None
        if self._ascend_runtime is not None:
            self._ascend_runtime.close()
            self._ascend_runtime = None

    def _emit_frozen_frame(self) -> None:
        if self._frozen_frame is not None:
            person_tracks = tuple(
                track
                for track in self._frozen_tracks
                if track.class_id == self.config.model.person_class_id
            )
            vehicle_tracks = tuple(
                track
                for track in self._frozen_tracks
                if track.class_id in self._vehicle_class_ids
            )
            annotated = self._render(
                self._frozen_frame,
                person_tracks=person_tracks,
                vehicle_tracks=vehicle_tracks,
                person_target_manager=self._frozen_person_view,
                vehicle_target_manager=self._frozen_vehicle_view,
                person_gallery_labels_by_track=self._frozen_person_gallery_labels_by_track,
                vehicle_gallery_labels_by_target=self._frozen_vehicle_gallery_labels_by_target,
            )
            self._last_annotated = annotated
            self.frame_ready.emit(self._runtime_frame(annotated))

    def _publish_gallery_rows(self) -> None:
        people = self._person_repository.load_snapshots()
        vehicles = self._vehicle_repository.load_snapshots()
        rows = []
        for person in self._person_gallery.all_people():
            rows.append(
                GalleryRecordDTO(
                    "person",
                    person.person_id,
                    format_person_id(person.person_id),
                    people.get(person.person_id),
                    None,
                    person.recognition_enabled,
                    person.created_at,
                )
            )
        for vehicle in self._vehicle_gallery.all_vehicles():
            rows.append(
                GalleryRecordDTO(
                    "vehicle",
                    vehicle.vehicle_id,
                    format_vehicle_id(vehicle.vehicle_id),
                    vehicles.get(vehicle.vehicle_id),
                    vehicle.plate_number,
                    vehicle.recognition_enabled,
                    vehicle.created_at,
                )
            )
        self.gallery_rows_ready.emit(tuple(rows))
