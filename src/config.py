"""Configuration loading and runtime device selection."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import torch
import yaml


@dataclass(frozen=True)
class VideoConfig:
    source: int | str


@dataclass(frozen=True)
class ModelConfig:
    yolo_weight: Path
    device: str
    person_class_id: int
    conf_threshold: float
    iou_threshold: float
    image_size: int


@dataclass(frozen=True)
class InferenceConfig:
    """Select the neural-network inference backend."""

    backend: str = "torch"


@dataclass(frozen=True)
class AscendConfig:
    """AscendCL model and dynamic-batch settings."""

    device_id: int = 0
    yolo_model: Path = Path("weights/atlas/yolov8n.om")
    reid_model: Path = Path("weights/atlas/osnet_x0_25.om")
    reid_dynamic_batches: tuple[int, ...] = (1, 2, 4, 8)
    # Prepared for a later Atlas Vehicle runtime stage; not loaded by PC7.
    vehicle_reid_model: Path = Path("weights/atlas/vehicle_sbs_r50_ibn.om")
    vehicle_reid_dynamic_batches: tuple[int, ...] = (1, 2, 4, 8)
    face_detector_model: Path = Path("weights/atlas/face_det_2.5g.om")
    face_recognizer_model: Path = Path("weights/atlas/face_w600k_r50.om")


@dataclass(frozen=True)
class RuntimeConfig:
    num_workers: int
    log_level: str


@dataclass(frozen=True)
class ReplayConfig:
    """Rolling raw-camera replay settings."""

    enabled: bool = True
    directory: Path = Path("/home/HwHiAiUser/person_reid/replay")
    segment_minutes: float = 10.0
    retention_segments: int = 4
    codec: str = "mp4v"
    fallback_fps: float = 25.0
    queue_size: int = 120


@dataclass(frozen=True)
class TrackingConfig:
    tracker: str
    persist: bool
    show_track_id: bool


@dataclass(frozen=True)
class MultiClassTrackingConfig:
    """PC-only class split settings for MVP-8.3-PC2."""

    vehicle_class_ids: tuple[int, ...] = (2,)


@dataclass(frozen=True)
class SelectionConfig:
    min_iou: float


@dataclass(frozen=True)
class SessionTargetConfig:
    """Runtime retention policy for LOST SessionTargets."""

    # Zero preserves the historical behavior: LOST targets remain available
    # for Recovery indefinitely.
    lost_retention_seconds: float = 0.0


@dataclass(frozen=True)
class ReIDConfig:
    model_name: str
    weight: Path
    image_height: int
    image_width: int
    min_crop_width: int
    min_crop_height: int


@dataclass(frozen=True)
class FaceIdentityConfig:
    """Person Face identity settings shared by PC and Atlas backends."""

    enabled: bool = True
    detector_onnx: Path = Path("weights/face/det_2.5g.onnx")
    recognizer_onnx: Path = Path("weights/face/w600k_r50.onnx")
    detector_input_size: int = 320
    detection_threshold: float = 0.60
    nms_threshold: float = 0.40
    min_face_width: int = 32
    min_face_height: int = 32
    min_sharpness: float = 40.0
    person_roi_top_ratio: float = 0.60
    match_threshold: float = 0.45
    match_margin: float = 0.05
    recovery_confirmation_hits: int = 1
    recognition_confirmation_hits: int = 1
    inference_interval_frames: int = 5
    cache_max_age_frames: int = 15
    negative_cache_frames: int = 10
    pending_max_age_frames: int = 30
    max_live_tracks_per_frame: int = 1
    active_enrichment_interval_frames: int = 50
    max_reference_embeddings: int = 5
    duplicate_similarity_threshold: float = 0.95
    face_dominant_height_ratio: float = 0.35


@dataclass(frozen=True)
class VehicleReIDConfig:
    """PC-only Vehicle ReID model settings for MVP-8.3-PC1."""

    enabled: bool
    model_name: str
    weight: Path
    config: Path
    device: str
    image_height: int
    image_width: int


@dataclass(frozen=True)
class VehicleRecoveryConfig:
    """PC-only runtime controls for Vehicle SessionTarget recovery."""

    lost_grace_frames: int = 5
    reference_update_interval_frames: int = 15
    recovery_interval_frames: int = 5
    max_reference_embeddings: int = 8
    # AIC21 Track2 engineering starting values; recalibrate for deployment.
    recovery_threshold: float = 0.60
    recovery_margin: float = 0.08
    reference_update_threshold: float = 0.55
    recovery_reference_support_threshold: float = 0.55
    recovery_reference_support_top_k: int = 3
    recovery_min_track_age_frames: int = 3
    recovery_confirmation_hits: int = 2
    recovery_pending_max_age_frames: int = 60
    recovery_candidates_per_frame: int = 1


@dataclass(frozen=True)
class ReIDRecoveryConfig:
    """Runtime controls for in-memory target recovery in MVP-5."""

    lost_grace_frames: int
    reference_update_interval_frames: int
    recovery_interval_frames: int
    max_reference_embeddings: int
    recovery_threshold: float
    recovery_margin: float
    reference_update_threshold: float
    recovery_reference_support_threshold: float = 0.80
    recovery_reference_support_top_k: int = 3
    recovery_min_track_age_frames: int = 3
    recovery_confirmation_hits: int = 2
    recovery_pending_max_age_frames: int = 60
    recovery_candidates_per_frame: int = 3


@dataclass(frozen=True)
class GalleryEnrichmentConfig:
    """Runtime policy for explicitly enrolled Gallery feature enrichment."""

    post_recovery_stable_frames: int = 30
    max_reference_embeddings: int = 8
    duplicate_similarity_threshold: float = 0.97


@dataclass(frozen=True)
class ReIDQualityConfig:
    """Quality gates for ReID decisions in crowded scenes.

    These are engineering starting values, not universal operating points.
    """

    min_track_confidence: float = 0.35
    max_edge_truncation_ratio: float = 0.30
    max_person_overlap_ratio: float = 0.40
    min_frame_edge_margin_ratio: float = 0.01


@dataclass(frozen=True)
class ActiveIdentityGuardConfig:
    """Geometry and confirmation policy for selected Person identity drift."""

    enabled: bool = True
    bbox_history_frames: int = 5
    max_width_growth_ratio: float = 1.45
    max_area_growth_ratio: float = 1.70
    max_center_shift_ratio: float = 0.35
    overlap_trigger_ratio: float = 0.15
    clear_overlap_ratio: float = 0.10
    confirmation_hits: int = 2
    max_candidates: int = 3


@dataclass(frozen=True)
class VehicleReIDQualityConfig:
    """Vehicle-only quality gates for ReID evidence."""

    min_track_confidence: float = 0.35
    max_edge_truncation_ratio: float = 0.30
    max_vehicle_overlap_ratio: float = 0.60
    min_frame_edge_margin_ratio: float = 0.01
    min_crop_width: int = 40
    min_crop_height: int = 40


@dataclass(frozen=True)
class DiagnosticsConfig:
    """Lightweight runtime statistics controls."""

    enabled: bool = True
    log_interval_frames: int = 300


@dataclass(frozen=True)
class RecognitionLogConfig:
    """Bounded SQLite path for accepted identity events."""

    path: Path
    max_events: int = 1000


@dataclass(frozen=True)
class ActivityFeedConfig:
    """Per-process in-memory activity feed limits."""

    max_events: int = 100
    alarm_flash_seconds: float = 8.0
    alarm_flash_interval_ms: int = 500


@dataclass(frozen=True)
class GalleryRecognitionConfig:
    """Runtime controls for automatic recognition of persisted Gallery people."""

    enabled: bool
    recognition_interval_frames: int
    min_track_age_frames: int
    recognition_threshold: float
    recognition_margin: float
    confirmation_hits: int
    # Zero is a legacy-programmatic-construction sentinel. YAML-loaded
    # configurations always provide a positive budget.
    recognition_candidates_per_frame: int = 0
    unmatched_retry_interval_frames: int = 15


@dataclass(frozen=True)
class VehicleGalleryRecognitionConfig:
    """PC-only automatic recognition controls for Vehicle Gallery identities."""

    enabled: bool
    recognition_interval_frames: int
    min_track_age_frames: int
    recognition_threshold: float
    recognition_margin: float
    confirmation_hits: int
    recognition_candidates_per_frame: int = 1
    unmatched_retry_interval_frames: int = 15


@dataclass(frozen=True)
class DatabaseConfig:
    """SQLite persistence settings."""

    path: Path


@dataclass(frozen=True)
class VehicleDatabaseConfig:
    """Vehicle Gallery SQLite persistence settings."""

    path: Path


@dataclass(frozen=True)
class VehicleGalleryEnrichmentConfig:
    """PC-only persistent feature enrichment policy for Vehicle Gallery."""

    post_recovery_stable_frames: int = 30
    max_reference_embeddings: int = 8
    duplicate_similarity_threshold: float = 0.95


@dataclass(frozen=True)
class VehiclePlateConfig:
    """Optional, quality-gated Vehicle plate evidence settings."""

    enabled: bool = False
    provider: str = "hyperlpr3"
    min_confidence: float = 0.85
    min_plate_width: int = 60
    min_plate_height: int = 18
    min_sharpness: float = 80.0
    confirmation_hits: int = 2
    pending_max_age_frames: int = 30
    min_track_age_frames: int = 3
    max_new_plate_inferences_per_frame: int = 1
    inference_interval_frames: int = 5
    min_inference_interval_ms: int = 500
    max_result_age_frames: int = 15


@dataclass(frozen=True)
class UIConfig:
    window_name: str
    wait_key_ms: int
    show_class_name: bool
    show_confidence: bool
    show_unselected_tracks: bool = False
    max_display_width: int | None = 1280


@dataclass(frozen=True)
class AppConfig:
    project_root: Path
    video: VideoConfig
    model: ModelConfig
    inference: InferenceConfig
    ascend: AscendConfig
    runtime: RuntimeConfig
    tracking: TrackingConfig
    multiclass_tracking: MultiClassTrackingConfig
    selection: SelectionConfig
    session_target: SessionTargetConfig
    reid: ReIDConfig
    face_identity: FaceIdentityConfig
    vehicle_reid: VehicleReIDConfig
    vehicle_recovery: VehicleRecoveryConfig
    reid_recovery: ReIDRecoveryConfig
    gallery_enrichment: GalleryEnrichmentConfig
    reid_quality: ReIDQualityConfig
    active_identity_guard: ActiveIdentityGuardConfig
    vehicle_reid_quality: VehicleReIDQualityConfig
    gallery_recognition: GalleryRecognitionConfig
    vehicle_gallery_recognition: VehicleGalleryRecognitionConfig
    database: DatabaseConfig
    vehicle_database: VehicleDatabaseConfig
    vehicle_gallery_enrichment: VehicleGalleryEnrichmentConfig
    vehicle_plate: VehiclePlateConfig
    ui: UIConfig
    diagnostics: DiagnosticsConfig
    recognition_log: RecognitionLogConfig
    activity_feed: ActivityFeedConfig
    replay: ReplayConfig


def parse_source(value: Any) -> int | str:
    """Convert a camera index or path-like source to the runtime representation."""

    if isinstance(value, bool):
        raise ValueError("video.source must be a camera index or a path, not a boolean")
    if isinstance(value, int):
        if value < 0:
            raise ValueError("camera index must be non-negative")
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return int(stripped)
        if not stripped:
            raise ValueError("video.source cannot be empty")
        return stripped
    raise TypeError("video.source must be an integer camera index or string path")


def resolve_device(requested: str) -> str:
    """Resolve ``auto`` and safely fall back when CUDA was requested but unavailable."""

    normalized = requested.strip().lower()
    if normalized == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if normalized.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    if normalized == "cpu" or normalized.startswith("cuda"):
        return normalized
    raise ValueError("model.device must be 'auto', 'cpu', or a CUDA device such as 'cuda:0'")


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"configuration section '{name}' must be a mapping")
    return value


def _resolve_project_root(config_path: Path) -> Path:
    resolved = config_path.resolve()
    if resolved.parent.name.lower() == "config":
        return resolved.parent.parent
    return resolved.parent


def load_config(config_path: str | Path = "config/config.yaml") -> AppConfig:
    """Load and validate the project YAML configuration."""

    path = Path(config_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    if not isinstance(raw, dict):
        raise ValueError("configuration root must be a mapping")

    project_root = _resolve_project_root(path)
    video = _section(raw, "video")
    model = _section(raw, "model")
    inference = _section(raw, "inference")
    ascend = _section(raw, "ascend")
    runtime = _section(raw, "runtime")
    activity_feed = _section(raw, "activity_feed")
    replay = _section(raw, "replay")
    tracking = _section(raw, "tracking")
    multiclass_tracking = _section(raw, "multiclass_tracking")
    selection = _section(raw, "selection")
    session_target = _section(raw, "session_target")
    reid = _section(raw, "reid")
    face_identity = _section(raw, "face_identity")
    vehicle_reid = _section(raw, "vehicle_reid")
    vehicle_recovery = _section(raw, "vehicle_recovery")
    reid_recovery = _section(raw, "reid_recovery")
    gallery_enrichment = _section(raw, "gallery_enrichment")
    reid_quality = _section(raw, "reid_quality")
    active_identity_guard = _section(raw, "active_identity_guard")
    vehicle_reid_quality = _section(raw, "vehicle_reid_quality")
    gallery_recognition = _section(raw, "gallery_recognition")
    vehicle_gallery_recognition = _section(raw, "vehicle_gallery_recognition")
    database = _section(raw, "database")
    vehicle_database = _section(raw, "vehicle_database")
    vehicle_gallery_enrichment = _section(raw, "vehicle_gallery_enrichment")
    vehicle_plate = _section(raw, "vehicle_plate")
    ui = _section(raw, "ui")
    diagnostics = _section(raw, "diagnostics")
    recognition_log = _section(raw, "recognition_log")

    source = parse_source(video.get("source", 0))
    inference_backend = str(inference.get("backend", "torch")).strip().lower()
    if inference_backend not in {"torch", "ascend"}:
        raise ValueError("inference.backend must be 'torch' or 'ascend'")

    ascend_device_id = int(ascend.get("device_id", 0))
    if ascend_device_id < 0:
        raise ValueError("ascend.device_id must be non-negative")

    def resolve_project_path(value: Any, default: str) -> Path:
        resolved = Path(value if value is not None else default)
        return resolved if resolved.is_absolute() else project_root / resolved

    ascend_yolo_model = resolve_project_path(
        ascend.get("yolo_model"), "weights/atlas/yolov8n.om"
    )
    ascend_reid_model = resolve_project_path(
        ascend.get("reid_model"), "weights/atlas/osnet_x0_25.om"
    )
    ascend_vehicle_reid_model = resolve_project_path(
        ascend.get("vehicle_reid_model"),
        "weights/atlas/vehicle_sbs_r50_ibn.om",
    )
    ascend_face_detector_model = resolve_project_path(
        ascend.get("face_detector_model"),
        "weights/atlas/face_det_2.5g.om",
    )
    ascend_face_recognizer_model = resolve_project_path(
        ascend.get("face_recognizer_model"),
        "weights/atlas/face_w600k_r50.om",
    )
    dynamic_batch_values = ascend.get("reid_dynamic_batches", [1, 2, 4, 8])
    if not isinstance(dynamic_batch_values, (list, tuple)):
        raise ValueError("ascend.reid_dynamic_batches must be a list")
    reid_dynamic_batches = tuple(sorted({int(value) for value in dynamic_batch_values}))
    if not reid_dynamic_batches or reid_dynamic_batches[0] != 1:
        raise ValueError("ascend.reid_dynamic_batches must include batch size 1")
    if any(value < 1 for value in reid_dynamic_batches):
        raise ValueError("ascend.reid_dynamic_batches must be positive")

    vehicle_dynamic_batch_values = ascend.get(
        "vehicle_reid_dynamic_batches", [1, 2, 4, 8]
    )
    if not isinstance(vehicle_dynamic_batch_values, (list, tuple)):
        raise ValueError("ascend.vehicle_reid_dynamic_batches must be a list")
    vehicle_reid_dynamic_batches = tuple(
        sorted({int(value) for value in vehicle_dynamic_batch_values})
    )
    if not vehicle_reid_dynamic_batches or vehicle_reid_dynamic_batches[0] != 1:
        raise ValueError(
            "ascend.vehicle_reid_dynamic_batches must include batch size 1"
        )
    if any(value < 1 for value in vehicle_reid_dynamic_batches):
        raise ValueError("ascend.vehicle_reid_dynamic_batches must be positive")

    weight_value = model.get("yolo_weight", "weights/yolo/yolov8n.pt")
    weight_path = Path(weight_value)
    if not weight_path.is_absolute():
        weight_path = project_root / weight_path

    requested_workers = int(runtime.get("num_workers", 0))
    if requested_workers < 0:
        raise ValueError("runtime.num_workers must be non-negative")

    min_iou = float(selection.get("min_iou", 0.20))
    if not 0.0 < min_iou <= 1.0:
        raise ValueError("selection.min_iou must be greater than 0 and at most 1")

    lost_retention_seconds = float(
        session_target.get("lost_retention_seconds", 0.0)
    )
    if not math.isfinite(lost_retention_seconds) or lost_retention_seconds < 0.0:
        raise ValueError(
            "session_target.lost_retention_seconds must be a finite non-negative value"
        )

    reid_weight_value = reid.get(
        "weight", "weights/reid/osnet_x0_25_msmt17.pth"
    )
    reid_weight_path = Path(reid_weight_value)
    if not reid_weight_path.is_absolute():
        reid_weight_path = project_root / reid_weight_path

    reid_model_name = str(reid.get("model_name", "osnet_x0_25")).strip()
    if not reid_model_name:
        raise ValueError("reid.model_name cannot be empty")

    image_height = int(reid.get("image_height", 256))
    image_width = int(reid.get("image_width", 128))
    min_crop_width = int(reid.get("min_crop_width", 40))
    min_crop_height = int(reid.get("min_crop_height", 100))
    if image_height <= 0 or image_width <= 0:
        raise ValueError("reid image dimensions must be positive")
    if min_crop_width <= 0 or min_crop_height <= 0:
        raise ValueError("reid minimum crop dimensions must be positive")

    def resolve_optional_project_path(value: Any, default: str) -> Path:
        resolved = Path(value if value is not None else default)
        return resolved if resolved.is_absolute() else project_root / resolved

    face_values = {
        "enabled": bool(face_identity.get("enabled", True)),
        "detector_onnx": resolve_optional_project_path(
            face_identity.get("detector_onnx"), "weights/face/det_2.5g.onnx"
        ),
        "recognizer_onnx": resolve_optional_project_path(
            face_identity.get("recognizer_onnx"), "weights/face/w600k_r50.onnx"
        ),
        "detector_input_size": int(face_identity.get("detector_input_size", 320)),
        "detection_threshold": float(face_identity.get("detection_threshold", 0.60)),
        "nms_threshold": float(face_identity.get("nms_threshold", 0.40)),
        "min_face_width": int(face_identity.get("min_face_width", 32)),
        "min_face_height": int(face_identity.get("min_face_height", 32)),
        "min_sharpness": float(face_identity.get("min_sharpness", 40.0)),
        "person_roi_top_ratio": float(face_identity.get("person_roi_top_ratio", 0.60)),
        "match_threshold": float(face_identity.get("match_threshold", 0.45)),
        "match_margin": float(face_identity.get("match_margin", 0.05)),
        "recovery_confirmation_hits": int(face_identity.get("recovery_confirmation_hits", 1)),
        "recognition_confirmation_hits": int(face_identity.get("recognition_confirmation_hits", 1)),
        "inference_interval_frames": int(face_identity.get("inference_interval_frames", 5)),
        "cache_max_age_frames": int(face_identity.get("cache_max_age_frames", 15)),
        "negative_cache_frames": int(face_identity.get("negative_cache_frames", 10)),
        "pending_max_age_frames": int(face_identity.get("pending_max_age_frames", 30)),
        "max_live_tracks_per_frame": int(face_identity.get("max_live_tracks_per_frame", 1)),
        "active_enrichment_interval_frames": int(
            face_identity.get("active_enrichment_interval_frames", 50)
        ),
        "max_reference_embeddings": int(face_identity.get("max_reference_embeddings", 5)),
        "duplicate_similarity_threshold": float(face_identity.get("duplicate_similarity_threshold", 0.95)),
        "face_dominant_height_ratio": float(face_identity.get("face_dominant_height_ratio", 0.35)),
    }
    if face_values["detector_input_size"] < 1:
        raise ValueError("face_identity.detector_input_size must be positive")
    for name in ("detection_threshold", "nms_threshold", "match_threshold"):
        value = face_values[name]
        if not math.isfinite(value) or not 0.0 < value <= 1.0:
            raise ValueError(f"face_identity.{name} must be in (0, 1]")
    if face_values["match_margin"] < 0.0 or not math.isfinite(face_values["match_margin"]):
        raise ValueError("face_identity.match_margin must be non-negative")
    for name in ("min_face_width", "min_face_height", "inference_interval_frames",
                 "cache_max_age_frames", "negative_cache_frames",
                 "pending_max_age_frames", "active_enrichment_interval_frames",
                 "max_live_tracks_per_frame", "max_reference_embeddings",
                 "recovery_confirmation_hits", "recognition_confirmation_hits"):
        if face_values[name] < 1:
            raise ValueError(f"face_identity.{name} must be positive")
    if face_values["min_sharpness"] < 0.0 or not math.isfinite(face_values["min_sharpness"]):
        raise ValueError("face_identity.min_sharpness must be non-negative")
    for name in ("person_roi_top_ratio", "face_dominant_height_ratio"):
        value = face_values[name]
        if not math.isfinite(value) or not 0.0 < value <= 1.0:
            raise ValueError(f"face_identity.{name} must be in (0, 1]")
    if not 0.0 < face_values["duplicate_similarity_threshold"] <= 1.0:
        raise ValueError(
            "face_identity.duplicate_similarity_threshold must be in (0, 1]"
        )

    vehicle_model_name = str(
        vehicle_reid.get("model_name", "sbs_R50-ibn")
    ).strip()
    if not vehicle_model_name:
        raise ValueError("vehicle_reid.model_name cannot be empty")
    vehicle_weight_value = vehicle_reid.get(
        "weight", "weights/vehicle_reid/veri_sbs_R50-ibn.pth"
    )
    vehicle_weight_path = resolve_project_path(
        vehicle_weight_value, "weights/vehicle_reid/veri_sbs_R50-ibn.pth"
    )
    vehicle_config_path = resolve_project_path(
        vehicle_reid.get("config"), "config/vehicle_reid/sbs_R50-ibn.yml"
    )
    vehicle_image_height = int(vehicle_reid.get("image_height", 256))
    vehicle_image_width = int(vehicle_reid.get("image_width", 256))
    if vehicle_image_height <= 0 or vehicle_image_width <= 0:
        raise ValueError("vehicle_reid image dimensions must be positive")
    vehicle_device = str(vehicle_reid.get("device", "auto")).strip().lower()
    if vehicle_device == "auto":
        vehicle_device = resolve_device("auto")
    else:
        vehicle_device = resolve_device(vehicle_device)

    lost_grace_frames = int(reid_recovery.get("lost_grace_frames", 10))
    reference_update_interval_frames = int(
        reid_recovery.get("reference_update_interval_frames", 15)
    )
    recovery_interval_frames = int(
        reid_recovery.get("recovery_interval_frames", 10)
    )
    max_reference_embeddings = int(
        reid_recovery.get("max_reference_embeddings", 8)
    )
    recovery_threshold = float(
        reid_recovery.get("recovery_threshold", 0.85)
    )
    recovery_margin = float(reid_recovery.get("recovery_margin", 0.05))
    reference_update_threshold = float(
        reid_recovery.get("reference_update_threshold", 0.80)
    )
    recovery_reference_support_threshold = float(
        reid_recovery.get("recovery_reference_support_threshold", 0.80)
    )
    recovery_reference_support_top_k = int(
        reid_recovery.get("recovery_reference_support_top_k", 3)
    )
    recovery_min_track_age_frames = int(
        reid_recovery.get("recovery_min_track_age_frames", 3)
    )
    recovery_confirmation_hits = int(
        reid_recovery.get("recovery_confirmation_hits", 2)
    )
    recovery_pending_max_age_frames = int(
        reid_recovery.get("recovery_pending_max_age_frames", 60)
    )
    recovery_candidates_per_frame = int(
        reid_recovery.get("recovery_candidates_per_frame", 3)
    )
    if lost_grace_frames < 1:
        raise ValueError("reid_recovery.lost_grace_frames must be positive")
    if reference_update_interval_frames < 1:
        raise ValueError(
            "reid_recovery.reference_update_interval_frames must be positive"
        )
    if recovery_interval_frames < 1:
        raise ValueError("reid_recovery.recovery_interval_frames must be positive")
    if max_reference_embeddings < 1:
        raise ValueError("reid_recovery.max_reference_embeddings must be positive")
    for name, value in (
        ("recovery_threshold", recovery_threshold),
        ("reference_update_threshold", reference_update_threshold),
        (
            "recovery_reference_support_threshold",
            recovery_reference_support_threshold,
        ),
    ):
        if not 0.0 < value <= 1.0:
            raise ValueError(f"reid_recovery.{name} must be greater than 0 and at most 1")
    if recovery_reference_support_top_k < 1:
        raise ValueError(
            "reid_recovery.recovery_reference_support_top_k must be positive"
        )
    if recovery_margin < 0.0:
        raise ValueError("reid_recovery.recovery_margin must be non-negative")
    if recovery_min_track_age_frames < 1:
        raise ValueError(
            "reid_recovery.recovery_min_track_age_frames must be positive"
        )
    if recovery_confirmation_hits < 1:
        raise ValueError(
            "reid_recovery.recovery_confirmation_hits must be positive"
        )
    if recovery_pending_max_age_frames < 1:
        raise ValueError(
            "reid_recovery.recovery_pending_max_age_frames must be positive"
        )
    if recovery_candidates_per_frame < 1:
        raise ValueError(
            "reid_recovery.recovery_candidates_per_frame must be positive"
        )

    vehicle_recovery_values = {
        "lost_grace_frames": int(vehicle_recovery.get("lost_grace_frames", 5)),
        "reference_update_interval_frames": int(
            vehicle_recovery.get("reference_update_interval_frames", 15)
        ),
        "recovery_interval_frames": int(
            vehicle_recovery.get("recovery_interval_frames", 5)
        ),
        "max_reference_embeddings": int(
            vehicle_recovery.get("max_reference_embeddings", 8)
        ),
        "recovery_threshold": float(
            vehicle_recovery.get("recovery_threshold", 0.60)
        ),
        "recovery_margin": float(vehicle_recovery.get("recovery_margin", 0.08)),
        "reference_update_threshold": float(
            vehicle_recovery.get("reference_update_threshold", 0.55)
        ),
        "recovery_reference_support_threshold": float(
            vehicle_recovery.get("recovery_reference_support_threshold", 0.55)
        ),
        "recovery_reference_support_top_k": int(
            vehicle_recovery.get("recovery_reference_support_top_k", 3)
        ),
        "recovery_min_track_age_frames": int(
            vehicle_recovery.get("recovery_min_track_age_frames", 3)
        ),
        "recovery_confirmation_hits": int(
            vehicle_recovery.get("recovery_confirmation_hits", 2)
        ),
        "recovery_pending_max_age_frames": int(
            vehicle_recovery.get("recovery_pending_max_age_frames", 60)
        ),
        "recovery_candidates_per_frame": int(
            vehicle_recovery.get("recovery_candidates_per_frame", 1)
        ),
    }
    for name in (
        "lost_grace_frames",
        "reference_update_interval_frames",
        "recovery_interval_frames",
        "max_reference_embeddings",
        "recovery_reference_support_top_k",
        "recovery_min_track_age_frames",
        "recovery_confirmation_hits",
        "recovery_pending_max_age_frames",
        "recovery_candidates_per_frame",
    ):
        if vehicle_recovery_values[name] < 1:
            raise ValueError(f"vehicle_recovery.{name} must be positive")
    for name in (
        "recovery_threshold",
        "reference_update_threshold",
        "recovery_reference_support_threshold",
    ):
        if not 0.0 < vehicle_recovery_values[name] <= 1.0:
            raise ValueError(
                f"vehicle_recovery.{name} must be greater than 0 and at most 1"
            )
    if vehicle_recovery_values["recovery_margin"] < 0.0:
        raise ValueError("vehicle_recovery.recovery_margin must be non-negative")

    post_recovery_stable_frames = int(
        gallery_enrichment.get("post_recovery_stable_frames", 30)
    )
    if post_recovery_stable_frames < 0:
        raise ValueError(
            "gallery_enrichment.post_recovery_stable_frames must be non-negative"
        )
    gallery_max_reference_embeddings = int(
        gallery_enrichment.get("max_reference_embeddings", 8)
    )
    duplicate_similarity_threshold = float(
        gallery_enrichment.get("duplicate_similarity_threshold", 0.97)
    )
    if gallery_max_reference_embeddings < 1:
        raise ValueError(
            "gallery_enrichment.max_reference_embeddings must be positive"
        )
    if not 0.0 < duplicate_similarity_threshold <= 1.0:
        raise ValueError(
            "gallery_enrichment.duplicate_similarity_threshold must be greater "
            "than 0 and at most 1"
        )

    min_track_confidence = float(
        reid_quality.get("min_track_confidence", 0.35)
    )
    max_edge_truncation_ratio = float(
        reid_quality.get("max_edge_truncation_ratio", 0.30)
    )
    max_person_overlap_ratio = float(
        reid_quality.get("max_person_overlap_ratio", 0.40)
    )
    min_frame_edge_margin_ratio = float(
        reid_quality.get("min_frame_edge_margin_ratio", 0.01)
    )
    if not 0.0 <= min_track_confidence <= 1.0:
        raise ValueError("reid_quality.min_track_confidence must be in [0, 1]")
    for name, value in (
        ("max_edge_truncation_ratio", max_edge_truncation_ratio),
        ("max_person_overlap_ratio", max_person_overlap_ratio),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"reid_quality.{name} must be in [0, 1]")
    if not 0.0 <= min_frame_edge_margin_ratio < 0.5:
        raise ValueError(
            "reid_quality.min_frame_edge_margin_ratio must be in [0, 0.5)"
        )

    active_identity_guard_values = {
        "enabled": bool(active_identity_guard.get("enabled", True)),
        "bbox_history_frames": int(
            active_identity_guard.get("bbox_history_frames", 5)
        ),
        "max_width_growth_ratio": float(
            active_identity_guard.get("max_width_growth_ratio", 1.45)
        ),
        "max_area_growth_ratio": float(
            active_identity_guard.get("max_area_growth_ratio", 1.70)
        ),
        "max_center_shift_ratio": float(
            active_identity_guard.get("max_center_shift_ratio", 0.35)
        ),
        "overlap_trigger_ratio": float(
            active_identity_guard.get("overlap_trigger_ratio", 0.15)
        ),
        "clear_overlap_ratio": float(
            active_identity_guard.get("clear_overlap_ratio", 0.10)
        ),
        "confirmation_hits": int(
            active_identity_guard.get("confirmation_hits", 2)
        ),
        "max_candidates": int(
            active_identity_guard.get("max_candidates", 3)
        ),
    }
    if active_identity_guard_values["bbox_history_frames"] < 1:
        raise ValueError(
            "active_identity_guard.bbox_history_frames must be positive"
        )
    if active_identity_guard_values["confirmation_hits"] < 1:
        raise ValueError(
            "active_identity_guard.confirmation_hits must be positive"
        )
    if active_identity_guard_values["max_candidates"] < 1:
        raise ValueError("active_identity_guard.max_candidates must be positive")
    for name in (
        "max_width_growth_ratio",
        "max_area_growth_ratio",
        "max_center_shift_ratio",
    ):
        if active_identity_guard_values[name] <= 0.0:
            raise ValueError(f"active_identity_guard.{name} must be positive")
    for name in ("overlap_trigger_ratio", "clear_overlap_ratio"):
        if not 0.0 <= active_identity_guard_values[name] <= 1.0:
            raise ValueError(
                f"active_identity_guard.{name} must be in [0, 1]"
            )
    if (
        active_identity_guard_values["clear_overlap_ratio"]
        > active_identity_guard_values["overlap_trigger_ratio"]
    ):
        raise ValueError(
            "active_identity_guard.clear_overlap_ratio must not exceed "
            "overlap_trigger_ratio"
        )

    vehicle_min_track_confidence = float(
        vehicle_reid_quality.get("min_track_confidence", 0.35)
    )
    vehicle_max_edge_truncation_ratio = float(
        vehicle_reid_quality.get("max_edge_truncation_ratio", 0.30)
    )
    vehicle_max_overlap_ratio = float(
        vehicle_reid_quality.get("max_vehicle_overlap_ratio", 0.60)
    )
    vehicle_edge_margin_ratio = float(
        vehicle_reid_quality.get("min_frame_edge_margin_ratio", 0.01)
    )
    vehicle_min_crop_width = int(vehicle_reid_quality.get("min_crop_width", 40))
    vehicle_min_crop_height = int(vehicle_reid_quality.get("min_crop_height", 40))
    if not 0.0 <= vehicle_min_track_confidence <= 1.0:
        raise ValueError(
            "vehicle_reid_quality.min_track_confidence must be in [0, 1]"
        )
    for name, value in (
        ("max_edge_truncation_ratio", vehicle_max_edge_truncation_ratio),
        ("max_vehicle_overlap_ratio", vehicle_max_overlap_ratio),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"vehicle_reid_quality.{name} must be in [0, 1]")
    if not 0.0 <= vehicle_edge_margin_ratio < 0.5:
        raise ValueError(
            "vehicle_reid_quality.min_frame_edge_margin_ratio must be in [0, 0.5)"
        )
    if vehicle_min_crop_width < 1 or vehicle_min_crop_height < 1:
        raise ValueError("vehicle_reid_quality crop dimensions must be positive")

    recognition_interval_frames = int(
        gallery_recognition.get("recognition_interval_frames", 10)
    )
    min_track_age_frames = int(
        gallery_recognition.get("min_track_age_frames", 5)
    )
    recognition_threshold = float(
        gallery_recognition.get("recognition_threshold", 0.80)
    )
    recognition_margin = float(
        gallery_recognition.get("recognition_margin", 0.05)
    )
    confirmation_hits = int(gallery_recognition.get("confirmation_hits", 2))
    recognition_candidates_per_frame = int(
        gallery_recognition.get("recognition_candidates_per_frame", 3)
    )
    unmatched_retry_interval_frames = int(
        gallery_recognition.get("unmatched_retry_interval_frames", 15)
    )
    if recognition_interval_frames < 1:
        raise ValueError(
            "gallery_recognition.recognition_interval_frames must be positive"
        )
    if min_track_age_frames < 1:
        raise ValueError(
            "gallery_recognition.min_track_age_frames must be positive"
        )
    if not 0.0 < recognition_threshold <= 1.0:
        raise ValueError(
            "gallery_recognition.recognition_threshold must be greater than 0 and at most 1"
        )
    if recognition_margin < 0.0:
        raise ValueError(
            "gallery_recognition.recognition_margin must be non-negative"
        )
    if confirmation_hits < 1:
        raise ValueError("gallery_recognition.confirmation_hits must be positive")
    if recognition_candidates_per_frame < 1:
        raise ValueError(
            "gallery_recognition.recognition_candidates_per_frame must be positive"
        )
    if unmatched_retry_interval_frames < 1:
        raise ValueError(
            "gallery_recognition.unmatched_retry_interval_frames must be positive"
        )

    vehicle_recognition_interval_frames = int(
        vehicle_gallery_recognition.get("recognition_interval_frames", 10)
    )
    vehicle_min_track_age_frames = int(
        vehicle_gallery_recognition.get("min_track_age_frames", 5)
    )
    vehicle_recognition_threshold = float(
        vehicle_gallery_recognition.get("recognition_threshold", 0.60)
    )
    vehicle_recognition_margin = float(
        vehicle_gallery_recognition.get("recognition_margin", 0.08)
    )
    vehicle_confirmation_hits = int(
        vehicle_gallery_recognition.get("confirmation_hits", 2)
    )
    vehicle_recognition_candidates_per_frame = int(
        vehicle_gallery_recognition.get("recognition_candidates_per_frame", 1)
    )
    vehicle_unmatched_retry_interval_frames = int(
        vehicle_gallery_recognition.get("unmatched_retry_interval_frames", 15)
    )
    if vehicle_recognition_interval_frames < 1:
        raise ValueError(
            "vehicle_gallery_recognition.recognition_interval_frames must be positive"
        )
    if vehicle_min_track_age_frames < 1:
        raise ValueError(
            "vehicle_gallery_recognition.min_track_age_frames must be positive"
        )
    if not 0.0 < vehicle_recognition_threshold <= 1.0:
        raise ValueError(
            "vehicle_gallery_recognition.recognition_threshold must be greater "
            "than 0 and at most 1"
        )
    if vehicle_recognition_margin < 0.0:
        raise ValueError(
            "vehicle_gallery_recognition.recognition_margin must be non-negative"
        )
    if vehicle_confirmation_hits < 1:
        raise ValueError(
            "vehicle_gallery_recognition.confirmation_hits must be positive"
        )
    if vehicle_recognition_candidates_per_frame < 1:
        raise ValueError(
            "vehicle_gallery_recognition.recognition_candidates_per_frame "
            "must be positive"
        )
    if vehicle_unmatched_retry_interval_frames < 1:
        raise ValueError(
            "vehicle_gallery_recognition.unmatched_retry_interval_frames "
            "must be positive"
        )

    vehicle_post_recovery_stable_frames = int(
        vehicle_gallery_enrichment.get("post_recovery_stable_frames", 30)
    )
    vehicle_gallery_max_reference_embeddings = int(
        vehicle_gallery_enrichment.get("max_reference_embeddings", 8)
    )
    vehicle_duplicate_similarity_threshold = float(
        vehicle_gallery_enrichment.get("duplicate_similarity_threshold", 0.95)
    )
    if vehicle_post_recovery_stable_frames < 0:
        raise ValueError(
            "vehicle_gallery_enrichment.post_recovery_stable_frames must be non-negative"
        )
    if vehicle_gallery_max_reference_embeddings < 1:
        raise ValueError(
            "vehicle_gallery_enrichment.max_reference_embeddings must be positive"
        )
    if not 0.0 < vehicle_duplicate_similarity_threshold <= 1.0:
        raise ValueError(
            "vehicle_gallery_enrichment.duplicate_similarity_threshold must be "
            "greater than 0 and at most 1"
        )

    vehicle_plate_values = {
        "enabled": bool(vehicle_plate.get("enabled", False)),
        "provider": str(vehicle_plate.get("provider", "hyperlpr3")).strip().lower(),
        "min_confidence": float(vehicle_plate.get("min_confidence", 0.85)),
        "min_plate_width": int(vehicle_plate.get("min_plate_width", 60)),
        "min_plate_height": int(vehicle_plate.get("min_plate_height", 18)),
        "min_sharpness": float(vehicle_plate.get("min_sharpness", 80.0)),
        "confirmation_hits": int(vehicle_plate.get("confirmation_hits", 2)),
        "pending_max_age_frames": int(vehicle_plate.get("pending_max_age_frames", 30)),
        "min_track_age_frames": int(vehicle_plate.get("min_track_age_frames", 3)),
        "max_new_plate_inferences_per_frame": int(
            vehicle_plate.get("max_new_plate_inferences_per_frame", 1)
        ),
        "inference_interval_frames": int(
            vehicle_plate.get("inference_interval_frames", 5)
        ),
        "min_inference_interval_ms": int(
            vehicle_plate.get("min_inference_interval_ms", 500)
        ),
        "max_result_age_frames": int(
            vehicle_plate.get("max_result_age_frames", 15)
        ),
    }
    if not vehicle_plate_values["provider"]:
        raise ValueError("vehicle_plate.provider cannot be empty")
    if not 0.0 < vehicle_plate_values["min_confidence"] <= 1.0:
        raise ValueError("vehicle_plate.min_confidence must be in (0, 1]")
    if vehicle_plate_values["min_plate_width"] < 1:
        raise ValueError("vehicle_plate.min_plate_width must be positive")
    if vehicle_plate_values["min_plate_height"] < 1:
        raise ValueError("vehicle_plate.min_plate_height must be positive")
    if vehicle_plate_values["min_sharpness"] < 0.0:
        raise ValueError("vehicle_plate.min_sharpness must be non-negative")
    for name in (
        "confirmation_hits",
        "pending_max_age_frames",
        "min_track_age_frames",
        "max_new_plate_inferences_per_frame",
        "inference_interval_frames",
        "max_result_age_frames",
    ):
        if vehicle_plate_values[name] < 1:
            raise ValueError(f"vehicle_plate.{name} must be positive")
    if vehicle_plate_values["min_inference_interval_ms"] < 0:
        raise ValueError("vehicle_plate.min_inference_interval_ms must be non-negative")

    database_value = database.get("path", "database/person_reid.db")
    database_path = Path(database_value)
    if not str(database_path).strip():
        raise ValueError("database.path cannot be empty")
    if not database_path.is_absolute():
        database_path = project_root / database_path

    vehicle_database_value = vehicle_database.get(
        "path", "database/vehicle_reid.db"
    )
    vehicle_database_path = Path(vehicle_database_value)
    if not str(vehicle_database_path).strip():
        raise ValueError("vehicle_database.path cannot be empty")
    if not vehicle_database_path.is_absolute():
        vehicle_database_path = project_root / vehicle_database_path

    recognition_log_value = recognition_log.get(
        "path", "data/recognition_log.db"
    )
    recognition_log_path = Path(recognition_log_value)
    if not str(recognition_log_path).strip():
        raise ValueError("recognition_log.path cannot be empty")
    if not recognition_log_path.is_absolute():
        recognition_log_path = project_root / recognition_log_path
    recognition_log_max_events = int(recognition_log.get("max_events", 1000))
    if recognition_log_max_events < 1:
        raise ValueError("recognition_log.max_events must be positive")
    activity_feed_max_events = int(activity_feed.get("max_events", 100))
    if activity_feed_max_events < 1:
        raise ValueError("activity_feed.max_events must be positive")
    activity_feed_alarm_flash_seconds = float(
        activity_feed.get("alarm_flash_seconds", 8.0)
    )
    activity_feed_alarm_flash_interval_ms = int(
        activity_feed.get("alarm_flash_interval_ms", 500)
    )
    if (
        not math.isfinite(activity_feed_alarm_flash_seconds)
        or activity_feed_alarm_flash_seconds < 0.0
    ):
        raise ValueError("activity_feed.alarm_flash_seconds must be non-negative")
    if activity_feed_alarm_flash_interval_ms < 100:
        raise ValueError("activity_feed.alarm_flash_interval_ms must be at least 100")

    replay_directory = Path(
        replay.get("directory", "/home/HwHiAiUser/person_reid/replay")
    )
    if not str(replay_directory).strip():
        raise ValueError("replay.directory cannot be empty")
    if not replay_directory.is_absolute():
        replay_directory = project_root / replay_directory
    replay_segment_minutes = float(replay.get("segment_minutes", 10.0))
    replay_retention_segments = int(replay.get("retention_segments", 4))
    replay_codec = str(replay.get("codec", "mp4v")).strip()
    replay_fallback_fps = float(replay.get("fallback_fps", 25.0))
    replay_queue_size = int(replay.get("queue_size", 120))
    if not math.isfinite(replay_segment_minutes) or replay_segment_minutes <= 0.0:
        raise ValueError("replay.segment_minutes must be positive")
    if replay_retention_segments < 1:
        raise ValueError("replay.retention_segments must be positive")
    if not replay_codec:
        raise ValueError("replay.codec cannot be empty")
    if (
        not math.isfinite(replay_fallback_fps)
        or replay_fallback_fps <= 0.0
    ):
        raise ValueError("replay.fallback_fps must be positive")
    if replay_queue_size < 1:
        raise ValueError("replay.queue_size must be positive")

    tracker_value = str(tracking.get("tracker", "botsort.yaml"))
    tracker_path = Path(tracker_value)
    if not tracker_path.is_absolute():
        project_tracker_path = project_root / tracker_path
        if project_tracker_path.is_file():
            tracker_value = str(project_tracker_path)

    person_class_id = int(model.get("person_class_id", 0))
    configured_vehicle_classes = multiclass_tracking.get("vehicle_class_ids", [2])
    if not isinstance(configured_vehicle_classes, (list, tuple)):
        raise ValueError("multiclass_tracking.vehicle_class_ids must be a list")
    vehicle_class_ids = tuple(
        dict.fromkeys(int(value) for value in configured_vehicle_classes)
    )
    if not vehicle_class_ids:
        raise ValueError("multiclass_tracking.vehicle_class_ids cannot be empty")
    if any(value < 0 for value in vehicle_class_ids):
        raise ValueError(
            "multiclass_tracking.vehicle_class_ids must be non-negative"
        )
    if person_class_id in vehicle_class_ids:
        raise ValueError(
            "multiclass_tracking.vehicle_class_ids must not contain the person class"
        )

    max_display_width_value = ui.get("max_display_width", 1280)
    if max_display_width_value is None:
        max_display_width: int | None = None
    else:
        max_display_width = int(max_display_width_value)
        if max_display_width < 0:
            raise ValueError("ui.max_display_width must be non-negative or null")
        if max_display_width == 0:
            max_display_width = None

    return AppConfig(
        project_root=project_root,
        video=VideoConfig(source=source),
        model=ModelConfig(
            yolo_weight=weight_path,
            device=resolve_device(str(model.get("device", "auto"))),
            person_class_id=person_class_id,
            conf_threshold=float(model.get("conf_threshold", 0.35)),
            iou_threshold=float(model.get("iou_threshold", 0.50)),
            image_size=int(model.get("image_size", 640)),
        ),
        inference=InferenceConfig(backend=inference_backend),
        ascend=AscendConfig(
            device_id=ascend_device_id,
            yolo_model=ascend_yolo_model,
            reid_model=ascend_reid_model,
            reid_dynamic_batches=reid_dynamic_batches,
            vehicle_reid_model=ascend_vehicle_reid_model,
            vehicle_reid_dynamic_batches=vehicle_reid_dynamic_batches,
            face_detector_model=ascend_face_detector_model,
            face_recognizer_model=ascend_face_recognizer_model,
        ),
        runtime=RuntimeConfig(
            num_workers=requested_workers,
            log_level=str(runtime.get("log_level", "INFO")).upper(),
        ),
        tracking=TrackingConfig(
            tracker=tracker_value,
            persist=bool(tracking.get("persist", True)),
            show_track_id=bool(tracking.get("show_track_id", True)),
        ),
        multiclass_tracking=MultiClassTrackingConfig(
            vehicle_class_ids=vehicle_class_ids,
        ),
        selection=SelectionConfig(min_iou=min_iou),
        session_target=SessionTargetConfig(
            lost_retention_seconds=lost_retention_seconds,
        ),
        reid=ReIDConfig(
            model_name=reid_model_name,
            weight=reid_weight_path,
            image_height=image_height,
            image_width=image_width,
            min_crop_width=min_crop_width,
            min_crop_height=min_crop_height,
        ),
        face_identity=FaceIdentityConfig(**face_values),
        vehicle_reid=VehicleReIDConfig(
            enabled=bool(vehicle_reid.get("enabled", True)),
            model_name=vehicle_model_name,
            weight=vehicle_weight_path,
            config=vehicle_config_path,
            device=vehicle_device,
            image_height=vehicle_image_height,
            image_width=vehicle_image_width,
        ),
        vehicle_recovery=VehicleRecoveryConfig(**vehicle_recovery_values),
        reid_recovery=ReIDRecoveryConfig(
            lost_grace_frames=lost_grace_frames,
            reference_update_interval_frames=reference_update_interval_frames,
            recovery_interval_frames=recovery_interval_frames,
            max_reference_embeddings=max_reference_embeddings,
            recovery_threshold=recovery_threshold,
            recovery_margin=recovery_margin,
            reference_update_threshold=reference_update_threshold,
            recovery_reference_support_threshold=recovery_reference_support_threshold,
            recovery_reference_support_top_k=recovery_reference_support_top_k,
            recovery_min_track_age_frames=recovery_min_track_age_frames,
            recovery_confirmation_hits=recovery_confirmation_hits,
            recovery_pending_max_age_frames=recovery_pending_max_age_frames,
            recovery_candidates_per_frame=recovery_candidates_per_frame,
        ),
        gallery_enrichment=GalleryEnrichmentConfig(
            post_recovery_stable_frames=post_recovery_stable_frames,
            max_reference_embeddings=gallery_max_reference_embeddings,
            duplicate_similarity_threshold=duplicate_similarity_threshold,
        ),
        reid_quality=ReIDQualityConfig(
            min_track_confidence=min_track_confidence,
            max_edge_truncation_ratio=max_edge_truncation_ratio,
            max_person_overlap_ratio=max_person_overlap_ratio,
            min_frame_edge_margin_ratio=min_frame_edge_margin_ratio,
        ),
        active_identity_guard=ActiveIdentityGuardConfig(
            **active_identity_guard_values
        ),
        vehicle_reid_quality=VehicleReIDQualityConfig(
            min_track_confidence=vehicle_min_track_confidence,
            max_edge_truncation_ratio=vehicle_max_edge_truncation_ratio,
            max_vehicle_overlap_ratio=vehicle_max_overlap_ratio,
            min_frame_edge_margin_ratio=vehicle_edge_margin_ratio,
            min_crop_width=vehicle_min_crop_width,
            min_crop_height=vehicle_min_crop_height,
        ),
        gallery_recognition=GalleryRecognitionConfig(
            enabled=bool(gallery_recognition.get("enabled", True)),
            recognition_interval_frames=recognition_interval_frames,
            min_track_age_frames=min_track_age_frames,
            recognition_threshold=recognition_threshold,
            recognition_margin=recognition_margin,
            confirmation_hits=confirmation_hits,
            recognition_candidates_per_frame=recognition_candidates_per_frame,
            unmatched_retry_interval_frames=unmatched_retry_interval_frames,
        ),
        vehicle_gallery_recognition=VehicleGalleryRecognitionConfig(
            enabled=bool(vehicle_gallery_recognition.get("enabled", True)),
            recognition_interval_frames=vehicle_recognition_interval_frames,
            min_track_age_frames=vehicle_min_track_age_frames,
            recognition_threshold=vehicle_recognition_threshold,
            recognition_margin=vehicle_recognition_margin,
            confirmation_hits=vehicle_confirmation_hits,
            recognition_candidates_per_frame=(
                vehicle_recognition_candidates_per_frame
            ),
            unmatched_retry_interval_frames=vehicle_unmatched_retry_interval_frames,
        ),
        database=DatabaseConfig(path=database_path),
        vehicle_database=VehicleDatabaseConfig(path=vehicle_database_path),
        vehicle_gallery_enrichment=VehicleGalleryEnrichmentConfig(
            post_recovery_stable_frames=vehicle_post_recovery_stable_frames,
            max_reference_embeddings=vehicle_gallery_max_reference_embeddings,
            duplicate_similarity_threshold=vehicle_duplicate_similarity_threshold,
        ),
        vehicle_plate=VehiclePlateConfig(**vehicle_plate_values),
        ui=UIConfig(
            window_name=str(ui.get("window_name", "Person Tracking - MVP-8.2")),
            wait_key_ms=max(1, int(ui.get("wait_key_ms", 1))),
            show_class_name=bool(ui.get("show_class_name", True)),
            show_confidence=bool(ui.get("show_confidence", True)),
            show_unselected_tracks=bool(ui.get("show_unselected_tracks", False)),
            max_display_width=max_display_width,
        ),
        diagnostics=DiagnosticsConfig(
            enabled=bool(diagnostics.get("enabled", True)),
            log_interval_frames=max(
                1, int(diagnostics.get("log_interval_frames", 300))
            ),
        ),
        recognition_log=RecognitionLogConfig(
            path=recognition_log_path,
            max_events=recognition_log_max_events,
        ),
        activity_feed=ActivityFeedConfig(
            max_events=activity_feed_max_events,
            alarm_flash_seconds=activity_feed_alarm_flash_seconds,
            alarm_flash_interval_ms=activity_feed_alarm_flash_interval_ms,
        ),
        replay=ReplayConfig(
            enabled=bool(replay.get("enabled", True)),
            directory=replay_directory,
            segment_minutes=replay_segment_minutes,
            retention_segments=replay_retention_segments,
            codec=replay_codec,
            fallback_fps=replay_fallback_fps,
            queue_size=replay_queue_size,
        ),
    )
