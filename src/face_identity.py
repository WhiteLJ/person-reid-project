"""SCRFD + ArcFace Face identity primitives.

The module deliberately contains no Torch, InsightFace, or GUI dependency.  It
owns only model-independent preprocessing/postprocessing and a small ONNX
Runtime backend; the Atlas implementation reuses the same functions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import cv2
import numpy as np

from .config import FaceIdentityConfig
from .gallery_snapshot import crop_track_from_frame


ARC_FACE_TEMPLATE = np.asarray(
    (
        (38.2946, 51.6963),
        (73.5318, 51.5014),
        (56.0252, 71.7366),
        (41.5493, 92.3655),
        (70.7299, 92.2041),
    ),
    dtype=np.float32,
)


@dataclass(frozen=True)
class FaceDetection:
    bbox: tuple[float, float, float, float]
    landmarks: np.ndarray
    confidence: float


@dataclass(frozen=True)
class FaceObservation:
    track_id: int | None
    frame_index: int | None
    bbox: tuple[float, float, float, float]
    landmarks: np.ndarray
    detection_confidence: float
    sharpness: float
    embedding: np.ndarray


def preprocess_scrfd_image(
    image: np.ndarray,
    input_size: int = 320,
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Letterbox BGR image to the fixed SCRFD NCHW input."""

    _validate_image(image)
    if input_size < 1:
        raise ValueError("SCRFD input_size must be positive")
    height, width = image.shape[:2]
    scale = min(input_size / float(width), input_size / float(height))
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((input_size, input_size, 3), dtype=np.uint8)
    pad_x = (input_size - resized_width) // 2
    pad_y = (input_size - resized_height) // 2
    canvas[pad_y : pad_y + resized_height, pad_x : pad_x + resized_width] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32)
    tensor = np.ascontiguousarray(((rgb - 127.5) / 128.0).transpose(2, 0, 1)[None], dtype=np.float32)
    return tensor, scale, (pad_x, pad_y)


def preprocess_arcface(aligned_bgr: np.ndarray) -> np.ndarray:
    """Prepare one aligned 112x112 BGR crop for ArcFace."""

    _validate_image(aligned_bgr)
    if aligned_bgr.shape[:2] != (112, 112):
        aligned_bgr = cv2.resize(aligned_bgr, (112, 112), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    tensor = ((rgb - 127.5) / 127.5).transpose(2, 0, 1)[None]
    return np.ascontiguousarray(tensor, dtype=np.float32)


def align_face(image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Similarity-align SCRFD's five landmarks to ArcFace's template."""

    _validate_image(image)
    points = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        raise ValueError("face landmarks must have shape (5, 2)")
    transform, _ = cv2.estimateAffinePartial2D(
        points,
        ARC_FACE_TEMPLATE,
        method=cv2.LMEDS,
    )
    if transform is None or transform.shape != (2, 3):
        raise ValueError("failed to estimate ArcFace alignment transform")
    aligned = cv2.warpAffine(
        image,
        transform,
        (112, 112),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if aligned.size == 0:
        raise ValueError("aligned face is empty")
    return np.ascontiguousarray(aligned)


def decode_scrfd_outputs(
    outputs: Sequence[np.ndarray],
    *,
    input_size: int = 320,
    detection_threshold: float = 0.60,
    nms_threshold: float = 0.40,
) -> list[FaceDetection]:
    """Decode the project's nine SCRFD outputs in score/box/kps order."""

    if len(outputs) != 9:
        raise ValueError(f"SCRFD expects 9 outputs, received {len(outputs)}")
    score_outputs = [np.asarray(value, dtype=np.float32) for value in outputs[:3]]
    box_outputs = [np.asarray(value, dtype=np.float32) for value in outputs[3:6]]
    landmark_outputs = [np.asarray(value, dtype=np.float32) for value in outputs[6:9]]
    strides = (8, 16, 32)
    detections: list[FaceDetection] = []
    for stride, scores_raw, boxes_raw, landmarks_raw in zip(
        strides, score_outputs, box_outputs, landmark_outputs
    ):
        scores = scores_raw.reshape(-1)
        boxes = boxes_raw.reshape(-1, 4)
        landmarks = landmarks_raw.reshape(-1, 10)
        grid = input_size // stride
        grid_points = grid * grid
        if grid_points <= 0 or scores.size % grid_points != 0:
            raise ValueError(
                f"invalid SCRFD stride-{stride} output shapes: "
                f"scores={scores_raw.shape} boxes={boxes_raw.shape} "
                f"landmarks={landmarks_raw.shape}"
            )
        anchors = scores.size // grid_points
        if boxes.shape[0] != scores.size or landmarks.shape[0] != scores.size:
            raise ValueError("SCRFD score/box/landmark output counts differ")
        centers = np.asarray(
            [
                # SCRFD/InsightFace anchor centers are grid origins.  The
                # project models are exported with the same convention; do
                # not apply a half-stride offset here.
                (x * stride, y * stride)
                for y in range(grid)
                for x in range(grid)
                for _ in range(anchors)
            ],
            dtype=np.float32,
        )
        if centers.shape[0] != scores.size:
            raise ValueError("SCRFD anchor count does not match output count")
        valid = np.flatnonzero(scores >= detection_threshold)
        for index in valid:
            cx, cy = centers[index]
            left, top, right, bottom = boxes[index] * stride
            x1, y1 = float(cx - left), float(cy - top)
            x2, y2 = float(cx + right), float(cy + bottom)
            kps = landmarks[index].reshape(5, 2) * stride
            kps[:, 0] += cx
            kps[:, 1] += cy
            detections.append(
                FaceDetection(
                    bbox=(x1, y1, x2, y2),
                    landmarks=kps.astype(np.float32, copy=True),
                    confidence=float(scores[index]),
                )
            )
    if not detections:
        return []
    boxes = [
        [d.bbox[0], d.bbox[1], d.bbox[2] - d.bbox[0], d.bbox[3] - d.bbox[1]]
        for d in detections
    ]
    indices = cv2.dnn.NMSBoxes(
        boxes,
        [d.confidence for d in detections],
        float(detection_threshold),
        float(nms_threshold),
    )
    selected = np.asarray(indices).reshape(-1).tolist() if len(indices) else []
    return [detections[int(index)] for index in selected]


class OnnxFaceBackend:
    """CPU ONNX Runtime implementation used by the PC backend."""

    def __init__(self, config: FaceIdentityConfig) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("Face ONNX backend requires onnxruntime") from exc
        self.config = config
        detector_path = Path(config.detector_onnx)
        recognizer_path = Path(config.recognizer_onnx)
        if not detector_path.is_file():
            raise FileNotFoundError(f"Face detector ONNX not found: {detector_path}")
        if not recognizer_path.is_file():
            raise FileNotFoundError(f"Face recognizer ONNX not found: {recognizer_path}")
        self.detector = ort.InferenceSession(str(detector_path), providers=["CPUExecutionProvider"])
        self.recognizer = ort.InferenceSession(str(recognizer_path), providers=["CPUExecutionProvider"])
        self.detector_ms = 0.0
        self.recognizer_ms = 0.0
        self.last_detector_ms = 0.0
        self.last_recognizer_ms = 0.0
        self.detector_calls = 0
        self.recognizer_calls = 0

    def _run_detector(self, tensor: np.ndarray) -> Sequence[np.ndarray]:
        name = self.detector.get_inputs()[0].name
        return self.detector.run(None, {name: tensor})

    def _run_recognizer(self, tensor: np.ndarray) -> np.ndarray:
        name = self.recognizer.get_inputs()[0].name
        values = self.recognizer.run(None, {name: tensor})
        if not values:
            raise ValueError("ArcFace ONNX returned no output")
        return _normalize_face_output(values[0])

    def detect(self, image: np.ndarray) -> list[FaceDetection]:
        self.last_detector_ms = 0.0
        tensor, scale, padding = preprocess_scrfd_image(
            image, self.config.detector_input_size
        )
        started = perf_counter()
        detections = decode_scrfd_outputs(
            self._run_detector(tensor),
            input_size=self.config.detector_input_size,
            detection_threshold=self.config.detection_threshold,
            nms_threshold=self.config.nms_threshold,
        )
        self.last_detector_ms = (perf_counter() - started) * 1000.0
        self.detector_ms += self.last_detector_ms
        self.detector_calls += 1
        return _restore_detections(detections, scale, padding, image.shape[:2])

    def extract_aligned(self, image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        self.last_recognizer_ms = 0.0
        started = perf_counter()
        embedding = self._run_recognizer(preprocess_arcface(align_face(image, landmarks)))
        self.last_recognizer_ms = (perf_counter() - started) * 1000.0
        self.recognizer_ms += self.last_recognizer_ms
        self.recognizer_calls += 1
        return embedding

    def extract_best_from_person_crop(
        self, image: np.ndarray, *, track_id: int | None = None, frame_index: int | None = None
    ) -> FaceObservation | None:
        detections = self._valid_detections(image)
        if not detections:
            return None
        height, width = image.shape[:2]
        ranked = sorted(
            detections,
            key=lambda detection: _person_face_score(detection, width, height),
            reverse=True,
        )
        detection = ranked[0]
        if len(ranked) > 1 and _person_face_score(ranked[0], width, height) - _person_face_score(ranked[1], width, height) < 0.03:
            return None
        return self._observation(image, detection, track_id, frame_index)

    def extract_faces_from_external_image(
        self, image: np.ndarray
    ) -> list[FaceObservation]:
        return [self._observation(image, detection, None, None) for detection in self._valid_detections(image)]

    def _valid_detections(self, image: np.ndarray) -> list[FaceDetection]:
        height, width = image.shape[:2]
        result: list[FaceDetection] = []
        for detection in self.detect(image):
            x1, y1, x2, y2 = detection.bbox
            if x2 - x1 < self.config.min_face_width or y2 - y1 < self.config.min_face_height:
                continue
            x1i, y1i = max(0, int(x1)), max(0, int(y1))
            x2i, y2i = min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))
            if x2i <= x1i or y2i <= y1i:
                continue
            sharpness = _sharpness(image[y1i:y2i, x1i:x2i])
            if sharpness < self.config.min_sharpness:
                continue
            result.append(detection)
        return result

    def _observation(
        self,
        image: np.ndarray,
        detection: FaceDetection,
        track_id: int | None,
        frame_index: int | None,
    ) -> FaceObservation:
        x1, y1, x2, y2 = detection.bbox
        x1i, y1i = max(0, int(x1)), max(0, int(y1))
        x2i, y2i = min(image.shape[1], int(np.ceil(x2))), min(image.shape[0], int(np.ceil(y2)))
        sharpness = _sharpness(image[y1i:y2i, x1i:x2i])
        return FaceObservation(
            track_id=track_id,
            frame_index=frame_index,
            bbox=detection.bbox,
            landmarks=detection.landmarks.copy(),
            detection_confidence=detection.confidence,
            sharpness=sharpness,
            embedding=self.extract_aligned(image, detection.landmarks),
        )


def _normalize_face_output(output: Any) -> np.ndarray:
    array = np.asarray(output, dtype=np.float32).reshape(-1)
    if array.shape != (512,) or not np.isfinite(array).all():
        raise ValueError(f"ArcFace output must be finite shape (512,), got {array.shape}")
    norm = float(np.linalg.norm(array))
    if norm <= np.finfo(np.float32).eps:
        raise ValueError("ArcFace output is a zero vector")
    return np.asarray(array / norm, dtype=np.float32)


def _restore_detections(
    detections: Sequence[FaceDetection],
    scale: float,
    padding: tuple[int, int],
    image_shape: tuple[int, int],
) -> list[FaceDetection]:
    if scale <= 0.0:
        raise ValueError("SCRFD scale must be positive")
    height, width = image_shape
    pad_x, pad_y = padding
    restored: list[FaceDetection] = []
    for detection in detections:
        x1, y1, x2, y2 = detection.bbox
        bbox = (
            max(0.0, min(float(width), (x1 - pad_x) / scale)),
            max(0.0, min(float(height), (y1 - pad_y) / scale)),
            max(0.0, min(float(width), (x2 - pad_x) / scale)),
            max(0.0, min(float(height), (y2 - pad_y) / scale)),
        )
        landmarks = detection.landmarks.copy()
        landmarks[:, 0] = np.clip((landmarks[:, 0] - pad_x) / scale, 0.0, width)
        landmarks[:, 1] = np.clip((landmarks[:, 1] - pad_y) / scale, 0.0, height)
        restored.append(FaceDetection(bbox, landmarks, detection.confidence))
    return restored


def _person_face_score(detection: FaceDetection, width: int, height: int) -> float:
    x1, y1, x2, y2 = detection.bbox
    center_x = ((x1 + x2) * 0.5) / max(1.0, width)
    center_y = ((y1 + y2) * 0.5) / max(1.0, height)
    return float(detection.confidence + 0.15 * (1.0 - abs(center_x - 0.5)) + 0.10 * (1.0 - center_y))


def _sharpness(image: np.ndarray) -> float:
    if image.size == 0:
        return 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a non-empty BGR HxWx3 ndarray")
    if image.shape[0] <= 0 or image.shape[1] <= 0 or image.size == 0:
        raise ValueError("image must be non-empty")
    if not np.isfinite(image).all():
        raise ValueError("image contains non-finite values")


def crop_person_face_roi(
    frame: np.ndarray,
    person_bbox: Sequence[float],
    top_ratio: float,
) -> np.ndarray:
    """Crop the same upper-person ROI used by live and manual Face paths."""

    if not np.isfinite(float(top_ratio)) or not 0.0 < float(top_ratio) <= 1.0:
        raise ValueError("top_ratio must be in (0, 1]")
    person_crop = crop_track_from_frame(frame, person_bbox)
    top_height = max(1, int(round(person_crop.shape[0] * float(top_ratio))))
    roi = person_crop[:top_height]
    _validate_image(roi)
    return roi

