"""Atlas SCRFD + ArcFace backend using the shared AscendRuntime."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Sequence

import numpy as np

from .ascend_runtime import AscendModel, AscendRuntime
from .config import FaceIdentityConfig
from .face_identity import (
    FaceDetection,
    FaceObservation,
    _normalize_face_output,
    align_face,
    decode_scrfd_outputs,
    preprocess_arcface,
    preprocess_scrfd_image,
    _person_face_score,
    _restore_detections,
    _sharpness,
)


class AscendFaceBackend:
    """Run both Face OMs through the RuntimeWorker's one ACL context."""

    def __init__(
        self,
        config: FaceIdentityConfig,
        detector_model_path: str | Path,
        recognizer_model_path: str | Path,
        runtime: AscendRuntime,
        *,
        detector_model: AscendModel | None = None,
        recognizer_model: AscendModel | None = None,
    ) -> None:
        self.config = config
        self.runtime = runtime
        self.detector_model = detector_model or runtime.load_model(detector_model_path)
        self.recognizer_model = recognizer_model or runtime.load_model(recognizer_model_path)
        self.detector_calls = 0
        self.recognizer_calls = 0
        self.detector_ms = 0.0
        self.recognizer_ms = 0.0
        self.last_detector_ms = 0.0
        self.last_recognizer_ms = 0.0

    def detect(self, image: np.ndarray) -> list[FaceDetection]:
        self.last_detector_ms = 0.0
        tensor, scale, padding = preprocess_scrfd_image(
            image, self.config.detector_input_size
        )
        started = perf_counter()
        outputs = self.runtime.execute(self.detector_model, [tensor])
        self.last_detector_ms = (perf_counter() - started) * 1000.0
        self.detector_ms += self.last_detector_ms
        self.detector_calls += 1
        detections = decode_scrfd_outputs(
            outputs,
            input_size=self.config.detector_input_size,
            detection_threshold=self.config.detection_threshold,
            nms_threshold=self.config.nms_threshold,
        )
        return _restore_detections(detections, scale, padding, image.shape[:2])

    def extract_aligned(self, image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        self.last_recognizer_ms = 0.0
        started = perf_counter()
        outputs = self.runtime.execute(
            self.recognizer_model,
            [preprocess_arcface(align_face(image, landmarks))],
        )
        self.last_recognizer_ms = (perf_counter() - started) * 1000.0
        self.recognizer_ms += self.last_recognizer_ms
        self.recognizer_calls += 1
        if not outputs:
            raise ValueError("ArcFace OM returned no output")
        return _normalize_face_output(outputs[0])

    def extract_best_from_person_crop(
        self,
        image: np.ndarray,
        *,
        track_id: int | None = None,
        frame_index: int | None = None,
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
        if len(ranked) > 1 and _person_face_score(ranked[0], width, height) - _person_face_score(ranked[1], width, height) < 0.03:
            return None
        return self._observation(image, ranked[0], track_id, frame_index)

    def extract_faces_from_external_image(self, image: np.ndarray) -> list[FaceObservation]:
        return [self._observation(image, d, None, None) for d in self._valid_detections(image)]

    def _valid_detections(self, image: np.ndarray) -> list[FaceDetection]:
        result: list[FaceDetection] = []
        for detection in self.detect(image):
            x1, y1, x2, y2 = detection.bbox
            if x2 - x1 < self.config.min_face_width or y2 - y1 < self.config.min_face_height:
                continue
            x1i, y1i = max(0, int(x1)), max(0, int(y1))
            x2i, y2i = min(image.shape[1], int(np.ceil(x2))), min(image.shape[0], int(np.ceil(y2)))
            if x2i <= x1i or y2i <= y1i:
                continue
            sharpness = _sharpness(image[y1i:y2i, x1i:x2i])
            if sharpness >= self.config.min_sharpness:
                result.append(detection)
        return result

    def _observation(self, image, detection, track_id, frame_index) -> FaceObservation:
        x1, y1, x2, y2 = detection.bbox
        x1i, y1i = max(0, int(x1)), max(0, int(y1))
        x2i, y2i = min(image.shape[1], int(np.ceil(x2))), min(image.shape[0], int(np.ceil(y2)))
        return FaceObservation(
            track_id=track_id,
            frame_index=frame_index,
            bbox=detection.bbox,
            landmarks=detection.landmarks.copy(),
            detection_confidence=detection.confidence,
            sharpness=_sharpness(image[y1i:y2i, x1i:x2i]),
            embedding=self.extract_aligned(image, detection.landmarks),
        )

