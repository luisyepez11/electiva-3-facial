"""Detección facial con OpenCV (YuNet DNN principal + Haar Cascade respaldo)."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class FaceDetection:
    """Resultado de detección del rostro principal."""

    bbox_px: tuple[int, int, int, int]
    bbox_norm: dict[str, float]
    score: float


class FaceDetector:
    """Detector facial estable y rápido sobre frames BGR de OpenCV.

    Usa YuNet (`cv2.FaceDetectorYN_create`) por defecto debido a su estabilidad
    ante rotaciones leves e iluminación variable, con fallback automático a
    `haarcascade_frontalface_default.xml` si YuNet no está disponible.
    """

    def __init__(
        self,
        backend: Literal["yunet", "haar"] = "yunet",
        yunet_model_path: Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._yunet: cv2.FaceDetectorYN | None = None
        self._yunet_input_size: tuple[int, int] | None = None
        self._haar: cv2.CascadeClassifier | None = None
        self.active_backend: str = "haar"

        if backend == "yunet" and yunet_model_path and yunet_model_path.exists():
            try:
                self._yunet = cv2.FaceDetectorYN_create(
                    model=str(yunet_model_path),
                    config="",
                    input_size=(320, 320),
                    score_threshold=0.65,
                    nms_threshold=0.30,
                    top_k=5000,
                )
                self.active_backend = "yunet"
                return
            except cv2.error:
                self._yunet = None

        if not hasattr(cv2, "CascadeClassifier"):
            raise RuntimeError(
                "Haar Cascade no está disponible en OpenCV "
                f"{cv2.__version__}. Usa FACE_DETECTOR=yunet con el modelo descargado "
                "o instala opencv-python<5."
            )

        haar_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(str(haar_path))
        if cascade.empty():
            raise RuntimeError(f"No se pudo cargar Haar Cascade en {haar_path}")
        self._haar = cascade
        self.active_backend = "haar"

    def detect_primary_face(self, frame_bgr: np.ndarray) -> FaceDetection | None:
        """Detecta el rostro de mayor área en el frame y normaliza sus coordenadas."""
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        frame_h, frame_w = frame_bgr.shape[:2]
        if frame_h <= 0 or frame_w <= 0:
            return None

        if self._yunet is not None:
            return self._detect_with_yunet(frame_bgr, frame_w, frame_h)
        return self._detect_with_haar(frame_bgr, frame_w, frame_h)

    def _detect_with_yunet(
        self,
        frame_bgr: np.ndarray,
        frame_w: int,
        frame_h: int,
    ) -> FaceDetection | None:
        assert self._yunet is not None
        with self._lock:
            if self._yunet_input_size != (frame_w, frame_h):
                self._yunet.setInputSize((frame_w, frame_h))
                self._yunet_input_size = (frame_w, frame_h)
            _, faces = self._yunet.detect(frame_bgr)

        if faces is None or len(faces) == 0:
            return None

        # Seleccionar el rostro de mayor área en pantalla
        best_face = max(faces, key=lambda f: max(0.0, float(f[2])) * max(0.0, float(f[3])))
        raw_x, raw_y, raw_w, raw_h = [float(v) for v in best_face[:4]]
        score = float(best_face[-1])

        return self._build_detection(raw_x, raw_y, raw_w, raw_h, frame_w, frame_h, score)

    def _detect_with_haar(
        self,
        frame_bgr: np.ndarray,
        frame_w: int,
        frame_h: int,
    ) -> FaceDetection | None:
        assert self._haar is not None
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        with self._lock:
            faces = self._haar.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60),
            )

        if len(faces) == 0:
            return None

        x, y, w, h = max(faces, key=lambda box: int(box[2]) * int(box[3]))
        return self._build_detection(float(x), float(y), float(w), float(h), frame_w, frame_h, 0.9)

    @staticmethod
    def _build_detection(
        raw_x: float,
        raw_y: float,
        raw_w: float,
        raw_h: float,
        frame_w: int,
        frame_h: int,
        score: float,
    ) -> FaceDetection | None:
        x1 = max(0, int(round(raw_x)))
        y1 = max(0, int(round(raw_y)))
        x2 = min(frame_w, int(round(raw_x + raw_w)))
        y2 = min(frame_h, int(round(raw_y + raw_h)))

        clamped_w = x2 - x1
        clamped_h = y2 - y1
        if clamped_w < 20 or clamped_h < 20:
            return None

        bbox_norm = {
            "x": round(x1 / frame_w, 5),
            "y": round(y1 / frame_h, 5),
            "w": round(clamped_w / frame_w, 5),
            "h": round(clamped_h / frame_h, 5),
        }
        return FaceDetection(
            bbox_px=(x1, y1, clamped_w, clamped_h),
            bbox_norm=bbox_norm,
            score=score,
        )
