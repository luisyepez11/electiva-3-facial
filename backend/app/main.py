"""Servidor FastAPI + WebSockets para detección facial y clasificación de emociones."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from contextlib import asynccontextmanager
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .config import Settings, get_settings
from .face_detector import FaceDetector
from .model_loader import EmotionClassifier
from .preprocessing import crop_face_roi
from .smoother import TemporalSmoother


MAX_FRAME_BYTES = 5 * 1024 * 1024


def _decode_frame_bytes(raw_bytes: bytes) -> np.ndarray | None:
    if not raw_bytes or len(raw_bytes) > MAX_FRAME_BYTES:
        return None
    np_buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    return cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)


def _decode_base64_frame(payload: str) -> np.ndarray | None:
    encoded = payload.strip()
    if "," in encoded and encoded.startswith("data:"):
        encoded = encoded.split(",", 1)[1]
    try:
        raw_bytes = base64.b64decode(encoded, validate=False)
    except Exception:
        return None
    return _decode_frame_bytes(raw_bytes)


def _process_frame_sync(
    frame_bgr: np.ndarray,
    detector: FaceDetector,
    classifier: EmotionClassifier,
    smoother: TemporalSmoother,
) -> dict[str, Any]:
    start = time.perf_counter()
    detection = detector.detect_primary_face(frame_bgr)

    if detection is None:
        smoother.register_no_face()
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return {
            "face_detected": False,
            "bbox": None,
            "emotion": None,
            "confidence": 0,
            "inference_ms": elapsed_ms,
            "scores": None,
        }

    face_roi = crop_face_roi(frame_bgr, detection.bbox_px, margin_ratio=0.12)
    probabilities = classifier.predict_probabilities(face_roi)
    emotion, confidence, scores = smoother.update(probabilities)
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

    return {
        "face_detected": True,
        "bbox": detection.bbox_norm,
        "emotion": emotion,
        "confidence": confidence,
        "inference_ms": elapsed_ms,
        "scores": scores,
    }


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construye la aplicación FastAPI cargando los modelos una sola vez al inicio."""
    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        detector = FaceDetector(
            backend=app_settings.face_detector,
            yunet_model_path=app_settings.yunet_model_path,
        )
        classifier = EmotionClassifier(app_settings)
        fastapi_app.state.settings = app_settings
        fastapi_app.state.detector = detector
        fastapi_app.state.classifier = classifier
        yield

    fastapi_app = FastAPI(
        title="EmotionVision API",
        description="Puente de inferencia ligero en tiempo real con OpenCV + ONNX Runtime.",
        version="1.0.0",
        lifespan=lifespan,
    )

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @fastapi_app.get("/health")
    async def health_check() -> dict[str, Any]:
        detector: FaceDetector | None = getattr(fastapi_app.state, "detector", None)
        classifier: EmotionClassifier | None = getattr(fastapi_app.state, "classifier", None)
        return {
            "status": "ok" if detector is not None and classifier is not None else "initializing",
            "model_loaded": classifier is not None,
            "framework": app_settings.emotion_model_framework,
            "mode": app_settings.emotion_model_mode,
            "detector": detector.active_backend if detector is not None else None,
            "model_path": app_settings.emotion_model_path.name,
            "smoothing_window": app_settings.smoothing_window,
        }

    @fastapi_app.websocket("/ws/emotion")
    async def emotion_websocket(websocket: WebSocket) -> None:
        await websocket.accept()
        detector: FaceDetector = fastapi_app.state.detector
        classifier: EmotionClassifier = fastapi_app.state.classifier
        smoother = TemporalSmoother(window_size=app_settings.smoothing_window)

        def _handle_text_message(raw_text: str) -> dict[str, Any] | None:
            if len(raw_text) > MAX_FRAME_BYTES * 2:
                return None

            frame_bgr: np.ndarray | None = None
            if raw_text.lstrip().startswith("{"):
                try:
                    data = json.loads(raw_text)
                except json.JSONDecodeError:
                    return None
                if isinstance(data, dict) and data.get("action") == "reset":
                    smoother.reset()
                    return {"type": "reset", "ok": True}
                frame_field = data.get("frame") if isinstance(data, dict) else None
                if isinstance(frame_field, str):
                    frame_bgr = _decode_base64_frame(frame_field)
            else:
                frame_bgr = _decode_base64_frame(raw_text)

            if frame_bgr is None:
                return None
            return _process_frame_sync(frame_bgr, detector, classifier, smoother)

        def _handle_binary_message(raw_bytes: bytes) -> dict[str, Any] | None:
            frame_bgr = _decode_frame_bytes(raw_bytes)
            if frame_bgr is None:
                return None
            return _process_frame_sync(frame_bgr, detector, classifier, smoother)

        try:
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    break

                result: dict[str, Any] | None = None
                if message.get("text") is not None:
                    result = await asyncio.to_thread(_handle_text_message, message["text"])
                elif message.get("bytes") is not None:
                    result = await asyncio.to_thread(_handle_binary_message, message["bytes"])

                if result is None:
                    await websocket.send_json(
                        {
                            "face_detected": False,
                            "bbox": None,
                            "emotion": None,
                            "confidence": 0,
                            "error": "Frame inválido o corrupto",
                        }
                    )
                    continue

                await websocket.send_json(result)
        except (WebSocketDisconnect, RuntimeError):
            return

    return fastapi_app


app = create_app()
