"""Pruebas automatizadas del pipeline backend (preprocesamiento, detector, modelo y WS)."""

from __future__ import annotations

import base64
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import Settings, get_settings  # noqa: E402
from app.face_detector import FaceDetector  # noqa: E402
from app.main import create_app  # noqa: E402
from app.model_loader import EmotionClassifier  # noqa: E402
from app.preprocessing import crop_face_roi, preprocess_face  # noqa: E402
from app.smoother import TemporalSmoother  # noqa: E402


def _make_synthetic_jpeg_data_url(width: int = 320, height: int = 240) -> str:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.circle(img, (width // 2, height // 2), 60, (200, 180, 160), -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def test_preprocess_face_ferplus_defaults() -> None:
    settings = get_settings()
    dummy_roi = np.full((120, 100, 3), 128, dtype=np.uint8)

    tensor = preprocess_face(dummy_roi, settings)
    assert tensor.shape == (1, 1, 64, 64)
    assert tensor.dtype == np.float32
    assert np.isclose(float(tensor.mean()), 128.0, atol=1.0)


def test_preprocess_face_custom_rgb_normalized_nhwc() -> None:
    settings = Settings(
        input_width=48,
        input_height=48,
        color_mode="rgb",
        normalize_01=True,
        channel_first=False,
    )
    # BGR con canal R=255, G=0, B=0
    bgr = np.zeros((96, 96, 3), dtype=np.uint8)
    bgr[:, :, 2] = 255

    tensor = preprocess_face(bgr, settings)
    assert tensor.shape == (1, 48, 48, 3)
    assert tensor.dtype == np.float32
    assert float(tensor.min()) >= 0.0
    assert float(tensor.max()) <= 1.0
    # En RGB el primer canal debe ser ~1.0
    assert np.isclose(float(tensor[0, 0, 0, 0]), 1.0, atol=1e-5)


def test_crop_face_roi_clamps_safely() -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    roi = crop_face_roi(frame, (0, 0, 40, 40), margin_ratio=0.2)
    assert roi.shape == (48, 48, 3)


def test_temporal_smoother_stability_and_reset() -> None:
    smoother = TemporalSmoother(window_size=5, no_face_reset_frames=3)

    # 3 frames fuertemente felices
    for _ in range(3):
        emotion, conf, scores = smoother.update({"feliz": 0.9, "triste": 0.1})
    assert emotion == "feliz"
    assert conf == 90.0
    assert scores["feliz"] == 90.0

    # Un único frame ruidoso triste no debe causar parpadeo inmediato
    emotion, _, _ = smoother.update({"feliz": 0.3, "triste": 0.7})
    assert emotion == "feliz"

    # Tras 3 frames sin rostro, el historial se limpia
    smoother.register_no_face()
    smoother.register_no_face()
    smoother.register_no_face()

    emotion, conf, _ = smoother.update({"feliz": 0.15, "triste": 0.85})
    assert emotion == "triste"
    assert conf == 85.0


def test_onnx_emotion_classifier_loads_and_predicts() -> None:
    settings = get_settings()
    classifier = EmotionClassifier(settings)
    roi = np.random.randint(0, 255, size=(90, 90, 3), dtype=np.uint8)

    probs = classifier.predict_probabilities(roi)
    assert set(probs.keys()) == {"triste", "feliz", "neutral"}
    assert 0.0 <= probs["triste"] <= 1.0
    assert 0.0 <= probs["feliz"] <= 1.0
    assert np.isclose(sum(probs.values()), 1.0, atol=1e-5)


def test_face_detector_yunet_and_haar() -> None:
    settings = get_settings()
    yunet_detector = FaceDetector(backend="yunet", yunet_model_path=settings.yunet_model_path)
    assert yunet_detector.active_backend == "yunet"
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    assert yunet_detector.detect_primary_face(blank) is None

    if not hasattr(cv2, "CascadeClassifier"):
        with pytest.raises(RuntimeError):
            FaceDetector(backend="haar")
        return

    haar_detector = FaceDetector(backend="haar")
    assert haar_detector.active_backend == "haar"
    assert haar_detector.detect_primary_face(blank) is None


def test_fastapi_health_and_websocket_roundtrip() -> None:
    app = create_app(get_settings())
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["framework"] == "onnx"
        assert body["detector"] == "yunet"

        data_url = _make_synthetic_jpeg_data_url()
        with client.websocket_connect("/ws/emotion") as ws:
            ws.send_json({"frame": data_url})
            payload = ws.receive_json()
            assert "face_detected" in payload
            assert "bbox" in payload
            assert "emotion" in payload
            assert "confidence" in payload
            assert payload["face_detected"] is False
            assert payload["bbox"] is None
            assert payload["emotion"] is None
            assert payload["confidence"] == 0


def test_websocket_binary_frame_and_reset() -> None:
    app = create_app(get_settings())
    with TestClient(app) as client:
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        assert ok

        with client.websocket_connect("/ws/emotion") as ws:
            ws.send_bytes(buf.tobytes())
            payload = ws.receive_json()
            assert payload["face_detected"] is False
            assert "error" not in payload

            ws.send_json({"action": "reset"})
            assert ws.receive_json() == {"type": "reset", "ok": True}

            ws.send_text("esto-no-es-una-imagen")
            payload = ws.receive_json()
            assert payload["face_detected"] is False
            assert "error" in payload


def test_ferplus_neutral_triste_neutral(monkeypatch):
    monkeypatch.setattr(EmotionClassifier, "_load_model", lambda self: None)
    classifier = EmotionClassifier(Settings(sadness_bias=1.0))
    smoother = TemporalSmoother(window_size=5)
    roi = np.zeros((64, 64, 3), dtype=np.uint8)

    def frame(neutral, feliz, triste):
        logits = np.array([neutral, feliz, 9, triste, 0, 0, 0, 0])
        monkeypatch.setattr(classifier, "_run_raw_inference", lambda tensor: logits)
        return smoother.update(classifier.predict_probabilities(roi))[0]

    for _ in range(5):
        assert frame(5, 0, 1) == "neutral"
    assert frame(3, 0, 2.5) == "neutral"
    for _ in range(4):
        state = frame(3, 0, 2.5)
    assert state == "triste"
    for _ in range(5):
        state = frame(5, 0, 1)
    assert state == "neutral"
    smoother.reset()
    assert frame(2, 3, 2.9) == "feliz"
    classifier.settings.sadness_bias = 0
    smoother.reset()
    assert frame(3, 0, 2.5) == "neutral"
