"""Configuración centralizada del servidor de inferencia de emociones."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_DIR / ".env")


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "si", "on"}


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        path = (BACKEND_DIR / path).resolve()
    return path


@dataclass(slots=True)
class Settings:
    """Parámetros de carga del modelo, preprocesamiento y servidor WebSocket."""

    emotion_model_path: Path = field(
        default_factory=lambda: _resolve_path(
            os.getenv("EMOTION_MODEL_PATH", "./models/emotion-ferplus-8.onnx")
        )
    )
    emotion_model_framework: Literal["onnx", "pytorch", "sklearn", "keras"] = field(
        default_factory=lambda: os.getenv("EMOTION_MODEL_FRAMEWORK", "onnx").strip().lower()  # type: ignore[return-value]
    )
    emotion_model_mode: Literal["ferplus8", "binary"] = field(
        default_factory=lambda: os.getenv("EMOTION_MODEL_MODE", "ferplus8").strip().lower()  # type: ignore[return-value]
    )

    # Parámetros por defecto de emotion-ferplus-8.onnx:
    # entrada (1, 1, 64, 64) en escala de grises con valores [0, 255] float32.
    input_width: int = field(
        default_factory=lambda: int(os.getenv("EMOTION_INPUT_WIDTH", "64"))
    )
    input_height: int = field(
        default_factory=lambda: int(os.getenv("EMOTION_INPUT_HEIGHT", "64"))
    )
    color_mode: Literal["grayscale", "rgb"] = field(
        default_factory=lambda: os.getenv("EMOTION_COLOR_MODE", "grayscale").strip().lower()  # type: ignore[return-value]
    )
    normalize_01: bool = field(
        default_factory=lambda: _parse_bool(os.getenv("EMOTION_NORMALIZE_01"), False)
    )
    channel_first: bool = field(
        default_factory=lambda: _parse_bool(os.getenv("EMOTION_CHANNEL_FIRST"), True)
    )

    # Mapa de clases para modelos binarios propios (ej. {0: "Triste", 1: "Feliz"})
    class_map: dict[int, Literal["triste", "feliz"]] = field(
        default_factory=lambda: {0: "triste", 1: "feliz"}
    )

    # Detector facial OpenCV
    face_detector: Literal["yunet", "haar"] = field(
        default_factory=lambda: os.getenv("FACE_DETECTOR", "yunet").strip().lower()  # type: ignore[return-value]
    )
    yunet_model_path: Path = field(
        default_factory=lambda: _resolve_path(
            os.getenv("YUNET_MODEL_PATH", "./models/face_detection_yunet_2023mar.onnx")
        )
    )

    sadness_bias: float = field(
        default_factory=lambda: max(0.0, float(os.getenv("SADNESS_BIAS", "2.5")))
    )

    # Suavizado temporal
    smoothing_window: int = field(
        default_factory=lambda: max(1, int(os.getenv("SMOOTHING_WINDOW", "5")))
    )

    # Orígenes CORS permitidos
    cors_origins: list[str] = field(
        default_factory=lambda: [
            origin.strip()
            for origin in os.getenv(
                "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
            ).split(",")
            if origin.strip()
        ]
    )


def get_settings() -> Settings:
    """Construye una instancia actualizada de Settings."""
    return Settings()
