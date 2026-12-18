"""Filtro de suavizado temporal para estabilizar predicciones entre frames."""

from __future__ import annotations

from collections import deque
from typing import Literal

EmotionLabel = Literal["feliz", "triste", "neutral"]


class TemporalSmoother:
    """Promedia probabilidades de los últimos N frames para evitar parpadeos."""

    def __init__(self, window_size: int = 5, no_face_reset_frames: int = 3) -> None:
        self.window_size = max(1, window_size)
        self.no_face_reset_frames = max(1, no_face_reset_frames)
        self._history: deque[dict[str, float]] = deque(maxlen=self.window_size)
        self._no_face_streak = 0

    def update(
        self, probabilities: dict[str, float]
    ) -> tuple[EmotionLabel, float, dict[str, float]]:
        """Registra una nueva predicción y devuelve la emoción suavizada."""
        self._no_face_streak = 0
        self._history.append(probabilities.copy())
        labels: tuple[EmotionLabel, ...] = ("feliz", "triste", "neutral")
        totals = {
            label: sum(frame.get(label, 0.0) for frame in self._history)
            for label in labels if label in probabilities
        }
        total = sum(totals.values()) or 1.0
        emotion = max(totals, key=totals.__getitem__)
        scores = {label: round(value * 100 / total, 1) for label, value in totals.items()}
        return emotion, scores[emotion], scores

    def register_no_face(self) -> None:
        """Limpia el historial tras varios frames consecutivos sin rostro."""
        self._no_face_streak += 1
        if self._no_face_streak >= self.no_face_reset_frames:
            self._history.clear()

    def reset(self) -> None:
        """Reinicia inmediatamente la ventana de suavizado."""
        self._history.clear()
        self._no_face_streak = 0
