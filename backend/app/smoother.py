"""Filtro de suavizado temporal para estabilizar predicciones entre frames."""

from __future__ import annotations

from collections import deque
from typing import Literal

EmotionLabel = Literal["feliz", "triste"]


class TemporalSmoother:
    """Promedia probabilidades de los últimos N frames para evitar parpadeos."""

    def __init__(self, window_size: int = 5, no_face_reset_frames: int = 3) -> None:
        self.window_size = max(1, window_size)
        self.no_face_reset_frames = max(1, no_face_reset_frames)
        self._history: deque[tuple[float, float]] = deque(maxlen=self.window_size)
        self._no_face_streak = 0

    def update(
        self, probabilities: dict[str, float]
    ) -> tuple[EmotionLabel, float, dict[str, float]]:
        """Registra una nueva predicción y devuelve la emoción suavizada."""
        self._no_face_streak = 0
        p_triste = float(probabilities.get("triste", 0.0))
        p_feliz = float(probabilities.get("feliz", 0.0))
        self._history.append((p_triste, p_feliz))

        count = len(self._history)
        avg_triste = sum(item[0] for item in self._history) / count
        avg_feliz = sum(item[1] for item in self._history) / count

        total = avg_triste + avg_feliz
        if total > 0:
            avg_triste /= total
            avg_feliz /= total

        if avg_feliz >= avg_triste:
            emotion: EmotionLabel = "feliz"
            confidence = round(avg_feliz * 100.0, 1)
        else:
            emotion = "triste"
            confidence = round(avg_triste * 100.0, 1)

        scores = {
            "feliz": round(avg_feliz * 100.0, 1),
            "triste": round(avg_triste * 100.0, 1),
        }
        return emotion, confidence, scores

    def register_no_face(self) -> None:
        """Limpia el historial tras varios frames consecutivos sin rostro."""
        self._no_face_streak += 1
        if self._no_face_streak >= self.no_face_reset_frames:
            self._history.clear()

    def reset(self) -> None:
        """Reinicia inmediatamente la ventana de suavizado."""
        self._history.clear()
        self._no_face_streak = 0
