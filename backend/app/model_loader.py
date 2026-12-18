"""Carga única en memoria y ejecución de inferencia del modelo de emociones."""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import Settings
from .preprocessing import preprocess_face

# Índices de salida del modelo emotion-ferplus-8.onnx:
# 0: neutral, 1: happiness, 2: surprise, 3: sadness,
# 4: anger, 5: disgust, 6: fear, 7: contempt
_FERPLUS_NEUTRAL_IDX = 0
_FERPLUS_HAPPINESS_IDX = 1
_FERPLUS_SADNESS_IDX = 3


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp_vals = np.exp(shifted)
    total = np.sum(exp_vals)
    if total <= 0:
        return np.full_like(logits, 1.0 / len(logits), dtype=np.float32)
    return (exp_vals / total).astype(np.float32)


def _sigmoid(value: float) -> float:
    clipped = float(np.clip(value, -50.0, 50.0))
    return float(1.0 / (1.0 + np.exp(-clipped)))


class EmotionClassifier:
    """Envoltorio agnóstico de framework para inferencia de emociones."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.framework = settings.emotion_model_framework
        self._input_name: str | None = None
        self._model: Any = self._load_model()

    def _load_model(self) -> Any:
        model_path = self.settings.emotion_model_path
        if not model_path.exists():
            raise FileNotFoundError(
                f"No se encontró el archivo del modelo en '{model_path}'. "
                "Ejecuta 'python download_models.py' o configura EMOTION_MODEL_PATH en .env."
            )

        if self.framework == "onnx":
            import onnxruntime as ort

            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            )
            session = ort.InferenceSession(
                str(model_path),
                sess_options=sess_options,
                providers=["CPUExecutionProvider"],
            )
            self._input_name = session.get_inputs()[0].name
            return session

        if self.framework == "pytorch":
            import torch

            try:
                model = torch.jit.load(str(model_path), map_location="cpu")
            except Exception:
                model = torch.load(str(model_path), map_location="cpu", weights_only=False)
            if hasattr(model, "eval"):
                model.eval()
            return model

        if self.framework == "sklearn":
            import joblib

            return joblib.load(str(model_path))

        if self.framework == "keras":
            import tensorflow as tf

            return tf.keras.models.load_model(str(model_path))

        raise ValueError(f"Framework no soportado: {self.framework}")

    def _run_raw_inference(self, tensor: np.ndarray) -> np.ndarray:
        if self.framework == "onnx":
            assert self._input_name is not None
            outputs = self._model.run(None, {self._input_name: tensor})
            return np.asarray(outputs[0], dtype=np.float32).reshape(-1)

        if self.framework == "pytorch":
            import torch

            with torch.no_grad():
                torch_input = torch.from_numpy(tensor)
                output = self._model(torch_input)
                if isinstance(output, (tuple, list)):
                    output = output[0]
                return output.detach().cpu().numpy().astype(np.float32).reshape(-1)

        if self.framework == "sklearn":
            if hasattr(self._model, "predict_proba"):
                probs = self._model.predict_proba(tensor)
                return np.asarray(probs[0], dtype=np.float32).reshape(-1)
            pred = int(self._model.predict(tensor)[0])
            vec = np.zeros(2, dtype=np.float32)
            vec[1 if pred == 1 else 0] = 1.0
            return vec

        if self.framework == "keras":
            preds = self._model.predict(tensor, verbose=0)
            return np.asarray(preds[0], dtype=np.float32).reshape(-1)

        raise ValueError(f"Framework no soportado: {self.framework}")

    def predict_probabilities(self, face_bgr: np.ndarray) -> dict[str, float]:
        """Ejecuta preprocesamiento + inferencia y devuelve probabilidades por expresión."""
        tensor = preprocess_face(face_bgr, self.settings)
        raw_output = self._run_raw_inference(tensor)

        if self.settings.emotion_model_mode == "ferplus8" or len(raw_output) == 8:
            if len(raw_output) < 4:
                raise ValueError(
                    f"Salida FER+ inválida: se esperaban al menos 4 logits, llegaron {len(raw_output)}."
                )
            indices = [_FERPLUS_HAPPINESS_IDX, _FERPLUS_SADNESS_IDX, _FERPLUS_NEUTRAL_IDX]
            logits = raw_output[indices].astype(np.float32)
            if logits[1] > logits[0]:
                logits[1] += self.settings.sadness_bias
            probs = _softmax(logits)
            return dict(zip(("feliz", "triste", "neutral"), map(float, probs)))

        if len(raw_output) == 1:
            # Salida sigmoidal única: clase 1 = feliz, clase 0 = triste
            val = float(raw_output[0])
            p_feliz = val if 0.0 <= val <= 1.0 else _sigmoid(val)
            p_feliz = float(np.clip(p_feliz, 0.0, 1.0))
            return {"triste": 1.0 - p_feliz, "feliz": p_feliz}

        if len(raw_output) >= 2:
            # Modelo binario propio (ej. {0: "triste", 1: "feliz"})
            pair = raw_output[:2]
            is_prob_dist = (
                np.all(pair >= 0.0)
                and np.all(pair <= 1.0)
                and abs(float(np.sum(pair)) - 1.0) < 1e-3
            )
            probs = pair if is_prob_dist else _softmax(pair)
            idx_0_label = self.settings.class_map.get(0, "triste")
            idx_1_label = self.settings.class_map.get(1, "feliz")
            return {
                idx_0_label: float(probs[0]),
                idx_1_label: float(probs[1]),
            }

        raise ValueError(f"Forma de salida inesperada del modelo: {raw_output.shape}")
