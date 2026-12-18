"""Preprocesamiento de regiones faciales (ROI) para el modelo de emociones."""

from __future__ import annotations

import cv2
import numpy as np

from .config import Settings


def crop_face_roi(
    frame_bgr: np.ndarray,
    bbox_px: tuple[int, int, int, int],
    margin_ratio: float = 0.12,
) -> np.ndarray:
    """Recorta el rostro principal desde el frame BGR aplicando un margen seguro.

    Args:
        frame_bgr: Imagen completa en formato BGR de OpenCV (H, W, 3).
        bbox_px: Tupla (x, y, w, h) en píxeles del rostro detectado.
        margin_ratio: Margen proporcional añadido alrededor de la caja facial
            para conservar cejas, comisuras y mentón sin salir del frame.

    Returns:
        Subimagen BGR correspondiente al recorte del rostro.
    """
    frame_h, frame_w = frame_bgr.shape[:2]
    x, y, w, h = bbox_px

    pad_x = int(w * margin_ratio)
    pad_y = int(h * margin_ratio)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(frame_w, x + w + pad_x)
    y2 = min(frame_h, y + h + pad_y)

    if x2 <= x1 or y2 <= y1:
        return frame_bgr

    return frame_bgr[y1:y2, x1:x2]


def preprocess_face(face_bgr: np.ndarray, settings: Settings) -> np.ndarray:
    """Preprocesa el recorte del rostro (ROI) para ingresarlo al modelo de emociones.

    IMPORTANTE: Si sustituyes el modelo incluido (`emotion-ferplus-8.onnx`) por tu
    propio modelo entrenado, ajusta estos pasos o las variables en `backend/.env`:

    1. **Espacio de color (`settings.color_mode`)**:
       - `"grayscale"`: convierte BGR -> 1 canal (escala de grises). Ideal para
         modelos clásicos tipo FER2013 (48x48x1) o FER+ (64x64x1).
       - `"rgb"`: convierte BGR -> RGB de 3 canales (para MobileNet, ResNet,
         EfficientNet, etc., ya que OpenCV lee las imágenes en orden BGR).

    2. **Dimensiones de entrada (`settings.input_width`, `settings.input_height`)**:
       - `emotion-ferplus-8.onnx` usa `64x64`.
       - Modelos Keras/PyTorch sobre FER2013 suelen usar `48x48`.
       - Redes preentrenadas tipo ImageNet suelen usar `224x224` o `96x96`.

    3. **Normalización (`settings.normalize_01`)**:
       - `False` (por defecto para `emotion-ferplus-8.onnx`): mantiene intensidades
         en rango `[0.0, 255.0]` en `float32`, tal como fue exportado FER+.
       - `True` (típico en modelos propios): divide por `255.0` -> rango `[0.0, 1.0]`.
       - Si tu modelo usa rango `[-1.0, 1.0]`, usa: `(img / 127.5) - 1.0`.
       - Si usa media/desviación ImageNet: `(img / 255.0 - mean) / std`.

    4. **Orden de ejes / Batch (`settings.channel_first` y `framework`)**:
       - PyTorch / ONNX estándar (`channel_first=True`): `(1, C, H, W)`.
       - TensorFlow / Keras (`channel_first=False`): `(1, H, W, C)`.
       - scikit-learn (`framework="sklearn"`): vector aplanado `(1, C * H * W)`.

    Args:
        face_bgr: Recorte del rostro en formato BGR (`uint8`).
        settings: Objeto `Settings` con dimensiones, canales y normalización.

    Returns:
        Tensor `np.ndarray` de tipo `float32` listo para inferencia.
    """
    if face_bgr.size == 0:
        raise ValueError("El recorte del rostro (ROI) está vacío.")

    # --- Paso 1: Conversión de color (OpenCV carga en BGR por defecto) ---
    if settings.color_mode == "grayscale":
        processed = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    elif settings.color_mode == "rgb":
        processed = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError(f"color_mode no soportado: {settings.color_mode}")

    # --- Paso 2: Redimensionamiento al tamaño exacto esperado por el modelo ---
    target_size = (settings.input_width, settings.input_height)
    interp = (
        cv2.INTER_AREA
        if face_bgr.shape[0] >= settings.input_height
        and face_bgr.shape[1] >= settings.input_width
        else cv2.INTER_LINEAR
    )
    resized = cv2.resize(processed, target_size, interpolation=interp)

    # --- Paso 3: Conversión a float32 y normalización de rango ---
    tensor = resized.astype(np.float32)
    if settings.normalize_01:
        tensor = tensor / 255.0
    # Ejemplo alternativo si tu modelo propio espera rango [-1, 1]:
    # tensor = (tensor / 127.5) - 1.0

    # --- Paso 4: Ajuste de dimensiones (Batch, Canales, Alto, Ancho) ---
    if settings.emotion_model_framework == "sklearn":
        # Modelos tabulares/clásicos (SVM, RandomForest, MLP) esperan vector 2D (1, N)
        return tensor.reshape(1, -1)

    if tensor.ndim == 2:
        # Escala de grises: añadir eje de canal -> (H, W, 1)
        tensor = np.expand_dims(tensor, axis=-1)

    if settings.channel_first:
        # NCHW -> (1, C, H, W) usado por ONNX y PyTorch
        tensor = np.transpose(tensor, (2, 0, 1))
        tensor = np.expand_dims(tensor, axis=0)
    else:
        # NHWC -> (1, H, W, C) usado por TensorFlow/Keras
        tensor = np.expand_dims(tensor, axis=0)

    return np.ascontiguousarray(tensor, dtype=np.float32)
