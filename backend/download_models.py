"""Script para descargar los modelos ONNX ligeros en backend/models/.

Descarga:
- emotion-ferplus-8.onnx (~34.8 MB): modelo preentrenado de reconocimiento de emociones.
- face_detection_yunet_2023mar.onnx (~227 KB): detector facial ligero oficial de OpenCV Zoo.
"""

from __future__ import annotations

import shutil
import urllib.error
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent / "models"

MODELS_SPEC = [
    {
        "filename": "emotion-ferplus-8.onnx",
        "min_bytes": 1_000_000,
        "urls": [
            "https://huggingface.co/onnxmodelzoo/emotion-ferplus-8/resolve/main/emotion-ferplus-8.onnx",
            "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
        ],
    },
    {
        "filename": "face_detection_yunet_2023mar.onnx",
        "min_bytes": 100_000,
        "urls": [
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        ],
    },
]


def _download_file(url: str, destination: Path) -> None:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "EmotionVision-ModelDownloader/1.0"},
    )
    tmp_path = destination.with_suffix(destination.suffix + ".tmp")
    with urllib.request.urlopen(request, timeout=120) as response, tmp_path.open("wb") as out_file:
        shutil.copyfileobj(response, out_file)
    tmp_path.replace(destination)


def download_all() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for spec in MODELS_SPEC:
        target = MODELS_DIR / spec["filename"]
        min_bytes = spec["min_bytes"]

        if target.exists() and target.stat().st_size >= min_bytes:
            size_mb = target.stat().st_size / (1024 * 1024)
            print(f"[OK] {spec['filename']} ya existe ({size_mb:.2f} MB). Omitiendo descarga.")
            continue

        last_error: Exception | None = None
        for url in spec["urls"]:
            print(f"[INFO] Descargando {spec['filename']} desde {url} ...")
            try:
                _download_file(url, target)
                size = target.stat().st_size
                if size < min_bytes:
                    raise ValueError(
                        f"Archivo descargado demasiado pequeño ({size} bytes < {min_bytes})."
                    )
                size_mb = size / (1024 * 1024)
                print(f"[OK] Guardado {target} ({size_mb:.2f} MB)")
                break
            except (urllib.error.URLError, urllib.error.HTTPError, ValueError, OSError) as exc:
                last_error = exc
                if target.exists():
                    target.unlink()
                print(f"[WARN] Falló descarga desde {url}: {exc}")
        else:
            raise RuntimeError(
                f"No se pudo descargar {spec['filename']}. Último error: {last_error}"
            )


if __name__ == "__main__":
    download_all()
