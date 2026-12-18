# EmotionVision — Detección Facial y Clasificación de Emociones en Tiempo Real

Guaicaipuro Pinzones - 32.101.426
Luis Yepez - 31.562.660

Aplicación web moderna en tiempo real que captura la cámara del usuario de forma fluida, detecta su rostro con **OpenCV (YuNet + respaldo Haar Cascade)** y clasifica su expresión (**Feliz**, **Neutral** o **Triste**) mediante un puente ligero en **FastAPI + WebSockets + ONNX Runtime**.

Para detalles técnicos profundos sobre la arquitectura, diseño, modelos y uso de almacenamiento, consulta [DOCUMENTACION.md](./DOCUMENTACION.md).

---

## Estructura del Proyecto

```text
electiva/
├── README.md
├── DOCUMENTACION.md
├── backend/
│   ├── requirements.txt
│   ├── .env.example
│   ├── download_models.py
│   ├── models/
│   │   ├── emotion-ferplus-8.onnx
│   │   └── face_detection_yunet_2023mar.onnx
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── preprocessing.py
│   │   ├── face_detector.py
│   │   ├── model_loader.py
│   │   ├── smoother.py
│   │   └── main.py
│   └── tests/
│       └── test_pipeline.py
└── frontend/
    ├── package.json
    ├── vite.config.ts
    ├── tsconfig.json
    ├── index.html
    ├── .env.example
    └── src/
        ├── App.tsx
        ├── main.tsx
        ├── index.css
        ├── types/emotion.ts
        ├── utils/overlay.ts
        ├── hooks/
        │   ├── useWebcam.ts
        │   └── useEmotionSocket.ts
        └── components/
            ├── CameraViewer.tsx
            ├── StatusPanel.tsx
            └── ControlBar.tsx
```

---

## Cómo Levantar el Proyecto en Local (Windows PowerShell)

### 1. Backend (FastAPI + OpenCV + ONNX Runtime)

> Nota sobre el límite de 3 GB: Si ya tienes las librerías instaladas globalmente en Python 3.12+ (`fastapi`, `uvicorn`, `opencv-python`, `onnxruntime`, `websockets`, `numpy`), puedes ejecutar directamente sin duplicar un entorno virtual pesado.

```powershell
cd backend
python download_models.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Si estás en un entorno nuevo y deseas instalar solo las dependencias mínimas:

```powershell
cd backend
pip install -r requirements.txt
python download_models.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Comprobación rápida de salud: abre `http://127.0.0.1:8000/health` en el navegador.

### 2. Frontend (React + TypeScript + Vite + Tailwind CSS)

En otra terminal de PowerShell:

```powershell
cd frontend
npm install
npm run dev
```

Abre en tu navegador: `http://localhost:5173`

---

## Pruebas Automatizadas (Backend)

```powershell
pip install pytest httpx
python -m pytest backend/tests/test_pipeline.py -v
```

---

## Funcionalidades de la Interfaz

- Selector de cámara cuando hay más de un dispositivo conectado.
- Botón de captura que descarga un PNG del frame actual con el recuadro y la etiqueta.
- Indicador del backend activo (framework, detector y modelo) leído desde `/health`.
- Reinicio de métricas que también limpia la ventana de suavizado en el servidor.
- Los frames se envían como JPEG binario por WebSocket (sin Base64), reduciendo ~33% el tamaño de cada mensaje.


### Sensibilidad de tristeza

FER+ utiliza tres expresiones. Si la cámara marca neutral al hacer un gesto triste, sube `SADNESS_BIAS` en `backend/.env` de 2.5 a 2.75. Si marca triste con el rostro relajado, prueba 2.25. Reinicia el backend después de cada cambio y mantén cada gesto al menos dos segundos para que se renueve la ventana de suavizado. El modo `binary` conserva las dos clases del modelo propio.
