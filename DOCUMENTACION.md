# Documentación Técnica — EmotionVision

Esta guía explica **cómo se construyó**, **cómo funciona internamente**, qué **modelos de Visión por Computador** utiliza, qué **herramientas** se emplearon y cómo **mantener el consumo por debajo del límite de 3 GB** (logrando un tamaño total del proyecto de **~146.4 MB**).

---

## 1. Arquitectura General y Flujo de Datos

La aplicación separa completamente la visualización fluida del video en el navegador de la inferencia de Visión por Computador en el servidor:

1. **Video local a 60 FPS sin lag:** El navegador captura la webcam con `getUserMedia` y la muestra directamente en un elemento `<video>` con efecto espejo (`scale-x-[-1]`). Este stream nunca viaja de ida y vuelta como video procesado.
2. **Muestreo ligero por WebSocket (5–10 FPS):** Un `<canvas>` oculto (offscreen) toma capturas reducidas del video (máximo 480 px de ancho, compresión JPEG `0.72`) y las envía como mensajes binarios por WebSocket (`WS /ws/emotion`) con control de *backpressure* (no envía un nuevo frame si el anterior sigue procesándose).
3. **Inferencia en el Backend (FastAPI + OpenCV + ONNX Runtime):** El servidor decodifica el JPEG, detecta el rostro principal, recorta la región de interés (ROI), preprocesa el tensor y ejecuta el modelo cargado en memoria al iniciar la aplicación.
4. **Suavizado temporal y overlay 60 FPS:** El servidor aplica un promedio móvil sobre los últimos 5 frames para evitar parpadeos entre `"feliz"`, `"neutral"` y `"triste"`, y devuelve únicamente un JSON ligero (`bbox`, `emotion`, `confidence`). El frontend interpola linealmente (`lerp`) las coordenadas y las dibuja en un `<canvas>` superpuesto alineado con el video.

```mermaid
flowchart LR
    CAM["Webcam (60 FPS local)"] --> VIDEO["<video> (Modo espejo scale-x-[-1])"]
    CAM --> OFFSCREEN["Canvas oculto (480px JPEG 0.72 @ 5-10 FPS)"]
    OFFSCREEN -->|"WebSocket Base64 (con backpressure)"| WS["FastAPI /ws/emotion"]
    WS --> DEC["cv2.imdecode (BGR)"]
    DEC --> DET["FaceDetector (YuNet ONNX / Haar fallback)"]
    DET -->|"bbox_px + bbox_norm"| ROI["crop_face_roi() + preprocess_face()"]
    ROI -->|"Tensor (1,1,64,64) float32"| ORT["ONNX Runtime (emotion-ferplus-8.onnx)"]
    ORT --> SMOOTH["TemporalSmoother (ventana 5 frames)"]
    SMOOTH -->|"JSON: bbox, emotion, confidence"| OVERLAY["Canvas Overlay (60 FPS + lerp + espejo)"]
```

---

## 2. Cómo se Construyó y Decisiones Técnicas Clave

### A. Optimización de Almacenamiento (< 3 GB)
* **Elección del runtime de inferencia:** En lugar de instalar frameworks pesados como TensorFlow completo (>1.5 GB) o duplicar entornos virtuales con PyTorch CUDA (>2.5 GB), se utilizó **`onnxruntime` en CPU** junto con modelos ONNX cuantificados/compactos y las librerías globales ya instaladas en Python 3.12 (`fastapi`, `uvicorn`, `opencv-python`, `numpy`, `websockets`).
* **Peso real medido en disco:**
  * `backend/`: **33.74 MB** (de los cuales `backend/models/` ocupa **33.64 MB**).
  * `frontend/`: **112.62 MB** (`node_modules`: **112.22 MB**, `dist/` compilado: **0.27 MB**).
  * **Total del proyecto:** **146.36 MB** (~0.14 GB, menos del **5%** del límite de 3 GB).

### B. Alineación Exacta entre `<video>` con `object-cover` + Espejo y `<canvas>`
Un problema clásico en aplicaciones web de visión por computador ocurre cuando el `<video>` usa `object-cover` y `scale-x-[-1]`: las dimensiones reales de la cámara (ej. 1280×720) no siempre coinciden con la relación de aspecto del contenedor, provocando recortes laterales o verticales.
* En [`frontend/src/utils/overlay.ts`](frontend/src/utils/overlay.ts), la función `mapNormalizedBBoxToCanvas()`:
  1. Invierte horizontalmente la coordenada normalizada (`normX = 1 - (bbox.x + bbox.w)`) para empatar con el espejo visual del video.
  2. Calcula el factor de escala `Math.max(canvasWidth / videoWidth, canvasHeight / videoHeight)` y los desplazamientos `offsetX`, `offsetY` equivalentes a CSS `object-cover`.
  3. El `<canvas>` **no** lleva `scale-x-[-1]`, por lo que el texto `"Feliz · 94%"` o `"Triste · 88%"` siempre se lee correctamente sin invertirse.
  4. Entre respuestas del WebSocket (8 FPS), el loop `requestAnimationFrame` (60 FPS) interpola suavemente el recuadro (`lerpBBox`) para un seguimiento fluido.

### C. Prevención de Parpadeos y Cola de Frames
* **Suavizado temporal ([`backend/app/smoother.py`](backend/app/smoother.py)):** Se mantiene una cola `deque(maxlen=5)` independiente por cada conexión WebSocket. Se promedian las probabilidades `(p_triste, p_feliz, p_neutral)` de los últimos 5 frames antes de decidir la emoción final. Si no se detecta rostro durante 3 frames seguidos, el historial se reinicia.
* **Control de *backpressure* ([`frontend/src/hooks/useEmotionSocket.ts`](frontend/src/hooks/useEmotionSocket.ts)):** La bandera `inFlightRef` impide acumular frames en cola si el CPU del servidor tarda más de lo esperado (con un timeout de seguridad de 2000 ms).
* **No bloqueo del Event Loop ([`backend/app/main.py`](backend/app/main.py)):** La decodificación de imagen, detección facial e inferencia ONNX se ejecutan mediante `asyncio.to_thread(...)`, manteniendo el servidor FastAPI reactivo para múltiples clientes y pings WebSocket.

---

## 3. Modelos Utilizados y Preprocesamiento

### 3.1 Detector Facial: `face_detection_yunet_2023mar.onnx` (con respaldo Haar Cascade)
* **Origen:** [OpenCV Zoo — Face Detection YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (~0.22 MB).
* **Por qué YuNet:** Integrado nativamente en OpenCV 4.13 mediante `cv2.FaceDetectorYN_create`. Es mucho más estable que Haar Cascade frente a inclinaciones leves de cabeza y cambios de iluminación, con latencias de pocos milisegundos en CPU.
* **Respaldo automático:** Si no se encuentra el archivo `.onnx` o si se configura `FACE_DETECTOR=haar` en `.env`, [`FaceDetector`](backend/app/face_detector.py) utiliza automáticamente `haarcascade_frontalface_default.xml` incluido en `cv2.data.haarcascades` con ecualización de histograma (`cv2.equalizeHist`).
* **Detalle crítico de OpenCV:** Cada vez que cambia la resolución del frame de entrada, YuNet exige actualizar `setInputSize((frame_w, frame_h))` protegido con `threading.Lock`.

### 3.2 Clasificador de Emociones: `emotion-ferplus-8.onnx`
* **Origen:** [ONNX Model Zoo — Emotion FERPlus](https://huggingface.co/onnxmodelzoo/emotion-ferplus-8) (~33.42 MB).
* **Arquitectura:** Red neuronal convolucional (CNN) entrenada sobre el dataset **FER+** (etiquetado mejorado por consenso sobre expresiones faciales).
* **Tensor de entrada (`Input3`):** `[1, 1, 64, 64]` en formato `float32`, escala de grises de 1 canal, con rango de intensidad `[0.0, 255.0]`.
* **Tensor de salida (`Plus692_Output_0`):** `[1, 8]` logits para 8 emociones:
  `0: neutral`, `1: happiness`, `2: surprise`, `3: sadness`, `4: anger`, `5: disgust`, `6: fear`, `7: contempt`.
* **Selección de expresiones:** En modo `ferplus8` se usan los logits de felicidad (1), tristeza (3) y neutralidad (0). Solo cuando tristeza ya supera a felicidad se suma `SADNESS_BIAS` (2.5 por defecto) al logit de tristeza antes de aplicar softmax. Así puede superar una ventaja moderada de neutral. Con 0 se desactiva la compensación. Los porcentajes son puntuaciones ajustadas entre estas tres expresiones, no probabilidades calibradas.

---

## 4. Cómo Integrar tu Propio Modelo Entrenado

El proyecto está preparado para que puedas sustituir `emotion-ferplus-8.onnx` por tu propio modelo en **ONNX (`.onnx`)**, **PyTorch (`.pt`/`.pth`)**, **scikit-learn (`.pkl`/`.joblib`)** o **TensorFlow/Keras (`.h5`/`.keras`)**.

### Paso 1: Colocar el archivo en `backend/models/` y crear `backend/.env`
Copia `backend/.env.example` a `backend/.env` y edita según tu modelo (ejemplo típico de modelo Keras `48x48` en escala de grises normalizado `[0, 1]`):

```env
EMOTION_MODEL_PATH=./models/modelo_emociones.h5
EMOTION_MODEL_FRAMEWORK=keras
EMOTION_MODEL_MODE=binary
EMOTION_INPUT_WIDTH=48
EMOTION_INPUT_HEIGHT=48
EMOTION_COLOR_MODE=grayscale
EMOTION_NORMALIZE_01=true
EMOTION_CHANNEL_FIRST=false
```

> Si tu modelo es **PyTorch** (`.pt` / `.pth`), usa `EMOTION_MODEL_FRAMEWORK=pytorch` y `EMOTION_CHANNEL_FIRST=true` (formato `NCHW`).  
> Si tu modelo es **scikit-learn** (`.joblib` / `.pkl`), usa `EMOTION_MODEL_FRAMEWORK=sklearn` y `preprocess_face()` aplanará automáticamente la imagen a `(1, H * W * C)`.

### Paso 2: Ajustar `preprocess_face()` si tu modelo usa normalización especial
En [`backend/app/preprocessing.py`](backend/app/preprocessing.py), la función `preprocess_face(face_bgr, settings)` está documentada paso a paso (conversión de color, `cv2.resize`, normalización y orden de ejes). Si tu modelo fue entrenado con normalización `[-1, 1]` o media/desviación de ImageNet, basta con descomentar o añadir esa línea en el Paso 3 de `preprocess_face()`.

### Paso 3: Verificar el diccionario de clases
En [`backend/app/config.py`](backend/app/config.py), el mapeo por defecto para modelos binarios es:
```python
class_map = {0: "triste", 1: "feliz"}
```
Si tu modelo usa el orden inverso (`0: feliz, 1: triste`), cambia ese diccionario en `config.py`.

---

## 5. Herramientas, Librerías y Versiones Verificadas

| Capa | Herramienta / Librería | Propósito |
| :--- | :--- | :--- |
| **Backend API** | Python 3.12 + FastAPI + Uvicorn | Servidor ASGI y ciclo de vida `lifespan` para carga única de modelos |
| **Tiempo Real** | WebSockets (`websockets`) | Canal bidireccional de baja latencia (`WS /ws/emotion`) |
| **Visión por Computador** | OpenCV (`opencv-python` 4.13) | Decodificación JPEG, detección facial YuNet/Haar, recorte ROI y resize |
| **Motor de Inferencia** | ONNX Runtime 1.32 (CPU) | Ejecución rápida de `emotion-ferplus-8.onnx` sin dependencias pesadas |
| **Frontend UI** | React 19 + TypeScript 5.7 | Interfaz modular tipada con hooks `useWebcam` y `useEmotionSocket` |
| **Build & Estilos** | Vite 6 + Tailwind CSS v4 + Lucide | Bundling rápido, modo oscuro responsivo e íconos vectoriales |
| **Pruebas** | Pytest + FastAPI `TestClient` | Verificación de preprocesamiento, suavizado, detector, ONNX y WebSocket |
