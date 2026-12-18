import { useCallback, useEffect, useRef, useState } from "react";
import type {
  ConnectionStatus,
  EmotionLabel,
  EmotionResponse,
  HistoryItem,
  SessionDurations,
} from "../types/emotion";

const DEFAULT_WS_URL =
  import.meta.env.VITE_WS_URL || "ws://localhost:8000/ws/emotion";

interface UseEmotionSocketOptions {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  isStreaming: boolean;
  targetFps: number;
}

interface UseEmotionSocketResult {
  connectionStatus: ConnectionStatus;
  connectionError: string | null;
  prediction: EmotionResponse;
  inferenceFps: number;
  history: HistoryItem[];
  durations: SessionDurations;
  reconnect: () => void;
  resetStats: () => void;
}

const INITIAL_PREDICTION: EmotionResponse = {
  face_detected: false,
  bbox: null,
  emotion: null,
  confidence: 0,
  inference_ms: 0,
  scores: null,
};

export function useEmotionSocket({
  videoRef,
  isStreaming,
  targetFps,
}: UseEmotionSocketOptions): UseEmotionSocketResult {
  const [connectionStatus, setConnectionStatus] =
    useState<ConnectionStatus>("idle");
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [prediction, setPrediction] =
    useState<EmotionResponse>(INITIAL_PREDICTION);
  const [inferenceFps, setInferenceFps] = useState(0);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [durations, setDurations] = useState<SessionDurations>({
    felizMs: 0,
    tristeMs: 0,
  });

  const wsRef = useRef<WebSocket | null>(null);
  const offscreenCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const inFlightRef = useRef(false);
  const inFlightSinceRef = useRef(0);
  const reconnectTimerRef = useRef<number | null>(null);
  const responseTimestampsRef = useRef<number[]>([]);
  const lastEmotionRef = useRef<EmotionLabel>(null);
  const lastFrameTimeRef = useRef<number | null>(null);
  const [reconnectNonce, setReconnectNonce] = useState(0);

  const resetStats = useCallback(() => {
    setHistory([]);
    setDurations({ felizMs: 0, tristeMs: 0 });
    lastEmotionRef.current = null;
    lastFrameTimeRef.current = null;
  }, []);

  const reconnect = useCallback(() => {
    setReconnectNonce((n) => n + 1);
  }, []);

  // Gestión del ciclo de vida de la conexión WebSocket
  useEffect(() => {
    if (!isStreaming) {
      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
        reconnectTimerRef.current = null;
      }
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
      inFlightRef.current = false;
      responseTimestampsRef.current = [];
      lastFrameTimeRef.current = null;
      setInferenceFps(0);
      setPrediction(INITIAL_PREDICTION);
      setConnectionStatus("idle");
      setConnectionError(null);
      return;
    }

    let cancelled = false;
    let retryDelay = 1200;

    const connect = () => {
      if (cancelled) return;
      setConnectionStatus("connecting");
      setConnectionError(null);

      const ws = new WebSocket(DEFAULT_WS_URL);
      wsRef.current = ws;

      ws.onopen = () => {
        if (cancelled) {
          ws.close();
          return;
        }
        retryDelay = 1200;
        inFlightRef.current = false;
        setConnectionStatus("connected");
        setConnectionError(null);
      };

      ws.onmessage = (event) => {
        inFlightRef.current = false;
        const now = performance.now();

        // Calcular FPS real de respuestas de inferencia en una ventana móvil de 2 segundos
        const stamps = responseTimestampsRef.current;
        stamps.push(now);
        while (stamps.length > 0 && now - stamps[0] > 2000) {
          stamps.shift();
        }
        if (stamps.length >= 2) {
          const spanSec = (stamps[stamps.length - 1] - stamps[0]) / 1000;
          setInferenceFps(spanSec > 0 ? Math.round((stamps.length - 1) / spanSec) : 0);
        } else {
          setInferenceFps(1);
        }

        try {
          const data = JSON.parse(event.data) as EmotionResponse;
          setPrediction(data);

          // Acumular tiempo en estado y registrar transiciones de emoción
          if (data.face_detected && data.emotion) {
            const prevTime = lastFrameTimeRef.current;
            if (prevTime !== null) {
              const delta = Math.min(1000, Math.max(0, now - prevTime));
              const detectedEmotion = data.emotion;
              setDurations((prev) => ({
                felizMs:
                  prev.felizMs + (detectedEmotion === "feliz" ? delta : 0),
                tristeMs:
                  prev.tristeMs + (detectedEmotion === "triste" ? delta : 0),
              }));
            }
            lastFrameTimeRef.current = now;

            if (lastEmotionRef.current !== data.emotion) {
              lastEmotionRef.current = data.emotion;
              const entry: HistoryItem = {
                id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
                emotion: data.emotion,
                confidence: data.confidence,
                timestamp: new Date().toLocaleTimeString("es-ES", {
                  hour: "2-digit",
                  minute: "2-digit",
                  second: "2-digit",
                }),
              };
              setHistory((prev) => [entry, ...prev].slice(0, 6));
            }
          } else {
            lastFrameTimeRef.current = null;
          }
        } catch {
          // Ignorar mensajes malformados
        }
      };

      ws.onerror = () => {
        if (cancelled) return;
        setConnectionStatus("error");
        setConnectionError(
          "No se pudo conectar con el servidor de inferencia en " + DEFAULT_WS_URL
        );
      };

      ws.onclose = () => {
        if (cancelled) return;
        wsRef.current = null;
        inFlightRef.current = false;
        setInferenceFps(0);
        setConnectionStatus("disconnected");
        setConnectionError(
          "Servidor desconectado. Verifica que el backend FastAPI esté ejecutándose en el puerto 8000."
        );

        reconnectTimerRef.current = window.setTimeout(() => {
          retryDelay = Math.min(5000, retryDelay + 800);
          connect();
        }, retryDelay);
      };
    };

    connect();

    return () => {
      cancelled = true;
      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
        reconnectTimerRef.current = null;
      }
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
    };
  }, [isStreaming, reconnectNonce]);

  // Envío periódico de frames JPEG comprimidos (5-10 FPS) con control de backpressure
  useEffect(() => {
    if (!isStreaming) return;

    const intervalMs = Math.max(80, Math.round(1000 / targetFps));
    if (!offscreenCanvasRef.current) {
      offscreenCanvasRef.current = document.createElement("canvas");
    }

    const timer = window.setInterval(() => {
      const ws = wsRef.current;
      const video = videoRef.current;
      const canvas = offscreenCanvasRef.current;

      if (!ws || ws.readyState !== WebSocket.OPEN || !video || !canvas) {
        return;
      }
      if (video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0) {
        return;
      }

      const now = performance.now();
      if (inFlightRef.current && now - inFlightSinceRef.current < 2000) {
        return;
      }

      // Reducir resolución enviada al backend (máx 480px de ancho) para menor latencia
      const maxSendWidth = 480;
      const scale = Math.min(1, maxSendWidth / video.videoWidth);
      const sendW = Math.round(video.videoWidth * scale);
      const sendH = Math.round(video.videoHeight * scale);

      if (canvas.width !== sendW || canvas.height !== sendH) {
        canvas.width = sendW;
        canvas.height = sendH;
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.drawImage(video, 0, 0, sendW, sendH);
      const dataUrl = canvas.toDataURL("image/jpeg", 0.72);

      inFlightRef.current = true;
      inFlightSinceRef.current = now;
      ws.send(JSON.stringify({ frame: dataUrl }));
    }, intervalMs);

    return () => {
      window.clearInterval(timer);
    };
  }, [isStreaming, targetFps, videoRef]);

  return {
    connectionStatus,
    connectionError,
    prediction,
    inferenceFps,
    history,
    durations,
    reconnect,
    resetStats,
  };
}
