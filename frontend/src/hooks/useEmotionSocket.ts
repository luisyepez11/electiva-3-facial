import { useCallback, useEffect, useRef, useState } from "react";
import type {
  BackendInfo,
  ConnectionStatus,
  EmotionLabel,
  EmotionResponse,
  HistoryItem,
  SessionDurations,
} from "../types/emotion";

const DEFAULT_WS_URL =
  import.meta.env.VITE_WS_URL || "ws://localhost:8000/ws/emotion";

function getHealthUrl(wsUrl: string): string {
  try {
    const parsed = new URL(wsUrl);
    parsed.protocol = parsed.protocol === "wss:" ? "https:" : "http:";
    parsed.pathname = "/health";
    parsed.search = "";
    return parsed.toString();
  } catch {
    return "http://localhost:8000/health";
  }
}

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
  backendInfo: BackendInfo | null;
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
    neutralMs: 0,
  });
  const [backendInfo, setBackendInfo] = useState<BackendInfo | null>(null);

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
    setDurations({ felizMs: 0, tristeMs: 0, neutralMs: 0 });
    lastEmotionRef.current = null;
    lastFrameTimeRef.current = null;
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ action: "reset" }));
    }
  }, []);

  const reconnect = useCallback(() => {
    setReconnectNonce((n) => n + 1);
  }, []);

  const isConnected = connectionStatus === "connected";

  useEffect(() => {
    const controller = new AbortController();
    fetch(getHealthUrl(DEFAULT_WS_URL), { signal: controller.signal })
      .then((res) => (res.ok ? (res.json() as Promise<BackendInfo>) : null))
      .then((info) => {
        if (info && info.status) {
          setBackendInfo(info);
        }
      })
      .catch(() => {
        // El backend puede no estar levantado aún
      });
    return () => controller.abort();
  }, [isConnected]);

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
      lastEmotionRef.current = null;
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
        let parsed: Record<string, unknown>;
        try {
          parsed = JSON.parse(event.data) as Record<string, unknown>;
        } catch {
          inFlightRef.current = false;
          return;
        }

        if (parsed.type === "reset") {
          return;
        }

        inFlightRef.current = false;
        const now = performance.now();

        const stamps = responseTimestampsRef.current;
        stamps.push(now);
        while (stamps.length > 0 && now - stamps[0] > 2000) {
          stamps.shift();
        }
        if (stamps.length >= 2) {
          const spanSec = (stamps[stamps.length - 1] - stamps[0]) / 1000;
          setInferenceFps(
            spanSec > 0 ? Math.round((stamps.length - 1) / spanSec) : 0
          );
        } else {
          setInferenceFps(1);
        }

        const data = parsed as unknown as EmotionResponse;
        setPrediction(data);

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
              neutralMs: prev.neutralMs + (detectedEmotion === "neutral" ? delta : 0),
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
            setHistory((prev) => [entry, ...prev].slice(0, 10));
          }
        } else {
          lastFrameTimeRef.current = null;
        }
      };

      ws.onerror = () => {
        if (cancelled) return;
        setConnectionStatus("error");
        setConnectionError(
          "No se pudo conectar con el servidor de inferencia en " +
            DEFAULT_WS_URL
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

  // Envío de frames JPEG en binario con control de backpressure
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
      if (
        video.readyState < 2 ||
        video.videoWidth === 0 ||
        video.videoHeight === 0
      ) {
        return;
      }

      const now = performance.now();
      if (inFlightRef.current && now - inFlightSinceRef.current < 2000) {
        return;
      }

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
      inFlightRef.current = true;
      inFlightSinceRef.current = now;

      canvas.toBlob(
        (blob) => {
          if (!blob || wsRef.current !== ws || ws.readyState !== WebSocket.OPEN) {
            inFlightRef.current = false;
            return;
          }
          ws.send(blob);
        },
        "image/jpeg",
        0.72
      );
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
    backendInfo,
    reconnect,
    resetStats,
  };
}
