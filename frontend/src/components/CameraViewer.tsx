import { useEffect, useRef } from "react";
import { AlertTriangle, CameraOff, RefreshCw, ScanFace, Video } from "lucide-react";
import type { ConnectionStatus, EmotionResponse } from "../types/emotion";
import {
  drawFaceOverlay,
  lerpBBox,
  mapNormalizedBBoxToCanvas,
  type CanvasRect,
} from "../utils/overlay";

interface CameraViewerProps {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  overlayCanvasRef: React.RefObject<HTMLCanvasElement | null>;
  isStreaming: boolean;
  cameraError: string | null;
  connectionStatus: ConnectionStatus;
  connectionError: string | null;
  prediction: EmotionResponse;
  onStartCamera: () => void;
  onReconnect: () => void;
}

export function CameraViewer({
  videoRef,
  overlayCanvasRef,
  isStreaming,
  cameraError,
  connectionStatus,
  connectionError,
  prediction,
  onStartCamera,
  onReconnect,
}: CameraViewerProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = overlayCanvasRef;
  const predictionRef = useRef<EmotionResponse>(prediction);
  const smoothedRectRef = useRef<CanvasRect | null>(null);

  useEffect(() => {
    predictionRef.current = prediction;
    if (!prediction.face_detected) {
      smoothedRectRef.current = null;
    }
  }, [prediction]);

  // Mantener la resolución lógica del <canvas> sincronizada con el contenedor
  useEffect(() => {
    const container = containerRef.current;
    const canvas = canvasRef.current;
    if (!container || !canvas) return;

    const syncSize = () => {
      const rect = container.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const targetW = Math.max(1, Math.round(rect.width * dpr));
      const targetH = Math.max(1, Math.round(rect.height * dpr));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
    };

    syncSize();
    const observer = new ResizeObserver(syncSize);
    observer.observe(container);
    return () => observer.disconnect();
  }, [canvasRef]);

  // Bucle de renderizado a 60 FPS para dibujar el overlay suavizado sin lag en el video
  useEffect(() => {
    let rafId = 0;

    const renderOverlay = () => {
      const canvas = canvasRef.current;
      const video = videoRef.current;

      if (canvas) {
        const ctx = canvas.getContext("2d");
        if (ctx) {
          const dpr = window.devicePixelRatio || 1;
          const logicalW = canvas.width / dpr;
          const logicalH = canvas.height / dpr;

          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.clearRect(0, 0, logicalW, logicalH);

          const current = predictionRef.current;
          if (
            isStreaming &&
            video &&
            video.videoWidth > 0 &&
            video.videoHeight > 0 &&
            current.face_detected &&
            current.bbox
          ) {
            const targetRect = mapNormalizedBBoxToCanvas(
              current.bbox,
              video.videoWidth,
              video.videoHeight,
              logicalW,
              logicalH,
              true
            );
            const interpolated = lerpBBox(smoothedRectRef.current, targetRect, 0.35);
            smoothedRectRef.current = interpolated;
            drawFaceOverlay(
              ctx,
              interpolated,
              current.emotion,
              current.confidence
            );
          }
        }
      }

      rafId = window.requestAnimationFrame(renderOverlay);
    };

    rafId = window.requestAnimationFrame(renderOverlay);
    return () => window.cancelAnimationFrame(rafId);
  }, [isStreaming, videoRef, canvasRef]);

  const borderStyle = !isStreaming
    ? "border-zinc-800/90"
    : prediction.face_detected && prediction.emotion === "feliz"
      ? "border-emerald-500/70 shadow-[0_0_45px_-14px_rgba(16,185,129,0.55)]"
      : prediction.face_detected && prediction.emotion === "triste"
        ? "border-blue-500/70 shadow-[0_0_45px_-14px_rgba(59,130,246,0.55)]"
        : "border-zinc-700/80";

  return (
    <div
      ref={containerRef}
      className={`relative aspect-video w-full overflow-hidden rounded-2xl border bg-zinc-900/90 transition-all duration-300 ${borderStyle}`}
    >
      {/* Video local fluido en modo espejo */}
      <video
        ref={videoRef}
        playsInline
        muted
        autoPlay
        className={`h-full w-full object-cover scale-x-[-1] transition-opacity duration-300 ${
          isStreaming ? "opacity-100" : "opacity-0"
        }`}
      />

      {/* Canvas superpuesto alineado con coordenadas suavizadas */}
      <canvas
        ref={canvasRef}
        className="pointer-events-none absolute inset-0 h-full w-full"
      />

      {/* Indicador discreto cuando no se detecta rostro */}
      {isStreaming &&
        connectionStatus === "connected" &&
        !prediction.face_detected && (
          <div className="pointer-events-none absolute inset-x-0 bottom-4 flex justify-center px-4">
            <div className="flex items-center gap-2 rounded-full border border-zinc-700/80 bg-zinc-950/80 px-4 py-2 text-sm text-zinc-200 shadow-lg backdrop-blur-md">
              <ScanFace className="h-4 w-4 text-zinc-400" />
              <span>Ubica tu rostro frente a la cámara</span>
            </div>
          </div>
        )}

      {/* Aviso si la cámara está activa pero el backend WebSocket está desconectado */}
      {isStreaming &&
        (connectionStatus === "disconnected" || connectionStatus === "error") &&
        connectionError && (
          <div className="absolute inset-x-4 top-4 flex items-center justify-between gap-3 rounded-xl border border-amber-500/40 bg-amber-950/85 px-4 py-3 text-xs text-amber-100 shadow-lg backdrop-blur-md sm:text-sm">
            <div className="flex items-center gap-2.5">
              <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
              <span>{connectionError}</span>
            </div>
            <button
              type="button"
              onClick={onReconnect}
              className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-amber-400/40 bg-amber-500/20 px-3 py-1.5 text-xs font-medium text-amber-100 transition hover:bg-amber-500/30"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Reintentar
            </button>
          </div>
        )}

      {/* Estado inicial (cámara detenida) */}
      {!isStreaming && !cameraError && (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-4 bg-gradient-to-b from-zinc-900/70 to-zinc-950/95 p-6 text-center">
          <div className="flex h-16 w-16 items-center justify-center rounded-2xl border border-zinc-800 bg-zinc-900 text-zinc-300 shadow-inner">
            <Video className="h-8 w-8" />
          </div>
          <div className="max-w-sm space-y-1.5">
            <h2 className="text-lg font-semibold text-zinc-100">
              Cámara en espera
            </h2>
            <p className="text-sm text-zinc-400">
              Activa tu webcam para detectar tu rostro con OpenCV y clasificar tu
              expresión en tiempo real.
            </p>
          </div>
          <button
            type="button"
            onClick={onStartCamera}
            className="inline-flex items-center gap-2 rounded-xl bg-emerald-500 px-5 py-2.5 text-sm font-semibold text-zinc-950 shadow-lg shadow-emerald-500/20 transition hover:bg-emerald-400 active:scale-[0.98]"
          >
            <Video className="h-4 w-4" />
            Iniciar cámara
          </button>
        </div>
      )}

      {/* Error de permisos o hardware de cámara */}
      {cameraError && (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-4 bg-zinc-950/95 p-6 text-center">
          <div className="flex h-16 w-16 items-center justify-center rounded-2xl border border-rose-500/30 bg-rose-500/10 text-rose-400">
            <CameraOff className="h-8 w-8" />
          </div>
          <div className="max-w-md space-y-1.5">
            <h2 className="text-lg font-semibold text-rose-200">
              No se pudo iniciar la cámara
            </h2>
            <p className="text-sm text-zinc-300">{cameraError}</p>
          </div>
          <button
            type="button"
            onClick={onStartCamera}
            className="inline-flex items-center gap-2 rounded-xl border border-zinc-700 bg-zinc-800 px-4 py-2 text-sm font-medium text-zinc-100 transition hover:bg-zinc-700"
          >
            <RefreshCw className="h-4 w-4" />
            Intentar nuevamente
          </button>
        </div>
      )}
    </div>
  );
}
