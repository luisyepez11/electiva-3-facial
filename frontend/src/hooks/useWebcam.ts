import { useCallback, useEffect, useRef, useState } from "react";

interface UseWebcamResult {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  isStreaming: boolean;
  error: string | null;
  startCamera: () => Promise<void>;
  stopCamera: () => void;
}

function mapCameraError(err: unknown): string {
  if (err instanceof DOMException) {
    switch (err.name) {
      case "NotAllowedError":
      case "PermissionDeniedError":
        return "Permiso de cámara denegado. Habilita el acceso en tu navegador e inténtalo de nuevo.";
      case "NotFoundError":
      case "DevicesNotFoundError":
        return "No se encontró ninguna cámara conectada a este dispositivo.";
      case "NotReadableError":
      case "TrackStartError":
        return "La cámara está siendo utilizada por otra aplicación. Ciérrala y vuelve a intentar.";
      case "OverconstrainedError":
        return "La cámara no soporta la resolución solicitada.";
      default:
        return `Error al acceder a la cámara: ${err.message}`;
    }
  }
  return "Ocurrió un error inesperado al iniciar la cámara.";
}

export function useWebcam(): UseWebcamResult {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        track.stop();
      }
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setIsStreaming(false);
  }, []);

  const startCamera = useCallback(async () => {
    setError(null);
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setError(
        "Tu navegador no soporta captura de cámara (getUserMedia) o requiere contexto seguro (localhost/HTTPS)."
      );
      return;
    }

    stopCamera();

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          facingMode: "user",
        },
        audio: false,
      });

      streamRef.current = stream;
      const videoEl = videoRef.current;
      if (videoEl) {
        videoEl.srcObject = stream;
        await videoEl.play();
      }
      setIsStreaming(true);
    } catch (err) {
      stopCamera();
      setError(mapCameraError(err));
    }
  }, [stopCamera]);

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        for (const track of streamRef.current.getTracks()) {
          track.stop();
        }
      }
    };
  }, []);

  return {
    videoRef,
    isStreaming,
    error,
    startCamera,
    stopCamera,
  };
}
