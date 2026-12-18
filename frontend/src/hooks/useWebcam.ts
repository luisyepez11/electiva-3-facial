import { useCallback, useEffect, useRef, useState } from "react";
import type { CameraDevice } from "../types/emotion";

interface UseWebcamResult {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  isStreaming: boolean;
  error: string | null;
  devices: CameraDevice[];
  selectedDeviceId: string;
  startCamera: (deviceId?: string) => Promise<void>;
  stopCamera: () => void;
  selectDevice: (deviceId: string) => Promise<void>;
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

function stopStreamTracks(stream: MediaStream | null): void {
  if (!stream) return;
  for (const track of stream.getTracks()) {
    track.stop();
  }
}

export function useWebcam(): UseWebcamResult {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const requestIdRef = useRef(0);
  const mountedRef = useRef(true);

  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [devices, setDevices] = useState<CameraDevice[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState("");

  const refreshDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const list = await navigator.mediaDevices.enumerateDevices();
      if (!mountedRef.current) return;
      const cameras = list
        .filter((d) => d.kind === "videoinput")
        .map((d, idx) => ({
          deviceId: d.deviceId,
          label: d.label || `Cámara ${idx + 1}`,
        }));
      setDevices(cameras);
    } catch {
      // Ignorar si el navegador bloquea enumerateDevices antes de dar permisos
    }
  }, []);

  const stopCamera = useCallback(() => {
    requestIdRef.current += 1;
    stopStreamTracks(streamRef.current);
    streamRef.current = null;
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setIsStreaming(false);
  }, []);

  const startCamera = useCallback(
    async (deviceId?: string) => {
      setError(null);
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setError(
          "Tu navegador no soporta captura de cámara (getUserMedia) o requiere contexto seguro (localhost/HTTPS)."
        );
        return;
      }

      stopStreamTracks(streamRef.current);
      streamRef.current = null;
      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }
      setIsStreaming(false);

      const reqId = ++requestIdRef.current;
      const targetDevice = deviceId ?? selectedDeviceId;

      const videoConstraints: MediaTrackConstraints = targetDevice
        ? {
            deviceId: { exact: targetDevice },
            width: { ideal: 1280 },
            height: { ideal: 720 },
          }
        : {
            width: { ideal: 1280 },
            height: { ideal: 720 },
            facingMode: "user",
          };

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: videoConstraints,
          audio: false,
        });

        if (!mountedRef.current || reqId !== requestIdRef.current) {
          stopStreamTracks(stream);
          return;
        }

        const videoTrack = stream.getVideoTracks()[0];
        if (videoTrack) {
          const activeId = videoTrack.getSettings().deviceId;
          if (activeId) {
            setSelectedDeviceId(activeId);
          }
          videoTrack.addEventListener(
            "ended",
            () => {
              if (mountedRef.current && streamRef.current === stream) {
                streamRef.current = null;
                if (videoRef.current) {
                  videoRef.current.srcObject = null;
                }
                setIsStreaming(false);
                setError("La cámara se desconectó o dejó de transmitir.");
              }
            },
            { once: true }
          );
        }

        streamRef.current = stream;
        const videoEl = videoRef.current;
        if (videoEl) {
          videoEl.srcObject = stream;
          await videoEl.play();
        }
        if (!mountedRef.current || reqId !== requestIdRef.current) {
          stopStreamTracks(stream);
          return;
        }

        setIsStreaming(true);
        void refreshDevices();
      } catch (err) {
        if (!mountedRef.current || reqId !== requestIdRef.current) return;
        stopStreamTracks(streamRef.current);
        streamRef.current = null;
        setIsStreaming(false);
        setError(mapCameraError(err));
      }
    },
    [refreshDevices, selectedDeviceId]
  );

  const selectDevice = useCallback(
    async (deviceId: string) => {
      setSelectedDeviceId(deviceId);
      if (isStreaming) {
        await startCamera(deviceId);
      }
    },
    [isStreaming, startCamera]
  );

  useEffect(() => {
    mountedRef.current = true;
    void refreshDevices();

    const mediaDevices = navigator.mediaDevices;
    const handleDeviceChange = () => {
      void refreshDevices();
    };
    mediaDevices?.addEventListener?.("devicechange", handleDeviceChange);

    return () => {
      mountedRef.current = false;
      requestIdRef.current += 1;
      mediaDevices?.removeEventListener?.("devicechange", handleDeviceChange);
      stopStreamTracks(streamRef.current);
      streamRef.current = null;
    };
  }, [refreshDevices]);

  return {
    videoRef,
    isStreaming,
    error,
    devices,
    selectedDeviceId,
    startCamera,
    stopCamera,
    selectDevice,
  };
}
