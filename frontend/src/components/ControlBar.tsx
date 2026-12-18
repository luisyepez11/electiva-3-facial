import { Camera, RefreshCw, RotateCcw, Video, VideoOff } from "lucide-react";
import type { CameraDevice, ConnectionStatus } from "../types/emotion";

interface ControlBarProps {
  isStreaming: boolean;
  targetFps: number;
  connectionStatus: ConnectionStatus;
  devices: CameraDevice[];
  selectedDeviceId: string;
  onStartCamera: () => void;
  onStopCamera: () => void;
  onChangeTargetFps: (fps: number) => void;
  onResetStats: () => void;
  onReconnect: () => void;
  onSelectDevice: (deviceId: string) => void;
  onSnapshot: () => void;
}

const FPS_OPTIONS = [5, 8, 10];

export function ControlBar({
  isStreaming,
  targetFps,
  connectionStatus,
  devices,
  selectedDeviceId,
  onStartCamera,
  onStopCamera,
  onChangeTargetFps,
  onResetStats,
  onReconnect,
  onSelectDevice,
  onSnapshot,
}: ControlBarProps) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-zinc-800 bg-zinc-900/80 px-4 py-3">
      <div className="flex flex-wrap items-center gap-2.5">
        {isStreaming ? (
          <button
            type="button"
            onClick={onStopCamera}
            className="inline-flex items-center gap-2 rounded-xl bg-rose-500/90 px-4 py-2 text-sm font-semibold text-white transition hover:bg-rose-500 active:scale-[0.98]"
          >
            <VideoOff className="h-4 w-4" />
            Detener cámara
          </button>
        ) : (
          <button
            type="button"
            onClick={onStartCamera}
            className="inline-flex items-center gap-2 rounded-xl bg-emerald-500 px-4 py-2 text-sm font-semibold text-zinc-950 transition hover:bg-emerald-400 active:scale-[0.98]"
          >
            <Video className="h-4 w-4" />
            Iniciar cámara
          </button>
        )}

        <button
          type="button"
          onClick={onSnapshot}
          disabled={!isStreaming}
          title="Guardar captura con el recuadro"
          className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700/80 bg-zinc-800/80 px-3 py-2 text-xs font-medium text-zinc-200 transition hover:bg-zinc-700 disabled:cursor-not-allowed disabled:opacity-40"
        >
          <Camera className="h-3.5 w-3.5" />
          Captura
        </button>

        <button
          type="button"
          onClick={onResetStats}
          className="inline-flex items-center gap-1.5 rounded-xl border border-zinc-700/80 bg-zinc-800/80 px-3 py-2 text-xs font-medium text-zinc-200 transition hover:bg-zinc-700"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          Reiniciar métricas
        </button>

        {isStreaming &&
          (connectionStatus === "disconnected" || connectionStatus === "error") && (
            <button
              type="button"
              onClick={onReconnect}
              className="inline-flex items-center gap-1.5 rounded-xl border border-amber-500/40 bg-amber-500/15 px-3 py-2 text-xs font-medium text-amber-200 transition hover:bg-amber-500/25"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Reconectar WS
            </button>
          )}
      </div>

      <div className="flex flex-wrap items-center gap-3">
        {devices.length > 1 && (
          <select
            value={selectedDeviceId}
            onChange={(e) => onSelectDevice(e.target.value)}
            aria-label="Seleccionar cámara"
            className="max-w-[180px] truncate rounded-xl border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-200 outline-none focus:border-zinc-600"
          >
            {devices.map((d) => (
              <option key={d.deviceId} value={d.deviceId}>
                {d.label}
              </option>
            ))}
          </select>
        )}

        <div className="flex items-center gap-2">
          <span className="text-xs text-zinc-400">Envío WS:</span>
          <div className="inline-flex rounded-xl border border-zinc-800 bg-zinc-950 p-1">
            {FPS_OPTIONS.map((fps) => (
              <button
                key={fps}
                type="button"
                onClick={() => onChangeTargetFps(fps)}
                className={`rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                  targetFps === fps
                    ? "bg-zinc-800 text-zinc-100 shadow-sm"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                {fps} FPS
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
