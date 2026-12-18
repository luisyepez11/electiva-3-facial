import { Activity, Clock, Frown, Meh, ScanFace, Smile, Wifi, WifiOff } from "lucide-react";
import type {
  ConnectionStatus,
  EmotionResponse,
  HistoryItem,
  SessionDurations,
} from "../types/emotion";

interface StatusPanelProps {
  showNeutral: boolean;
  isStreaming: boolean;
  connectionStatus: ConnectionStatus;
  prediction: EmotionResponse;
  inferenceFps: number;
  history: HistoryItem[];
  durations: SessionDurations;
  smoothingWindow: number | null;
}

function formatDuration(ms: number): string {
  const totalSec = Math.floor(ms / 1000);
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function ConnectionBadge({ status }: { status: ConnectionStatus }) {
  const styles: Record<
    ConnectionStatus,
    { label: string; dot: string; badge: string }
  > = {
    idle: {
      label: "En espera",
      dot: "bg-zinc-500",
      badge: "border-zinc-700/80 bg-zinc-800/60 text-zinc-300",
    },
    connecting: {
      label: "Conectando…",
      dot: "bg-amber-400 animate-pulse",
      badge: "border-amber-500/40 bg-amber-500/10 text-amber-200",
    },
    connected: {
      label: "Conectado",
      dot: "bg-emerald-400 animate-pulse",
      badge: "border-emerald-500/40 bg-emerald-500/10 text-emerald-200",
    },
    disconnected: {
      label: "Desconectado",
      dot: "bg-rose-400",
      badge: "border-rose-500/40 bg-rose-500/10 text-rose-200",
    },
    error: {
      label: "Error WS",
      dot: "bg-rose-500",
      badge: "border-rose-500/40 bg-rose-500/10 text-rose-200",
    },
  };

  const current = styles[status];
  return (
    <span
      className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium ${current.badge}`}
    >
      <span className={`h-2 w-2 rounded-full ${current.dot}`} />
      {current.label}
    </span>
  );
}

export function StatusPanel({
  showNeutral,
  isStreaming,
  connectionStatus,
  prediction,
  inferenceFps,
  history,
  durations,
  smoothingWindow,
}: StatusPanelProps) {
  const hasFace = isStreaming && prediction.face_detected && prediction.emotion;
  const isHappy = hasFace && prediction.emotion === "feliz";
  const isSad = hasFace && prediction.emotion === "triste";
  const isNeutral = hasFace && prediction.emotion === "neutral";
  const confidence = hasFace ? Math.min(100, Math.max(0, prediction.confidence)) : 0;

  const totalDurationMs = durations.felizMs + durations.tristeMs + durations.neutralMs;
  const felizShare =
    totalDurationMs > 0 ? (durations.felizMs / totalDurationMs) * 100 : 0;

  const heroCardBorder = isHappy
    ? "border-emerald-500/40 bg-gradient-to-br from-emerald-950/50 via-zinc-900 to-zinc-900"
    : isSad
      ? "border-blue-500/40 bg-gradient-to-br from-blue-950/50 via-zinc-900 to-zinc-900"
      : "border-zinc-800 bg-zinc-900/80";

  return (
    <aside className="flex flex-col gap-4">
      {/* Tarjeta principal de emoción */}
      <div className={`rounded-2xl border p-5 transition-colors duration-300 ${heroCardBorder}`}>
        <div className="flex items-center justify-between">
          <span className="text-xs font-semibold tracking-wider text-zinc-400 uppercase">
            Emoción detectada
          </span>
          {hasFace && smoothingWindow !== null && (
            <span
              className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                isHappy
                  ? "bg-emerald-500/15 text-emerald-300"
                  : isNeutral ? "bg-zinc-700 text-zinc-200" : "bg-blue-500/15 text-blue-300"
              }`}
            >
              Suavizado {smoothingWindow}f
            </span>
          )}
        </div>

        <div className="mt-4 flex items-center gap-4">
          <div
            className={`flex h-16 w-16 shrink-0 items-center justify-center rounded-2xl border transition-all duration-300 ${
              isHappy
                ? "border-emerald-400/40 bg-emerald-500/15 text-emerald-400"
                : isSad
                  ? "border-blue-400/40 bg-blue-500/15 text-blue-400"
                  : "border-zinc-800 bg-zinc-950/70 text-zinc-500"
            }`}
          >
            {isHappy ? (
              <Smile className="h-9 w-9" />
            ) : isSad ? (
              <Frown className="h-9 w-9" />
            ) : isNeutral ? (
              <Meh className="h-9 w-9" />
            ) : (
              <ScanFace className="h-9 w-9" />
            )}
          </div>

          <div className="min-w-0">
            <div
              className={`text-3xl font-bold tracking-tight ${
                isHappy
                  ? "text-emerald-300"
                  : isSad
                    ? "text-blue-300"
                    : "text-zinc-300"
              }`}
            >
              {isHappy ? "Feliz" : isSad ? "Triste" : isNeutral ? "Neutral" : isStreaming ? "Sin rostro" : "Inactivo"}
            </div>
            <p className="mt-0.5 text-xs text-zinc-400">
              {isHappy
                ? "Expresión positiva detectada"
                : isSad
                  ? "Expresión triste detectada"
                  : isNeutral ? "Expresión neutral detectada" : isStreaming
                    ? "Ubica tu rostro frente a la cámara"
                    : "Inicia la cámara para clasificar"}
            </p>
          </div>
        </div>

        {/* Barra de porcentaje de confianza */}
        <div className="mt-5 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="text-zinc-400">Confianza del modelo</span>
            <span className="font-mono font-semibold text-zinc-100">
              {hasFace ? `${confidence.toFixed(1)}%` : "--"}
            </span>
          </div>
          <div className="h-2.5 w-full overflow-hidden rounded-full bg-zinc-800">
            <div
              className={`h-full rounded-full transition-all duration-200 ${
                isHappy
                  ? "bg-gradient-to-r from-emerald-500 to-teal-400"
                  : isSad
                    ? "bg-gradient-to-r from-blue-600 to-sky-400"
                    : "bg-zinc-600"
              }`}
              style={{ width: `${confidence}%` }}
            />
          </div>

          {hasFace && prediction.scores && (
            <div className="grid grid-cols-2 gap-2 pt-2 text-xs">
              <div className="flex items-center justify-between rounded-lg border border-zinc-800/80 bg-zinc-950/60 px-2.5 py-1.5">
                <span className="text-emerald-400">Feliz</span>
                <span className="font-mono text-zinc-200">
                  {prediction.scores.feliz.toFixed(1)}%
                </span>
              </div>
              <div className="flex items-center justify-between rounded-lg border border-zinc-800/80 bg-zinc-950/60 px-2.5 py-1.5">
                <span className="text-blue-400">Triste</span>
                <span className="font-mono text-zinc-200">
                  {prediction.scores.triste.toFixed(1)}%
                </span>
              </div>
              {prediction.scores.neutral !== undefined && (
                <div className="col-span-2 flex justify-between rounded-lg border border-zinc-800 bg-zinc-950/60 px-2.5 py-1.5">
                  <span>Neutral</span>
                  <span className="font-mono">{prediction.scores.neutral.toFixed(1)}%</span>
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Contador minimalista de tiempo por estado e historial reciente */}
      <div className="rounded-2xl border border-zinc-800 bg-zinc-900/80 p-5">
        <div className="flex items-center gap-2 text-xs font-semibold tracking-wider text-zinc-400 uppercase">
          <Clock className="h-3.5 w-3.5" />
          Tiempo en cada estado
        </div>

        <div className="mt-3 grid grid-cols-2 gap-3">
          <div className="rounded-xl border border-emerald-500/20 bg-emerald-500/5 p-3">
            <div className="text-xs text-emerald-300/90">Feliz</div>
            <div className="mt-1 font-mono text-xl font-semibold text-emerald-200">
              {formatDuration(durations.felizMs)}
            </div>
          </div>
          <div className="rounded-xl border border-blue-500/20 bg-blue-500/5 p-3">
            <div className="text-xs text-blue-300/90">Triste</div>
            <div className="mt-1 font-mono text-xl font-semibold text-blue-200">
              {formatDuration(durations.tristeMs)}
            </div>
          </div>
          {showNeutral && (
            <div className="col-span-2 flex items-center justify-between rounded-xl border border-zinc-700 bg-zinc-800/50 p-3">
              <span className="text-xs text-zinc-300">Neutral</span>
              <span className="font-mono text-xl font-semibold">{formatDuration(durations.neutralMs)}</span>
            </div>
          )}
        </div>

        {totalDurationMs > 0 && (
          <div className="mt-3 flex h-1.5 w-full overflow-hidden rounded-full bg-blue-500/40">
            <div
              className="h-full bg-emerald-500 transition-all duration-300"
              style={{ width: `${felizShare}%` }}
            />
            <div className="h-full bg-zinc-400" style={{ width: `${100 * durations.neutralMs / totalDurationMs}%` }} />
          </div>
        )}

        <div className="mt-4 border-t border-zinc-800/80 pt-3">
          <div className="text-xs font-medium text-zinc-400">
            Últimos cambios detectados
          </div>
          {history.length === 0 ? (
            <p className="mt-2 text-xs text-zinc-500">
              Aún no se registran transiciones en esta sesión.
            </p>
          ) : (
            <ul className="mt-2 space-y-1.5">
              {history.map((item) => (
                <li
                  key={item.id}
                  className="flex items-center justify-between rounded-lg bg-zinc-950/60 px-2.5 py-1.5 text-xs"
                >
                  <span className="flex items-center gap-2 font-medium text-zinc-200">
                    <span
                      className={`h-2 w-2 rounded-full ${
                        item.emotion === "feliz"
                          ? "bg-emerald-400"
                          : item.emotion === "neutral" ? "bg-zinc-400" : "bg-blue-400"
                      }`}
                    />
                    {item.emotion === "feliz" ? "Feliz" : item.emotion === "neutral" ? "Neutral" : "Triste"}
                  </span>
                  <span className="font-mono text-zinc-400">
                    {Math.round(item.confidence)}% · {item.timestamp}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      {/* Estado de WebSocket y telemetría de inferencia */}
      <div className="rounded-2xl border border-zinc-800 bg-zinc-900/80 p-5">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2 text-xs font-semibold tracking-wider text-zinc-400 uppercase">
            {connectionStatus === "connected" ? (
              <Wifi className="h-3.5 w-3.5 text-emerald-400" />
            ) : (
              <WifiOff className="h-3.5 w-3.5 text-zinc-400" />
            )}
            Conexión WebSocket
          </div>
          <ConnectionBadge status={connectionStatus} />
        </div>

        <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
          <div className="rounded-xl border border-zinc-800/80 bg-zinc-950/60 p-3">
            <div className="flex items-center gap-1.5 text-zinc-400">
              <Activity className="h-3.5 w-3.5" />
              FPS Inferencia
            </div>
            <div className="mt-1 font-mono text-lg font-semibold text-zinc-100">
              {isStreaming ? `${inferenceFps} fps` : "--"}
            </div>
          </div>

          <div className="rounded-xl border border-zinc-800/80 bg-zinc-950/60 p-3">
            <div className="text-zinc-400">Latencia Backend</div>
            <div className="mt-1 font-mono text-lg font-semibold text-zinc-100">
              {isStreaming && prediction.inference_ms
                ? `${prediction.inference_ms.toFixed(1)} ms`
                : "--"}
            </div>
          </div>
        </div>
      </div>
    </aside>
  );
}
