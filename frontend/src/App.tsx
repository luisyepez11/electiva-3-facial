import { useCallback, useRef, useState } from "react";
import { Sparkles } from "lucide-react";
import { CameraViewer } from "./components/CameraViewer";
import { ControlBar } from "./components/ControlBar";
import { StatusPanel } from "./components/StatusPanel";
import { useEmotionSocket } from "./hooks/useEmotionSocket";
import { useWebcam } from "./hooks/useWebcam";
import { captureSnapshot } from "./utils/overlay";

export function App() {
  const [targetFps, setTargetFps] = useState(8);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const {
    videoRef,
    isStreaming,
    error: cameraError,
    devices,
    selectedDeviceId,
    startCamera,
    stopCamera,
    selectDevice,
  } = useWebcam();

  const {
    connectionStatus,
    connectionError,
    prediction,
    inferenceFps,
    history,
    durations,
    backendInfo,
    reconnect,
    resetStats,
  } = useEmotionSocket({
    videoRef,
    isStreaming,
    targetFps,
  });

  const handleStartCamera = useCallback(() => {
    void startCamera();
  }, [startCamera]);

  const handleSnapshot = useCallback(() => {
    const video = videoRef.current;
    if (!video) return;
    captureSnapshot(video, overlayCanvasRef.current, true);
  }, [videoRef]);

  const detectorLabel =
    backendInfo?.detector === "haar" ? "Haar Cascade" : "YuNet";
  const modelLabel =
    backendInfo?.mode === "binary" ? "Modelo propio" : "FER+";

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      <header className="border-b border-zinc-800/80 bg-zinc-950/80 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-4 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-emerald-500/30 bg-emerald-500/10 text-emerald-400">
              <Sparkles className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight text-zinc-100 sm:text-lg">
                EmotionVision
              </h1>
              <p className="text-xs text-zinc-400">
                Detección facial con OpenCV + clasificación {backendInfo?.mode === "binary" ? "Feliz / Triste" : "Feliz / Neutral / Triste"} en tiempo real
              </p>
            </div>
          </div>

          <div className="hidden items-center gap-2 rounded-full border border-zinc-800 bg-zinc-900 px-3 py-1 text-xs text-zinc-300 sm:flex">
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                backendInfo ? "bg-emerald-400" : "bg-zinc-500"
              }`}
            />
            {backendInfo
              ? `${backendInfo.framework.toUpperCase()} · ${detectorLabel} + ${modelLabel}`
              : "Backend sin conexión"}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <section className="flex flex-col gap-4 lg:col-span-8">
            <CameraViewer
              videoRef={videoRef}
              overlayCanvasRef={overlayCanvasRef}
              isStreaming={isStreaming}
              cameraError={cameraError}
              connectionStatus={connectionStatus}
              connectionError={connectionError}
              prediction={prediction}
              onStartCamera={handleStartCamera}
              onReconnect={reconnect}
            />

            <ControlBar
              isStreaming={isStreaming}
              targetFps={targetFps}
              connectionStatus={connectionStatus}
              devices={devices}
              selectedDeviceId={selectedDeviceId}
              onStartCamera={handleStartCamera}
              onStopCamera={stopCamera}
              onChangeTargetFps={setTargetFps}
              onResetStats={resetStats}
              onReconnect={reconnect}
              onSelectDevice={(id) => void selectDevice(id)}
              onSnapshot={handleSnapshot}
            />
          </section>

          <div className="lg:col-span-4">
            <StatusPanel
              showNeutral={backendInfo?.mode !== "binary"}
              isStreaming={isStreaming}
              connectionStatus={connectionStatus}
              prediction={prediction}
              inferenceFps={inferenceFps}
              history={history}
              durations={durations}
              smoothingWindow={backendInfo?.smoothing_window ?? null}
            />
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;
