import { useState } from "react";
import { Sparkles } from "lucide-react";
import { CameraViewer } from "./components/CameraViewer";
import { ControlBar } from "./components/ControlBar";
import { StatusPanel } from "./components/StatusPanel";
import { useEmotionSocket } from "./hooks/useEmotionSocket";
import { useWebcam } from "./hooks/useWebcam";

export function App() {
  const [targetFps, setTargetFps] = useState(8);
  const { videoRef, isStreaming, error: cameraError, startCamera, stopCamera } =
    useWebcam();

  const {
    connectionStatus,
    connectionError,
    prediction,
    inferenceFps,
    history,
    durations,
    reconnect,
    resetStats,
  } = useEmotionSocket({
    videoRef,
    isStreaming,
    targetFps,
  });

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
                Detección facial con OpenCV + clasificación Feliz / Triste en tiempo real
              </p>
            </div>
          </div>

          <div className="hidden items-center gap-2 rounded-full border border-zinc-800 bg-zinc-900 px-3 py-1 text-xs text-zinc-300 sm:flex">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
            ONNX Runtime · YuNet + FER+
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <section className="flex flex-col gap-4 lg:col-span-8">
            <CameraViewer
              videoRef={videoRef}
              isStreaming={isStreaming}
              cameraError={cameraError}
              connectionStatus={connectionStatus}
              connectionError={connectionError}
              prediction={prediction}
              onStartCamera={startCamera}
              onReconnect={reconnect}
            />

            <ControlBar
              isStreaming={isStreaming}
              targetFps={targetFps}
              connectionStatus={connectionStatus}
              onStartCamera={startCamera}
              onStopCamera={stopCamera}
              onChangeTargetFps={setTargetFps}
              onResetStats={resetStats}
              onReconnect={reconnect}
            />
          </section>

          <div className="lg:col-span-4">
            <StatusPanel
              isStreaming={isStreaming}
              connectionStatus={connectionStatus}
              prediction={prediction}
              inferenceFps={inferenceFps}
              history={history}
              durations={durations}
            />
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;
