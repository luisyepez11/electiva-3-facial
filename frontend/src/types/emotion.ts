export type EmotionLabel = "feliz" | "triste" | "neutral" | null;

export interface NormalizedBBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface EmotionScores {
  feliz: number;
  triste: number;
  neutral?: number;
}

export interface EmotionResponse {
  face_detected: boolean;
  bbox: NormalizedBBox | null;
  emotion: EmotionLabel;
  confidence: number;
  inference_ms?: number;
  scores?: EmotionScores | null;
  error?: string;
}

export type ConnectionStatus =
  | "idle"
  | "connecting"
  | "connected"
  | "disconnected"
  | "error";

export interface HistoryItem {
  id: string;
  emotion: Exclude<EmotionLabel, null>;
  confidence: number;
  timestamp: string;
}

export interface SessionDurations {
  felizMs: number;
  tristeMs: number;
  neutralMs: number;
}

export interface BackendInfo {
  status: string;
  model_loaded: boolean;
  framework: string;
  mode: string;
  detector: string | null;
  model_path: string;
  smoothing_window: number;
}

export interface CameraDevice {
  deviceId: string;
  label: string;
}
