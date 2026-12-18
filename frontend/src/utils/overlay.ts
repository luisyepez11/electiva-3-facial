import type { EmotionLabel, NormalizedBBox } from "../types/emotion";

export interface CanvasRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/**
 * Convierte coordenadas normalizadas (0..1) del frame original de la cámara
 * al sistema de coordenadas del `<canvas>` superpuesto sobre un `<video>` con
 * `object-cover` y modo espejo (`scale-x-[-1]`).
 */
export function mapNormalizedBBoxToCanvas(
  bbox: NormalizedBBox,
  videoWidth: number,
  videoHeight: number,
  canvasWidth: number,
  canvasHeight: number,
  mirrored = true
): CanvasRect {
  const safeVideoW = Math.max(1, videoWidth);
  const safeVideoH = Math.max(1, videoHeight);

  // Coordenada horizontal invertida cuando el video tiene scale-x-[-1]
  const normX = mirrored ? 1 - (bbox.x + bbox.w) : bbox.x;
  const normY = bbox.y;

  // Escala equivalente a CSS object-cover
  const scale = Math.max(canvasWidth / safeVideoW, canvasHeight / safeVideoH);
  const renderedWidth = safeVideoW * scale;
  const renderedHeight = safeVideoH * scale;
  const offsetX = (canvasWidth - renderedWidth) / 2;
  const offsetY = (canvasHeight - renderedHeight) / 2;

  return {
    x: offsetX + normX * renderedWidth,
    y: offsetY + normY * renderedHeight,
    w: bbox.w * renderedWidth,
    h: bbox.h * renderedHeight,
  };
}

export function lerpBBox(
  prev: CanvasRect | null,
  next: CanvasRect,
  alpha = 0.35
): CanvasRect {
  if (!prev) {
    return next;
  }
  return {
    x: prev.x + (next.x - prev.x) * alpha,
    y: prev.y + (next.y - prev.y) * alpha,
    w: prev.w + (next.w - prev.w) * alpha,
    h: prev.h + (next.h - prev.h) * alpha,
  };
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
): void {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.lineTo(x + w - radius, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
  ctx.lineTo(x + w, y + h - radius);
  ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
  ctx.lineTo(x + radius, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
  ctx.lineTo(x, y + radius);
  ctx.quadraticCurveTo(x, y, x + radius, y);
  ctx.closePath();
}

export function drawFaceOverlay(
  ctx: CanvasRenderingContext2D,
  rect: CanvasRect,
  emotion: EmotionLabel,
  confidence: number
): void {
  const isHappy = emotion === "feliz";
  const isSad = emotion === "triste";

  const strokeColor = isHappy
    ? "#10b981" // emerald-500
    : isSad
      ? "#3b82f6" // blue-500
      : "#a1a1aa"; // zinc-400

  const glowColor = isHappy
    ? "rgba(16, 185, 129, 0.35)"
    : isSad
      ? "rgba(59, 130, 246, 0.35)"
      : "rgba(161, 161, 170, 0.2)";

  const fillTint = isHappy
    ? "rgba(16, 185, 129, 0.08)"
    : isSad
      ? "rgba(59, 130, 246, 0.08)"
      : "rgba(161, 161, 170, 0.05)";

  ctx.save();

  // Relleno sutil y borde principal redondeado
  drawRoundedRect(ctx, rect.x, rect.y, rect.w, rect.h, 14);
  ctx.fillStyle = fillTint;
  ctx.fill();

  ctx.lineWidth = 2;
  ctx.strokeStyle = strokeColor;
  ctx.shadowColor = glowColor;
  ctx.shadowBlur = 16;
  ctx.stroke();

  // Esquinas acentuadas estilo visor de visión por computador
  ctx.shadowBlur = 0;
  ctx.lineWidth = 4;
  ctx.lineCap = "round";
  const cornerLen = Math.max(14, Math.min(28, Math.min(rect.w, rect.h) * 0.22));
  const { x, y, w, h } = rect;

  const corners: Array<[number, number, number, number, number, number]> = [
    [x, y + cornerLen, x, y, x + cornerLen, y],
    [x + w - cornerLen, y, x + w, y, x + w, y + cornerLen],
    [x, y + h - cornerLen, x, y + h, x + cornerLen, y + h],
    [x + w - cornerLen, y + h, x + w, y + h, x + w, y + h - cornerLen],
  ];

  for (const [x1, y1, cx, cy, x2, y2] of corners) {
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(cx, cy);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }

  // Etiqueta flotante legible (sin efecto espejo)
  if (emotion) {
    const labelName = isHappy ? "Feliz" : isSad ? "Triste" : "Neutral";
    const text = `${labelName} · ${Math.round(confidence)}%`;
    ctx.font = '600 13px Inter, ui-sans-serif, system-ui, sans-serif';
    const textMetrics = ctx.measureText(text);
    const pillW = textMetrics.width + 24;
    const pillH = 28;
    const pillX = Math.max(8, Math.min(ctx.canvas.width - pillW - 8, x));
    const pillY = y >= pillH + 10 ? y - pillH - 8 : y + 8;

    drawRoundedRect(ctx, pillX, pillY, pillW, pillH, 999);
    ctx.fillStyle = isHappy
      ? "rgba(6, 78, 59, 0.92)"
      : isSad ? "rgba(30, 58, 138, 0.92)" : "rgba(63, 63, 70, 0.92)";
    ctx.fill();

    ctx.lineWidth = 1.5;
    ctx.strokeStyle = strokeColor;
    ctx.stroke();

    ctx.fillStyle = "#f4f4f5";
    ctx.textBaseline = "middle";
    ctx.fillText(text, pillX + 12, pillY + pillH / 2 + 0.5);
  }

  ctx.restore();
}

export function captureSnapshot(
  video: HTMLVideoElement,
  overlayCanvas: HTMLCanvasElement | null,
  mirrored: boolean
): void {
  if (video.videoWidth === 0 || video.videoHeight === 0) return;

  const outCanvas = document.createElement("canvas");
  outCanvas.width = video.videoWidth;
  outCanvas.height = video.videoHeight;
  const ctx = outCanvas.getContext("2d");
  if (!ctx) return;

  ctx.save();
  if (mirrored) {
    ctx.translate(outCanvas.width, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(video, 0, 0, outCanvas.width, outCanvas.height);
  ctx.restore();

  if (overlayCanvas && overlayCanvas.width > 0 && overlayCanvas.height > 0) {
    const scale = Math.max(
      overlayCanvas.width / outCanvas.width,
      overlayCanvas.height / outCanvas.height
    );
    const renderedW = outCanvas.width * scale;
    const renderedH = outCanvas.height * scale;
    const offsetX = (overlayCanvas.width - renderedW) / 2;
    const offsetY = (overlayCanvas.height - renderedH) / 2;

    ctx.drawImage(
      overlayCanvas,
      0,
      0,
      overlayCanvas.width,
      overlayCanvas.height,
      -offsetX / scale,
      -offsetY / scale,
      overlayCanvas.width / scale,
      overlayCanvas.height / scale
    );
  }

  const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
  const link = document.createElement("a");
  link.download = `emotionvision-${stamp}.png`;
  link.href = outCanvas.toDataURL("image/png");
  link.click();
}
