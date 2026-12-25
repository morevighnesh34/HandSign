import React, { useEffect, useRef, useState } from 'react';
import type { LandmarkPayload } from '../types/handsign';

const HAND_EDGES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17],
];

// Matches hand_tracking/face.py FACE_CONTOUR_SLICES: jaw, brows, eyes, nose bridge, outer mouth.
const FACE_CONTOUR_SLICES: Array<[number, number, boolean]> = [
  [0, 5, false],
  [5, 8, false],
  [8, 11, false],
  [11, 15, true],
  [15, 19, true],
  [19, 25, false],
  [25, 29, true],
];

const TIPS = new Set([4, 8, 12, 16, 20]);

export interface RealLandmarkCanvasProps {
  landmarks: LandmarkPayload | null;
  visible: boolean;
  showLinks?: boolean;
  mirrored?: boolean;
  accentHex?: string;
  frameWidth?: number;
  frameHeight?: number;
  fitMode?: 'contain' | 'cover';
  landmarkSubRef?: React.MutableRefObject<((payload: LandmarkPayload | null) => void) | null>;
  subscribeLandmarks?: (listener: (payload: LandmarkPayload | null) => void) => () => void;
}

/** Project a normalized [0..1] landmark coordinate onto the rendered CSS canvas under contain or cover fit. */
export function projectNormalizedPoint(
  pt: readonly [number, number],
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
  fitMode: 'contain' | 'cover',
  mirrored: boolean,
): [number, number] {
  const nx = mirrored ? 1 - pt[0] : pt[0];
  const ny = pt[1];
  const safeSrcW = Math.max(1, srcW);
  const safeSrcH = Math.max(1, srcH);
  const safeDstW = Math.max(1, dstW);
  const safeDstH = Math.max(1, dstH);
  const scale = fitMode === 'cover'
    ? Math.max(safeDstW / safeSrcW, safeDstH / safeSrcH)
    : Math.min(safeDstW / safeSrcW, safeDstH / safeSrcH);
  const drawW = safeSrcW * scale;
  const drawH = safeSrcH * scale;
  const offsetX = (safeDstW - drawW) * 0.5;
  const offsetY = (safeDstH - drawH) * 0.5;
  return [offsetX + nx * drawW, offsetY + ny * drawH];
}

function drawLandmarksToCanvas(
  canvas: HTMLCanvasElement,
  landmarks: LandmarkPayload | null,
  visible: boolean,
  showLinks: boolean,
  mirrored: boolean,
  accentHex: string,
  srcW: number,
  srcH: number,
  fitMode: 'contain' | 'cover',
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);

  if (!visible || !landmarks) return;

  const px = (pt: [number, number]) => projectNormalizedPoint(pt, srcW, srcH, width, height, fitMode, mirrored);

  // 1. Upper body torso & shoulders
  const body = landmarks.upper_body;
  if (body) {
    ctx.save();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.85)';
    ctx.lineWidth = 2.2;
    const drawSeg = (a: [number, number] | null, b: [number, number] | null) => {
      if (!a || !b) return;
      const [x1, y1] = px(a);
      const [x2, y2] = px(b);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    };
    drawSeg(body.left_shoulder, body.right_shoulder);
    drawSeg(body.left_shoulder, body.left_elbow);
    drawSeg(body.right_shoulder, body.right_elbow);
    drawSeg(body.left_elbow, body.left_wrist);
    drawSeg(body.right_elbow, body.right_wrist);
    drawSeg(body.shoulder_midpoint, body.chest);

    const anchors: Array<[string, [number, number] | null, string]> = [
      ['L.SH', body.left_shoulder, '#38BDF8'],
      ['R.SH', body.right_shoulder, '#38BDF8'],
      ['MID', body.shoulder_midpoint, '#0EA5E9'],
      ['CHEST', body.chest, '#F59E0B'],
    ];
    anchors.forEach(([_label, pt, color]) => {
      if (!pt) return;
      const [x, y] = px(pt);
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x, y, 4.5, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.restore();
  }

  // 2. Face anchors (nose, mouth corners, chin, eyes, contour)
  const face = landmarks.face;
  if (face) {
    ctx.save();
    if (face.contour.length >= 29) {
      ctx.strokeStyle = 'rgba(16, 185, 129, 0.55)';
      ctx.lineWidth = 1.4;
      FACE_CONTOUR_SLICES.forEach(([start, end, closed]) => {
        ctx.beginPath();
        for (let idx = start; idx < end; idx += 1) {
          const [x, y] = px(face.contour[idx]);
          if (idx === start) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        if (closed) ctx.closePath();
        ctx.stroke();
      });
    } else if (face.contour.length > 2) {
      ctx.strokeStyle = 'rgba(16, 185, 129, 0.45)';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      face.contour.forEach((pt, idx) => {
        const [x, y] = px(pt);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.closePath();
      ctx.stroke();
    }
    ctx.strokeStyle = 'rgba(16, 185, 129, 0.75)';
    ctx.lineWidth = 1.5;
    const [mlx, mly] = px(face.mouth_left);
    const [mrx, mry] = px(face.mouth_right);
    ctx.beginPath();
    ctx.moveTo(mlx, mly);
    ctx.lineTo(mrx, mry);
    ctx.stroke();

    [
      { pt: face.nose, color: '#10B981', r: 3.5 },
      { pt: face.mouth, color: '#34D399', r: 3.5 },
      { pt: face.chin, color: '#FBBF24', r: 4.2 },
      { pt: face.eye_a, color: '#6EE7B7', r: 2.5 },
      { pt: face.eye_b, color: '#6EE7B7', r: 2.5 },
    ].forEach((item) => {
      const [x, y] = px(item.pt);
      ctx.fillStyle = item.color;
      ctx.beginPath();
      ctx.arc(x, y, item.r, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.restore();
  }

  // 3. Hand skeletons + optional links to body anchors
  landmarks.hands.forEach((hand) => {
    if (!hand.points || hand.points.length < 21) return;
    const isLeft = hand.handedness.toLowerCase().includes('left');
    const primaryColor = isLeft ? '#38BDF8' : accentHex;

    if (showLinks && (face || body)) {
      const wrist = px(hand.points[0]);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = 'rgba(250, 204, 21, 0.5)';
      ctx.lineWidth = 1.25;
      if (face) {
        const chin = px(face.chin);
        ctx.beginPath();
        ctx.moveTo(wrist[0], wrist[1]);
        ctx.lineTo(chin[0], chin[1]);
        ctx.stroke();
      }
      if (body?.chest) {
        const chest = px(body.chest);
        ctx.beginPath();
        ctx.moveTo(wrist[0], wrist[1]);
        ctx.lineTo(chest[0], chest[1]);
        ctx.stroke();
      }
      ctx.restore();
    }

    ctx.save();
    ctx.strokeStyle = 'rgba(244, 244, 245, 0.8)';
    ctx.lineWidth = 2;
    HAND_EDGES.forEach(([a, b]) => {
      const [x1, y1] = px(hand.points[a]);
      const [x2, y2] = px(hand.points[b]);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    });

    hand.points.forEach((pt, idx) => {
      const [x, y] = px(pt);
      const isTip = TIPS.has(idx);
      ctx.fillStyle = isTip || idx === 0 ? primaryColor : '#FFFFFF';
      ctx.strokeStyle = '#09090B';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(x, y, isTip ? 4.3 : 2.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    });
    ctx.restore();
  });
}

/**
 * High-frequency canvas drawing real MediaPipe hand, face, and upper-body landmarks
 * synced over the live video aspect ratio without causing DOM node churn or root re-renders.
 */
export const RealLandmarkCanvas: React.FC<RealLandmarkCanvasProps> = ({
  landmarks,
  visible,
  showLinks = true,
  mirrored = false,
  accentHex = '#6366F1',
  frameWidth = 640,
  frameHeight = 480,
  fitMode = 'contain',
  landmarkSubRef,
  subscribeLandmarks,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const srcW = Math.max(160, Math.round(frameWidth || 640));
  const srcH = Math.max(120, Math.round(frameHeight || 480));
  const [boxSize, setBoxSize] = useState<{ w: number; h: number }>({ w: srcW, h: srcH });
  const latestPayloadRef = useRef<LandmarkPayload | null>(landmarks);

  useEffect(() => {
    if (landmarks === null || (!subscribeLandmarks && !landmarkSubRef)) {
      latestPayloadRef.current = landmarks;
    }
  }, [landmarks, subscribeLandmarks, landmarkSubRef]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const syncRect = () => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width >= 32 && rect.height >= 32) {
        const nextW = Math.round(rect.width);
        const nextH = Math.round(rect.height);
        setBoxSize((prev) => (prev.w === nextW && prev.h === nextH ? prev : { w: nextW, h: nextH }));
      }
    };
    syncRect();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(syncRect);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [srcW, srcH, fitMode]);

  const canvasW = boxSize.w >= 32 ? boxSize.w : srcW;
  const canvasH = boxSize.h >= 32 ? boxSize.h : srcH;

  useEffect(() => {
    if (canvasRef.current) {
      drawLandmarksToCanvas(
        canvasRef.current,
        latestPayloadRef.current ?? landmarks,
        visible,
        showLinks,
        mirrored,
        accentHex,
        srcW,
        srcH,
        fitMode,
      );
    }
  }, [landmarks, visible, showLinks, mirrored, accentHex, srcW, srcH, canvasW, canvasH, fitMode]);

  useEffect(() => {
    const drawNow = (payload: LandmarkPayload | null) => {
      latestPayloadRef.current = payload;
      if (canvasRef.current) {
        drawLandmarksToCanvas(
          canvasRef.current,
          payload,
          visible,
          showLinks,
          mirrored,
          accentHex,
          srcW,
          srcH,
          fitMode,
        );
      }
    };
    const cleanups: Array<() => void> = [];
    if (subscribeLandmarks) {
      cleanups.push(subscribeLandmarks(drawNow));
    }
    if (landmarkSubRef && !subscribeLandmarks) {
      landmarkSubRef.current = drawNow;
      cleanups.push(() => {
        if (landmarkSubRef.current === drawNow) {
          landmarkSubRef.current = null;
        }
      });
    }
    return () => {
      cleanups.forEach((fn) => fn());
    };
  }, [subscribeLandmarks, landmarkSubRef, visible, showLinks, mirrored, accentHex, srcW, srcH, canvasW, canvasH, fitMode]);

  return (
    <canvas
      ref={canvasRef}
      width={canvasW}
      height={canvasH}
      aria-hidden="true"
      className="absolute inset-0 w-full h-full pointer-events-none"
    />
  );
};
