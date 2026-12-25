export interface BrowserCameraDevice {
  deviceId: string;
  label: string;
}

export interface CameraOpenResult {
  ok: boolean;
  stream?: MediaStream;
  errorType?: 'https_required' | 'permission_denied' | 'not_found' | 'unsupported' | 'unknown';
  message?: string;
}

export function isSecureMediaContext(): boolean {
  if (typeof window === 'undefined') return false;
  if (window.isSecureContext) return true;
  const host = window.location.hostname;
  return host === 'localhost' || host === '127.0.0.1';
}

export async function listBrowserCameras(): Promise<BrowserCameraDevice[]> {
  if (typeof navigator === 'undefined' || !navigator.mediaDevices?.enumerateDevices) {
    return [];
  }
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices
      .filter((d) => d.kind === 'videoinput')
      .map((d, idx) => ({
        deviceId: d.deviceId,
        label: d.label || `Browser Camera ${idx + 1}`,
      }));
  } catch {
    return [];
  }
}

export function getRecommendedStreamProfile(isMobile: boolean): {
  maxWidth: number;
  jpegQuality: number;
  maxFps: number;
} {
  if (isMobile) {
    return { maxWidth: 400, jpegQuality: 0.58, maxFps: 30 };
  }
  return { maxWidth: 512, jpegQuality: 0.68, maxFps: 30 };
}

export async function openBrowserCamera(opts: {
  deviceId?: string;
  facingMode?: 'user' | 'environment';
  resolution?: '640x480' | '1280x720';
}): Promise<CameraOpenResult> {
  if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
    if (!isSecureMediaContext()) {
      return {
        ok: false,
        errorType: 'https_required',
        message:
          'Mobile browsers require HTTPS for device camera access over Wi-Fi. Either open HandSign over HTTPS, use the HandSign Android app, or switch Camera Source to Host PC Webcam.',
      };
    }
    return {
      ok: false,
      errorType: 'unsupported',
      message: 'This runtime does not expose camera capture (getUserMedia). Try Host PC Webcam or an updated browser.',
    };
  }

  const [w, h] = (opts.resolution || '640x480').split('x').map(Number);
  const videoConstraint: MediaTrackConstraints = {
    width: { ideal: w || 640 },
    height: { ideal: h || 480 },
    frameRate: { ideal: 30, max: 30 },
    ...(opts.deviceId ? { deviceId: { exact: opts.deviceId } } : { facingMode: opts.facingMode || 'user' }),
  };

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: videoConstraint, audio: false });
    return { ok: true, stream };
  } catch (err) {
    const name = (err as Error)?.name || '';
    if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
      return {
        ok: false,
        errorType: 'permission_denied',
        message:
          'Camera permission was denied. Allow camera access in browser site settings or Android App Permissions (Settings → Apps → HandSign → Permissions → Camera), then tap Retry.',
      };
    }
    if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
      return {
        ok: false,
        errorType: 'not_found',
        message: 'No camera device found on this device. Connect a webcam or switch to Host PC Webcam.',
      };
    }
    return {
      ok: false,
      errorType: 'unknown',
      message: (err as Error)?.message || 'Unable to start browser camera.',
    };
  }
}

export function stopMediaStream(stream: MediaStream | null): void {
  if (!stream) return;
  stream.getTracks().forEach((track) => {
    try {
      track.stop();
    } catch {
      // Ignore already-stopped track errors.
    }
  });
}

function computeScaledDims(video: HTMLVideoElement, maxWidth: number): { width: number; height: number } | null {
  if (!video || video.readyState < 2 || video.videoWidth <= 0 || video.videoHeight <= 0) {
    return null;
  }
  const longest = Math.max(video.videoWidth, video.videoHeight);
  const scale = Math.min(1, maxWidth / longest);
  return {
    width: Math.max(160, Math.round(video.videoWidth * scale)),
    height: Math.max(120, Math.round(video.videoHeight * scale)),
  };
}

export function captureVideoFrameJpeg(
  video: HTMLVideoElement,
  scratchCanvas: HTMLCanvasElement,
  maxWidth = 640,
  quality = 0.72
): string | null {
  const dims = computeScaledDims(video, maxWidth);
  if (!dims) return null;
  if (scratchCanvas.width !== dims.width || scratchCanvas.height !== dims.height) {
    scratchCanvas.width = dims.width;
    scratchCanvas.height = dims.height;
  }
  const ctx = scratchCanvas.getContext('2d', { alpha: false, desynchronized: true }) || scratchCanvas.getContext('2d');
  if (!ctx) return null;
  ctx.drawImage(video, 0, 0, dims.width, dims.height);
  return scratchCanvas.toDataURL('image/jpeg', quality);
}

/**
 * Asynchronous binary JPEG encoder avoiding main-thread base64 conversion overhead.
 */
export function captureVideoFrameJpegBlob(
  video: HTMLVideoElement,
  scratchCanvas: HTMLCanvasElement,
  maxWidth = 640,
  quality = 0.72
): Promise<{ blob: Blob; width: number; height: number } | null> {
  const dims = computeScaledDims(video, maxWidth);
  if (!dims) return Promise.resolve(null);
  if (scratchCanvas.width !== dims.width || scratchCanvas.height !== dims.height) {
    scratchCanvas.width = dims.width;
    scratchCanvas.height = dims.height;
  }
  const ctx = scratchCanvas.getContext('2d', { alpha: false, desynchronized: true }) || scratchCanvas.getContext('2d');
  if (!ctx) return Promise.resolve(null);
  ctx.drawImage(video, 0, 0, dims.width, dims.height);
  if (typeof scratchCanvas.toBlob !== 'function') {
    return Promise.resolve(null);
  }
  return new Promise((resolve) => {
    try {
      scratchCanvas.toBlob(
        (blob) => {
          resolve(blob ? { blob, width: dims.width, height: dims.height } : null);
        },
        'image/jpeg',
        quality
      );
    } catch {
      resolve(null);
    }
  });
}

export interface AsyncJpegEncoder {
  encode(video: HTMLVideoElement, maxWidth: number, quality: number): Promise<ArrayBuffer | null>;
  dispose(): void;
}

/**
 * Offload JPEG resize/compression off the UI main thread via Worker + OffscreenCanvas
 * when the browser/WebView supports it, reducing mobile WebView frame drops.
 */
export function createAsyncJpegEncoder(): AsyncJpegEncoder | null {
  if (
    typeof Worker === 'undefined' ||
    typeof OffscreenCanvas === 'undefined' ||
    typeof createImageBitmap !== 'function' ||
    typeof URL === 'undefined' ||
    typeof Blob === 'undefined'
  ) {
    return null;
  }
  const workerSource = `
    let canvas = null;
    let ctx = null;
    self.onmessage = async (ev) => {
      const { id, bitmap, width, height, quality } = ev.data;
      try {
        if (!canvas || canvas.width !== width || canvas.height !== height) {
          canvas = new OffscreenCanvas(width, height);
          ctx = canvas.getContext('2d', { alpha: false, desynchronized: true });
        }
        if (!ctx) {
          bitmap.close();
          self.postMessage({ id, buf: null });
          return;
        }
        ctx.drawImage(bitmap, 0, 0, width, height);
        bitmap.close();
        const blob = await canvas.convertToBlob({ type: 'image/jpeg', quality });
        const buf = await blob.arrayBuffer();
        self.postMessage({ id, buf }, [buf]);
      } catch (_err) {
        try { bitmap.close(); } catch (_) {}
        self.postMessage({ id, buf: null });
      }
    };
  `;
  let worker: Worker | null = null;
  let blobUrl: string | null = null;
  let nextId = 0;
  let consecutiveTimeouts = 0;
  let consecutiveSlowFrames = 0;
  const pending = new Map<number, (buf: ArrayBuffer | null) => void>();
  let failed = false;

  try {
    const blob = new Blob([workerSource], { type: 'application/javascript' });
    blobUrl = URL.createObjectURL(blob);
    worker = new Worker(blobUrl);
    worker.onmessage = (ev: MessageEvent<{ id: number; buf: ArrayBuffer | null }>) => {
      const cb = pending.get(ev.data.id);
      if (cb) {
        pending.delete(ev.data.id);
        consecutiveTimeouts = 0;
        cb(ev.data.buf);
      }
    };
    worker.onerror = () => {
      failed = true;
      pending.forEach((cb) => cb(null));
      pending.clear();
    };
  } catch {
    if (blobUrl) URL.revokeObjectURL(blobUrl);
    return null;
  }

  return {
    async encode(video: HTMLVideoElement, maxWidth: number, quality: number): Promise<ArrayBuffer | null> {
      if (failed || !worker) return null;
      const dims = computeScaledDims(video, maxWidth);
      if (!dims) return null;
      try {
        const startedAt = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const bitmap = await createImageBitmap(video, {
          resizeWidth: dims.width,
          resizeHeight: dims.height,
          resizeQuality: 'low',
        });
        const id = ++nextId;
        return await new Promise<ArrayBuffer | null>((resolve) => {
          const watchdog = window.setTimeout(() => {
            if (pending.delete(id)) {
              consecutiveTimeouts += 1;
              if (consecutiveTimeouts >= 2) {
                failed = true;
              }
              resolve(null);
            }
          }, 240);
          pending.set(id, (buf) => {
            window.clearTimeout(watchdog);
            const elapsed = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - startedAt;
            if (elapsed > 85) {
              consecutiveSlowFrames += 1;
              if (consecutiveSlowFrames >= 4) {
                // Switch to direct scratch-canvas toBlob if Android WebView stalls createImageBitmap/Worker encode.
                failed = true;
              }
            } else {
              consecutiveSlowFrames = 0;
            }
            resolve(buf);
          });
          worker!.postMessage({ id, bitmap, width: dims.width, height: dims.height, quality }, [bitmap]);
        });
      } catch {
        failed = true;
        return null;
      }
    },
    dispose() {
      pending.forEach((cb) => cb(null));
      pending.clear();
      if (worker) {
        worker.terminate();
        worker = null;
      }
      if (blobUrl) {
        URL.revokeObjectURL(blobUrl);
        blobUrl = null;
      }
    },
  };
}
