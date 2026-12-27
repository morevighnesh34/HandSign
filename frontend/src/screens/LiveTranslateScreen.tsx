import React, { useState } from 'react';
import {
  Activity,
  BookOpen,
  Film,
  Hand,
  Info,
  Maximize2,
  RotateCcw,
  Terminal,
  Video,
} from 'lucide-react';
import { CameraViewfinder } from '../components/CameraViewfinder';
import { ConfidenceBadge } from '../components/ConfidenceBadge';
import { MediaAnalyzerPanel } from '../components/MediaAnalyzerPanel';
import { SentenceBuilder, type SentenceBuilderProps } from '../components/SentenceBuilder';
import { ConfidenceDotMeterSVG, DotMatrixGlyphSVG } from '../components/StudioDiagrams';
import type {
  AccentInk,
  CameraAspectRatio,
  CameraConnectionState,
  CameraSourceMode,
  LandmarkPayload,
  LivePredictionMessage,
  RecognitionMode,
  RecognitionState,
  RuntimePipelineMetrics,
  StudioSettings,
  StudioTheme,
  TimelineEvent,
} from '../types/handsign';
import type { SocketConnectionStatus } from '../services/liveSocket';

export function LiveTranslateScreen({
  theme,
  accent,
  padCard,
  recognitionMode,
  onModeChange,
  settings,
  setSettings,
  cameraProps,
  latestPrediction,
  pipelineMetrics,
  recognitionState,
  recentTimeline,
  sentenceProps,
  onResetRecognition,
  onOpenQuickRef,
  onAppendExternalText,
  addToast,
}: {
  theme: StudioTheme;
  accent: AccentInk;
  padCard: string;
  recognitionMode: RecognitionMode;
  onModeChange: (m: RecognitionMode) => void;
  settings: StudioSettings;
  setSettings: React.Dispatch<React.SetStateAction<StudioSettings>>;
  cameraProps: {
    videoRef: React.RefObject<HTMLVideoElement | null>;
    cameraState: CameraConnectionState;
    cameraSource: CameraSourceMode;
    socketStatus: SocketConnectionStatus;
    hostPreviewUrl: string | null;
    errorMessage: string | null;
    mirrorCamera: boolean;
    showLandmarks: boolean;
    showLinks: boolean;
    landmarkSubRef?: React.MutableRefObject<((payload: LandmarkPayload | null) => void) | null>;
    subscribeLandmarks?: (listener: (payload: LandmarkPayload | null) => void) => () => void;
    onStart: () => void;
    onStop: () => void;
    onToggleSource: () => void;
    onToggleLandmarks: () => void;
    onToggleMirror: () => void;
    onFullscreen: () => void;
    onFlipBrowserCamera: () => void;
    aspectRatio?: CameraAspectRatio;
    onChangeAspectRatio?: (ratio: CameraAspectRatio) => void;
  };
  latestPrediction: LivePredictionMessage | null;
  pipelineMetrics?: RuntimePipelineMetrics;
  recognitionState: RecognitionState;
  recentTimeline: TimelineEvent[];
  sentenceProps: Omit<SentenceBuilderProps, 'theme' | 'accent' | 'padCard' | 'tentativeCandidate' | 'onAcceptTentative'> & {
    onAcceptCandidate: (candidate: string) => void;
  };
  onResetRecognition: () => void;
  onOpenQuickRef: () => void;
  onAppendExternalText: (text: string, mode: string) => void;
  addToast: (msg: string, type?: 'info' | 'success' | 'warning' | 'error') => void;
}) {
  const [workspaceTab, setWorkspaceTab] = useState<'camera' | 'media'>('camera');
  const accentSoft = theme.mode === 'dark' ? accent.softDark : accent.softLight;

  const isConnected = cameraProps.cameraState === 'connected';
  const candidate = latestPrediction?.label || latestPrediction?.candidate || null;
  const lifecycle = latestPrediction?.lifecycle_state || '';
  const isLivePending =
    isConnected &&
    recognitionState !== 'CONFIRMED' &&
    recognitionState !== 'UNKNOWN' &&
    recognitionState !== 'NO_HAND' &&
    (lifecycle === 'SIGNING' || lifecycle === 'CANDIDATE' || lifecycle === 'FINALIZING');
  const isConfirmedCompleted = isConnected && recognitionState === 'CONFIRMED' && Boolean(candidate);
  const isTentative = isConnected && recognitionState === 'TENTATIVE' && Boolean(candidate) && !isLivePending;
  const isLocked = isConnected && lifecycle === 'LOCKED';
  const confPct = latestPrediction?.confidence != null ? Math.round(latestPrediction.confidence * 100) : null;
  const promoPct = Math.round((latestPrediction?.promotion_progress ?? 0) * 100);
  const [showTimeline, setShowTimeline] = useState(false);

  return (
    <div className="space-y-5 hs-enter">
      {/* Mode & Tool Ribbon */}
      <div className={`rounded-2xl border ${theme.bgCard} px-4 py-3 flex flex-wrap items-center justify-between gap-3`}>
        <div className="flex flex-wrap items-center gap-2">
          <div className={`inline-flex p-0.5 rounded-lg border ${theme.bgInset}`}>
            <button
              type="button"
              onClick={() => setWorkspaceTab('camera')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium hs-press ${
                workspaceTab === 'camera' ? accent.solid : theme.textMuted
              }`}
            >
              <Video className="w-3.5 h-3.5" />
              <span>Live Webcam</span>
            </button>
            <button
              type="button"
              onClick={() => setWorkspaceTab('media')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium hs-press ${
                workspaceTab === 'media' ? accent.solid : theme.textMuted
              }`}
            >
              <Film className="w-3.5 h-3.5" />
              <span>Image / Video</span>
            </button>
          </div>

          {workspaceTab === 'camera' && (
            <div className={`inline-flex p-0.5 rounded-lg border ${theme.bgInset}`}>
              {(['alphabet', 'numbers', 'word'] as RecognitionMode[]).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => onModeChange(mode)}
                  className={`px-3 py-1.5 rounded-md text-xs font-medium capitalize hs-press ${
                    recognitionMode === mode ? accent.solid : theme.textMuted
                  }`}
                >
                  {mode === 'word' ? 'Word Mode' : mode}
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setSettings((s) => ({ ...s, showDiagnostics: !s.showDiagnostics }))}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-medium hs-press ${
              settings.showDiagnostics ? accentSoft : theme.btnSecondary
            }`}
          >
            <Terminal className="w-3.5 h-3.5" />
            <span>Diagnostics</span>
          </button>

          <button
            type="button"
            onClick={onOpenQuickRef}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-medium hs-press ${theme.btnSecondary}`}
          >
            <BookOpen className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Quick Reference</span>
          </button>

          {workspaceTab === 'camera' && (
            <button
              type="button"
              onClick={cameraProps.onFullscreen}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-medium hs-press ${theme.btnSecondary}`}
              title="Fullscreen Camera (F)"
            >
              <Maximize2 className="w-3.5 h-3.5" />
              <span className="hidden md:inline">Fullscreen</span>
            </button>
          )}
        </div>
      </div>

      {workspaceTab === 'media' ? (
        <MediaAnalyzerPanel
          theme={theme}
          accent={accent}
          padCard={padCard}
          backendUrl={settings.backendUrl}
          defaultRoute={recognitionMode}
          onAppendResult={onAppendExternalText}
          addToast={addToast}
        />
      ) : (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
          {/* LEFT: CAMERA WORKSPACE + OPTIONAL DIAGNOSTICS */}
          <section className="xl:col-span-7 space-y-4">
            <div className={`rounded-2xl border ${theme.bgCard} ${padCard} space-y-3`}>
              <CameraViewfinder
                theme={theme}
                accent={accent}
                {...cameraProps}
                latestPrediction={latestPrediction}
                pipelineMetrics={pipelineMetrics}
                recognitionState={recognitionState}
              />

              {latestPrediction?.motion_note && isConnected && (
                <div className={`px-3 py-2 rounded-lg border text-xs flex items-center gap-2 ${theme.bgInset}`}>
                  <Info className="w-3.5 h-3.5 shrink-0" style={{ color: accent.hexPrimary }} />
                  <span>{latestPrediction.motion_note}</span>
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <label className="inline-flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={settings.enableHybridTracking}
                    onChange={(e) =>
                      setSettings((s) => ({ ...s, enableHybridTracking: e.target.checked }))
                    }
                    style={{ accentColor: accent.hexPrimary }}
                  />
                  <span className={theme.textMuted}>
                    Track Face &amp; Body in Alphabet/Numbers (always active in Word Mode)
                  </span>
                </label>

                <button
                  type="button"
                  onClick={onResetRecognition}
                  className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md border text-[11px] ${theme.btnSecondary}`}
                >
                  <RotateCcw className="w-3 h-3" /> Reset Motion Buffer
                </button>
              </div>
            </div>

            {settings.showDiagnostics && (
              <div className={`rounded-2xl border ${theme.bgCard} ${padCard} space-y-3 hs-enter`}>
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 text-xs font-semibold">
                    <Activity className="w-4 h-4" style={{ color: accent.hexPrimary }} />
                    <span>Live Backend Diagnostics</span>
                  </div>
                  <span className={`text-[10px] font-mono ${theme.textMuted}`}>
                    {latestPrediction ? `${latestPrediction.processing_ms.toFixed(1)} ms total` : 'Idle'}
                  </span>
                </div>

                {latestPrediction ? (
                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 text-[11px] font-mono">
                    <div className={`p-2.5 rounded-lg border ${theme.bgInset}`}>
                      <div className={theme.textMuted}>MODE · STATE</div>
                      <div className="font-semibold mt-0.5 uppercase">
                        {latestPrediction.mode} · {latestPrediction.recognition_state}
                      </div>
                    </div>
                    <div className={`p-2.5 rounded-lg border ${theme.bgInset}`}>
                      <div className={theme.textMuted}>CAM / PROC FPS</div>
                      <div className="font-semibold mt-0.5">
                        {pipelineMetrics ? `${pipelineMetrics.cameraFps.toFixed(1)} / ${pipelineMetrics.processedFps.toFixed(1)}` : `${latestPrediction.fps.toFixed(1)}`} FPS
                      </div>
                    </div>
                    <div className={`p-2.5 rounded-lg border ${theme.bgInset}`}>
                      <div className={theme.textMuted}>DROPPED · WS RTT</div>
                      <div className="font-semibold mt-0.5">
                        {pipelineMetrics?.droppedFrames ?? 0} drop · {pipelineMetrics?.wsLatencyMs != null ? `${pipelineMetrics.wsLatencyMs} ms` : '—'}
                      </div>
                    </div>
                    <div className={`p-2.5 rounded-lg border ${theme.bgInset}`}>
                      <div className={theme.textMuted}>AVG BACKEND · RES</div>
                      <div className="font-semibold mt-0.5 truncate">
                        {(pipelineMetrics?.avgBackendMs ?? latestPrediction.avg_processing_ms ?? latestPrediction.processing_ms).toFixed(1)} ms ·{' '}
                        {pipelineMetrics?.resolution || (latestPrediction.resolution ? `${latestPrediction.resolution[0]}x${latestPrediction.resolution[1]}` : settings.resolution)}
                      </div>
                    </div>
                    <div className={`p-2.5 rounded-lg border ${theme.bgInset}`}>
                      <div className={theme.textMuted}>MEDIAPIPE / ML</div>
                      <div className="font-semibold mt-0.5 truncate">
                        H:{latestPrediction.stage_ms.hand_ms.toFixed(0)} F:{latestPrediction.stage_ms.face_ms.toFixed(0)} P:{latestPrediction.stage_ms.pose_ms.toFixed(0)} · ML:{(latestPrediction.stage_ms.inference_ms ?? 0).toFixed(1)}ms
                      </div>
                    </div>
                    <div className={`p-2.5 rounded-lg border ${theme.bgInset}`}>
                      <div className={theme.textMuted}>TEMPORAL WINDOW</div>
                      <div className="font-semibold mt-0.5 truncate" title={latestPrediction.temporal_status?.segment_state || ''}>
                        {latestPrediction.temporal_status
                          ? `${latestPrediction.temporal_status.window_frames}/${latestPrediction.temporal_status.min_frames}f · ${latestPrediction.temporal_status.window_duration_ms}ms (${latestPrediction.temporal_status.ready ? 'READY' : 'COLLECT'})`
                          : latestPrediction.hybrid_modalities.join(', ') || 'hands only'}
                      </div>
                    </div>
                    <div className={`p-2.5 rounded-lg border ${theme.bgInset}`}>
                      <div className={theme.textMuted}>CANDIDATE / 2ND</div>
                      <div className="font-semibold mt-0.5 truncate">
                        {latestPrediction.candidate || '—'} / {latestPrediction.runner_up || '—'}
                      </div>
                    </div>
                    <div className={`p-2.5 rounded-lg border ${theme.bgInset}`}>
                      <div className={theme.textMuted}>MARGIN</div>
                      <div className="font-semibold mt-0.5">{latestPrediction.margin.toFixed(3)}</div>
                    </div>
                    <div className={`p-2.5 rounded-lg border ${theme.bgInset}`}>
                      <div className={theme.textMuted}>REASON</div>
                      <div className="font-semibold mt-0.5 truncate" title={latestPrediction.reason}>
                        {latestPrediction.reason}
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className={`text-xs ${theme.textMuted}`}>
                    Start the camera to stream per-frame landmark timings, top-two margins, and rejection reasons.
                  </div>
                )}
              </div>
            )}
          </section>

          {/* RIGHT: LARGE RECOGNITION OUTPUT + SENTENCE BUILDER + COLLAPSIBLE TIMELINE */}
          <section className="xl:col-span-5 space-y-4">
            <div
              className={`rounded-2xl border ${theme.bgCard} ${
                isConfirmedCompleted
                  ? 'border-emerald-500/45 ring-1 ring-emerald-500/20'
                  : isLivePending
                  ? 'border-zinc-500/35'
                  : ''
              } ${padCard} space-y-4 transition-[border-color,box-shadow] duration-200`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className={`text-[10px] font-mono uppercase tracking-[0.12em] ${theme.textMuted}`}>
                  Recognition Decision
                </span>
                <div className="flex items-center gap-1.5">
                  {isLocked && (
                    <span className={`px-2 py-0.5 rounded-md border text-[10px] font-mono ${theme.bgInset} ${theme.textMuted}`}>
                      LOCKED · RELEASE TO REPEAT
                    </span>
                  )}
                  <ConfidenceBadge
                    state={isConnected ? recognitionState : 'DISCONNECTED'}
                    lifecycleState={latestPrediction?.lifecycle_state}
                    themeMode={theme.mode}
                    compact
                  />
                </div>
              </div>

              {isConnected && candidate && recognitionState !== 'UNKNOWN' && recognitionState !== 'NO_HAND' ? (
                <div className="space-y-3.5">
                  <div className="flex items-center gap-4">
                    <div className={`p-3 rounded-xl border shrink-0 ${theme.bgInset}`}>
                      <DotMatrixGlyphSVG
                        char={candidate}
                        accentHex={isConfirmedCompleted ? '#10B981' : isLivePending ? '#9CA3AF' : accent.hexPrimary}
                        size={52}
                      />
                    </div>
                    <div className="min-w-0 flex-1">
                      <div
                        data-testid="live-decision-label"
                        className={`text-4xl sm:text-5xl xl:text-6xl font-bold tracking-tight truncate ${
                          isConfirmedCompleted
                            ? theme.mode === 'dark'
                              ? 'text-emerald-400'
                              : 'text-emerald-700'
                            : isLivePending
                            ? theme.mode === 'dark'
                              ? 'text-zinc-400'
                              : 'text-zinc-600'
                            : ''
                        }`}
                      >
                        {candidate}
                      </div>
                      <div className={`text-xs mt-1.5 ${isConfirmedCompleted ? 'text-emerald-500 font-medium' : theme.textMuted}`}>
                        {isConfirmedCompleted
                          ? 'Completed & confirmed — added once to Sentence Builder'
                          : isLivePending
                          ? lifecycle === 'FINALIZING'
                            ? 'Lowering detected — finalizing complete sign...'
                            : 'Live candidate — keep signing, lower hand when done to confirm'
                          : isTentative
                          ? 'Tentative post-completion result — tap Accept if intended'
                          : 'Low-confidence observation withheld'}
                      </div>
                    </div>
                  </div>

                  {settings.showConfidence && confPct !== null && (
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between text-[11px] font-mono">
                        <span className={theme.textMuted}>
                          CLASSIFIER SCORE{latestPrediction?.runner_up ? ` · #2: ${latestPrediction.runner_up}` : ''}
                        </span>
                        <span>{confPct}%</span>
                      </div>
                      <ConfidenceDotMeterSVG
                        value={confPct}
                        accentHex={isConfirmedCompleted ? '#10B981' : isLivePending ? '#9CA3AF' : accent.hexPrimary}
                      />
                    </div>
                  )}

                  {(isLivePending || isTentative) && (
                    <div className="space-y-1">
                      <div
                        className={`flex items-center justify-between text-[10.5px] font-mono ${
                          isLivePending ? theme.textMuted : 'text-amber-400'
                        }`}
                      >
                        <span>{isLivePending ? 'GESTURE STABILITY · LOWER TO CONFIRM' : 'PROMOTION EVIDENCE'}</span>
                        <span>{promoPct}%</span>
                      </div>
                      <div
                        className={`h-1.5 rounded-full overflow-hidden ${
                          isLivePending ? 'bg-zinc-500/20' : 'bg-amber-500/15'
                        }`}
                      >
                        <div
                          className={`h-full transition-[width,background-color] duration-200 ease-out ${
                            isLivePending ? 'bg-zinc-400' : 'bg-amber-400'
                          }`}
                          style={{ width: `${promoPct}%` }}
                        />
                      </div>
                    </div>
                  )}
                </div>
              ) : (
                <div className={`py-7 text-center rounded-xl border border-dashed ${theme.borderHairline}`}>
                  <Hand className={`w-6 h-6 mx-auto mb-2 opacity-40 ${theme.textMuted}`} />
                  <div className="text-xs font-medium">
                    {recognitionState === 'UNKNOWN'
                      ? 'Unknown Movement Rejected'
                      : isConnected
                      ? 'Awaiting Clear Sign'
                      : 'Camera Stopped'}
                  </div>
                  <p className={`text-[11px] mt-1 px-4 ${theme.textMuted}`}>
                    {latestPrediction?.reason || 'Predictions appear when live frames match a supported ISL gesture.'}
                  </p>
                </div>
              )}
            </div>

            <SentenceBuilder
              theme={theme}
              accent={accent}
              padCard={padCard}
              {...sentenceProps}
              tentativeCandidate={isTentative ? candidate : null}
              onAcceptTentative={isTentative && candidate ? () => sentenceProps.onAcceptCandidate(candidate) : undefined}
            />

            <div className={`rounded-2xl border ${theme.bgCard} ${padCard} space-y-2.5`}>
              <button
                type="button"
                onClick={() => setShowTimeline((v) => !v)}
                className="w-full flex items-center justify-between text-left"
              >
                <span className={`text-[10px] font-mono uppercase tracking-[0.12em] ${theme.textMuted}`}>
                  Confirmed Session Timeline
                </span>
                <span className={`text-[10px] font-mono ${theme.textMuted}`}>
                  {recentTimeline.length} events · {showTimeline || recentTimeline.length > 0 ? 'Hide' : 'Show'}
                </span>
              </button>
              {(showTimeline || recentTimeline.length > 0) &&
                (recentTimeline.length === 0 ? (
                  <div className={`text-xs py-1 ${theme.textMuted}`}>No confirmed signs in this session yet.</div>
                ) : (
                  <div className="flex flex-wrap gap-1.5 max-h-28 overflow-y-auto">
                    {recentTimeline.map((item, idx) => (
                      <div key={idx} className={`px-2.5 py-1 rounded-lg border text-xs flex items-center gap-2 ${theme.bgInset}`}>
                        <span className="font-semibold">{item.label}</span>
                        <span className={`text-[10px] font-mono ${theme.textMuted}`}>
                          {item.confidence !== null ? `${item.confidence}% · ` : ''}
                          {item.time}
                        </span>
                      </div>
                    ))}
                  </div>
                ))}
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
