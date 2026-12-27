import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Command,
  Hash,
  HelpCircle,
  History,
  Info,
  Keyboard,
  LayoutDashboard,
  Maximize2,
  Menu,
  Minimize2,
  Palette,
  RefreshCw,
  Search,
  Settings,
  Sparkles,
  Target,
  Type,
  Video,
  Volume2,
  WifiOff,
  X,
} from 'lucide-react';
import { CameraViewfinder } from './components/CameraViewfinder';
import { ConfidenceBadge } from './components/ConfidenceBadge';
import { HandSignLogo } from './components/StudioDiagrams';
import { ALPHABET_DATA, NUMBERS_DATA, WORD_GESTURE_CATALOG } from './data/signCatalog';
import { DashboardScreen } from './screens/DashboardScreen';
import { HistoryScreen } from './screens/HistoryScreen';
import { HelpScreen } from './screens/HelpScreen';
import { LiveTranslateScreen } from './screens/LiveTranslateScreen';
import { PracticeScreen } from './screens/PracticeScreen';
import { AlphabetScreen, GestureLibraryScreen, NumbersScreen } from './screens/ReferenceScreens';
import { SettingsScreen } from './screens/SettingsScreen';
import { getSavedBackendUrl } from './services/backendConnection';
import {
  captureVideoFrameJpeg,
  captureVideoFrameJpegBlob,
  createAsyncJpegEncoder,
  getRecommendedStreamProfile,
  openBrowserCamera,
  stopMediaStream,
  type AsyncJpegEncoder,
} from './services/cameraService';
import { subscribeAppLifecycle } from './services/lifecycle';
import type { SocketConnectionStatus } from './services/liveSocket';
import {
  detectPlatform,
  getRuntimeInjectedBackendUrl,
  setRuntimeInjectedBackendUrl,
} from './services/platform';
import {
  fetchTauriBackendStatus,
  restartTauriBackend,
  subscribeTauriBackendStatus,
  type TauriBackendStatus,
} from './services/tauriBackend';
import { recognitionEngine, type LiveRecognitionConnection } from './services/recognitionEngine';
import {
  appStorage,
  initializePlatformStorage,
  parseJsonValue,
  readSyncJson,
  readSyncStorage,
} from './services/storage';
import { resolveTtsAvailability, ttsAdapter } from './services/ttsAdapter';
import type { TtsStatus, TtsVoiceItem } from './services/ttsService';
import { ACCENT_INKS, STUDIO_THEMES } from './theme/studioTokens';
import type {
  AccentId,
  CameraAspectRatio,
  CameraConnectionState,
  CapabilitiesResponse,
  LandmarkPayload,
  LivePredictionMessage,
  PageId,
  RecognitionMode,
  RecognitionState,
  RuntimePipelineMetrics,
  SessionRecord,
  StudioSettings,
  ThemeId,
  TimelineEvent,
} from './types/handsign';

function getDefaultTargetFps(): number {
  return 30;
}

const DEFAULT_PIPELINE_METRICS: RuntimePipelineMetrics = {
  cameraFps: 0,
  processedFps: 0,
  droppedFrames: 0,
  wsLatencyMs: null,
  avgBackendMs: null,
  resolution: null,
};

function normalizeLoadedSettings(loaded: StudioSettings): StudioSettings {
  const recommended = getDefaultTargetFps();
  const rawFps = Number.isFinite(loaded.targetFps) ? loaded.targetFps : recommended;
  // Upgrade legacy 14/18 FPS defaults silently while keeping user-customized values within 8..30 FPS.
  const upgradedFps = rawFps === 14 || rawFps === 18 ? recommended : rawFps;
  const aspectRatio: CameraAspectRatio =
    loaded.aspectRatio === '16:9' || loaded.aspectRatio === '4:3' || loaded.aspectRatio === '1:1'
      ? loaded.aspectRatio
      : 'auto';
  return {
    ...loaded,
    aspectRatio,
    targetFps: Math.max(8, Math.min(30, Math.round(upgradedFps))),
  };
}

function commitShouldTriggerImmediately(
  prev: LivePredictionMessage | null,
  next: LivePredictionMessage
): boolean {
  if (!prev) return true;
  if (next.accepted_event !== null) return true;
  if (prev.recognition_state !== next.recognition_state) return true;
  if (prev.lifecycle_state !== next.lifecycle_state) return true;
  if (prev.label !== next.label) return true;
  if (prev.candidate !== next.candidate) return true;
  if (prev.mode !== next.mode) return true;
  if (prev.detected_hands !== next.detected_hands) return true;
  if (Boolean(prev.landmarks) !== Boolean(next.landmarks)) return true;
  if ((prev.landmarks?.hands.length ?? 0) !== (next.landmarks?.hands.length ?? 0)) return true;
  if (prev.word_diagnostics?.segment_state !== next.word_diagnostics?.segment_state) return true;
  if (prev.temporal_status?.ready !== next.temporal_status?.ready) return true;
  if (Boolean(next.preview) && next.preview !== prev.preview) return true;
  return false;
}

function updateRollingFps(samples: number[], nowMs: number): number {
  samples.push(nowMs);
  while (samples.length > 0 && nowMs - samples[0] > 1500) {
    samples.shift();
  }
  if (samples.length < 2) return samples.length;
  const elapsed = nowMs - samples[0];
  return elapsed > 80 ? Math.min(60, Math.round(((samples.length - 1) * 1000) / elapsed)) : 0;
}

const STORAGE_SETTINGS_KEY = 'handsign_studio_settings_v1';
const STORAGE_THEME_KEY = 'handsign_theme_id_v1';
const STORAGE_ACCENT_KEY = 'handsign_accent_id_v1';

interface BeforeInstallPromptEvent extends Event {
  prompt: () => Promise<void>;
}

const DEFAULT_SETTINGS: StudioSettings = {
  backendUrl: getSavedBackendUrl(),
  cameraSource: 'browser',
  hostCameraIndex: 0,
  browserDeviceId: '',
  facingMode: 'user',
  targetFps: getDefaultTargetFps(),
  resolution: '640x480',
  aspectRatio: 'auto',
  mirrorCamera: true,
  showLandmarks: true,
  showHandBodyLinks: true,
  showConfidence: true,
  showDiagnostics: false,
  enableHybridTracking: false,
  autoFullscreenCamera: false,
  ttsEngine: 'browser',
  speechRate: 1.0,
  speechLang: 'en-IN',
  autoSpeak: false,
  density: 'comfortable',
  reducedMotion: false,
};

function loadSavedJson<T>(key: string, fallback: T): T {
  return readSyncJson(key, fallback);
}

class StudioErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { hasError: boolean; message: string }
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: '' };
  }
  static getDerivedStateFromError(error: Error) {
    return { hasError: true, message: error?.message || 'Unexpected UI error.' };
  }
  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-[#09090B] text-zinc-100 flex items-center justify-center p-6">
          <div className="max-w-md w-full rounded-2xl border border-white/10 bg-[#121216] p-6 space-y-4">
            <div className="flex items-center gap-2 text-amber-400">
              <AlertTriangle className="w-5 h-5" />
              <h2 className="text-sm font-semibold">HandSign Studio Recovery</h2>
            </div>
            <p className="text-xs text-zinc-400 leading-relaxed">{this.state.message}</p>
            <button
              type="button"
              onClick={() => this.setState({ hasError: false, message: '' })}
              className="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold"
            >
              Reload Interface
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

export function HandSignStudioApp() {
  // Appearance & Layout State
  const [themeId, setThemeId] = useState<ThemeId>(() => {
    const raw = readSyncStorage(STORAGE_THEME_KEY) as ThemeId | null;
    return raw && raw in STUDIO_THEMES ? raw : 'obsidian';
  });
  const [accentId, setAccentId] = useState<AccentId>(() => {
    const raw = readSyncStorage(STORAGE_ACCENT_KEY) as AccentId | null;
    return raw && raw in ACCENT_INKS ? raw : 'indigo';
  });
  const [settings, setSettings] = useState<StudioSettings>(() => {
    const loaded = normalizeLoadedSettings(loadSavedJson(STORAGE_SETTINGS_KEY, DEFAULT_SETTINGS));
    if (detectPlatform() === 'tauri') {
      return { ...loaded, backendUrl: getRuntimeInjectedBackendUrl() || '' };
    }
    return loaded;
  });
  const [activePage, setActivePage] = useState<PageId>('translate');
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(() =>
    readSyncStorage('handsign_sidebar_collapsed') === '1'
  );
  const toggleSidebarCollapsed = useCallback(() => {
    setSidebarCollapsed((prev) => {
      const next = !prev;
      void appStorage.setItem('handsign_sidebar_collapsed', next ? '1' : '0');
      try {
        window.localStorage.setItem('handsign_sidebar_collapsed', next ? '1' : '0');
      } catch {
        // Ignore restricted storage environments
      }
      return next;
    });
  }, []);
  const [signsMenuOpen, setSignsMenuOpen] = useState(true);
  const [moreNavOpen, setMoreNavOpen] = useState(false);
  const [isCameraFullscreen, setIsCameraFullscreen] = useState(false);
  const [nativeWindowFullscreen, setNativeWindowFullscreen] = useState(false);
  const [commandPaletteOpen, setCommandPaletteOpen] = useState(false);
  const [commandQuery, setCommandQuery] = useState('');
  const [quickRefOpen, setQuickRefOpen] = useState(false);
  const [shortcutsModalOpen, setShortcutsModalOpen] = useState(false);
  const [themeMenuOpen, setThemeMenuOpen] = useState(false);
  const [deferredInstallPrompt, setDeferredInstallPrompt] = useState<BeforeInstallPromptEvent | null>(null);

  // Toast State
  const [toasts, setToasts] = useState<Array<{ id: number; message: string; type: 'info' | 'success' | 'warning' | 'error' }>>([]);
  const addToast = useCallback((message: string, type: 'info' | 'success' | 'warning' | 'error' = 'info') => {
    const id = Date.now() + Math.random();
    setToasts((prev) => [...prev.slice(-3), { id, message, type }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 3600);
  }, []);

  // Backend Capabilities & Sessions
  const [capabilities, setCapabilities] = useState<CapabilitiesResponse | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [tauriBackend, setTauriBackend] = useState<TauriBackendStatus | null>(() =>
    detectPlatform() === 'tauri'
      ? {
          phase: getRuntimeInjectedBackendUrl() ? 'ready' : 'starting',
          url: getRuntimeInjectedBackendUrl(),
          wsUrl: null,
          port: null,
          message: getRuntimeInjectedBackendUrl()
            ? 'Connected to local HandSign backend.'
            : 'Starting local HandSign recognition backend...',
          detail: null,
          mode: 'Bundled Sidecar',
          pid: null,
          startupMs: null,
        }
      : null
  );
  const [sessions, setSessions] = useState<SessionRecord[]>([]);
  const [sessionsStats, setSessionsStats] = useState({ total_sessions: 0, total_words: 0, total_events: 0 });
  const [masteredAlphabets, setMasteredAlphabets] = useState<string[]>(() =>
    readSyncJson<string[]>('handsign_mastered_alpha', [])
  );
  const [masteredNumbers, setMasteredNumbers] = useState<string[]>(() =>
    readSyncJson<string[]>('handsign_mastered_nums', [])
  );

  // Recognition & Camera State
  const [recognitionMode, setRecognitionMode] = useState<RecognitionMode>('alphabet');
  const [cameraState, setCameraState] = useState<CameraConnectionState>('idle');
  const [cameraErrorMsg, setCameraErrorMsg] = useState<string | null>(null);
  const [socketStatus, setSocketStatus] = useState<SocketConnectionStatus>('disconnected');
  const [latestPrediction, setLatestPrediction] = useState<LivePredictionMessage | null>(null);
  const [pipelineMetrics, setPipelineMetrics] = useState<RuntimePipelineMetrics>(DEFAULT_PIPELINE_METRICS);
  const [hostPreviewUrl, setHostPreviewUrl] = useState<string | null>(null);
  const [recentTimeline, setRecentTimeline] = useState<TimelineEvent[]>([]);

  // Sentence Builder State (clean separation between character stream and word stream)
  const [sentence, setSentence] = useState('');
  const [currentWordLetters, setCurrentWordLetters] = useState<string[]>([]);
  const [isManualEdit, setIsManualEdit] = useState(false);
  const [undoStack, setUndoStack] = useState<Array<{ sentence: string; letters: string[] }>>([]);

  // Practice Target State
  const [practiceTarget, setPracticeTarget] = useState<{ category: RecognitionMode; value: string }>({
    category: 'alphabet',
    value: 'A',
  });
  const [practiceLaunchMode, setPracticeLaunchMode] = useState<'webcam' | 'media'>('webcam');

  // TTS State
  const [voices, setVoices] = useState<TtsVoiceItem[]>([]);
  const [hostVoices, setHostVoices] = useState<Array<{ name: string; lang: string }>>([]);
  const [selectedVoiceURI, setSelectedVoiceURI] = useState('');
  const [ttsStatus, setTtsStatus] = useState<TtsStatus>('idle');

  // Refs for High-Frequency Video, Navigation History, & Lifecycle Safety
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const fullscreenVideoRef = useRef<HTMLVideoElement | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const asyncEncoderRef = useRef<AsyncJpegEncoder | null>(null);
  const framePumpTimerRef = useRef<number | null>(null);
  const framePumpCleanupRef = useRef<(() => void) | null>(null);
  const landmarkSubRef = useRef<((payload: LandmarkPayload | null) => void) | null>(null);
  const landmarkListenersRef = useRef<Set<(payload: LandmarkPayload | null) => void>>(new Set());
  const subscribeLandmarks = useCallback((listener: (payload: LandmarkPayload | null) => void) => {
    landmarkListenersRef.current.add(listener);
    return () => {
      landmarkListenersRef.current.delete(listener);
    };
  }, []);
  const publishLandmarks = useCallback((payload: LandmarkPayload | null) => {
    landmarkSubRef.current?.(payload);
    landmarkListenersRef.current.forEach((listener) => listener(payload));
  }, []);
  const lastPredictionPerfRef = useRef<number>(0);
  const staleLandmarksClearedRef = useRef<boolean>(false);
  const latestPredictionRef = useRef<LivePredictionMessage | null>(null);
  const pipelineMetricsRef = useRef<RuntimePipelineMetrics>(DEFAULT_PIPELINE_METRICS);
  const lastUiCommitMsRef = useRef<number>(0);
  const effectiveTargetFpsRef = useRef<number>(settings.targetFps);
  effectiveTargetFpsRef.current = settings.targetFps;
  const pumpStatsRef = useRef({
    seq: 0,
    encodingInFlight: false,
    pendingRepump: false,
    lastSentPerfMs: 0,
    lastSeenVideoTime: -1,
    lastSentVideoTime: -1,
    lastSeenPresentedFrames: -1,
    lastSentPresentedFrames: -1,
    cameraFrameTimes: [] as number[],
    processedFrameTimes: [] as number[],
    droppedFrames: 0,
    serverDroppedFrames: 0,
  });
  const socketRef = useRef<LiveRecognitionConnection | null>(null);
  const lastAcceptedEventSigRef = useRef<string | null>(null);
  const cameraLaunchSeqRef = useRef(0);
  const resumeCameraOnForegroundRef = useRef(false);
  const pageHistoryRef = useRef<PageId[]>([]);
  const cameraStateRef = useRef<CameraConnectionState>('idle');
  cameraStateRef.current = cameraState;
  const activePageRef = useRef<PageId>('dashboard');
  activePageRef.current = activePage;
  const autoSpeakRef = useRef(settings.autoSpeak);
  autoSpeakRef.current = settings.autoSpeak;

  // Derived Theme Tokens
  const activeTheme = STUDIO_THEMES[themeId] || STUDIO_THEMES.obsidian;
  const darkMode = activeTheme.mode === 'dark';
  const accent = ACCENT_INKS[accentId] || ACCENT_INKS.indigo;
  const accentText = darkMode ? accent.textDark : accent.textLight;
  const accentSoft = darkMode ? accent.softDark : accent.softLight;
  const padCard = settings.density === 'compact' ? 'p-3.5 sm:p-4' : 'p-4 sm:p-5';

  const navigateTo = useCallback((next: PageId) => {
    setActivePage((prev) => {
      if (prev !== next) {
        pageHistoryRef.current = [...pageHistoryRef.current.slice(-15), prev];
      }
      return next;
    });
  }, []);

  // Hydrate native Capacitor Preferences (migrating non-empty localStorage once safely)
  useEffect(() => {
    let active = true;
    void initializePlatformStorage().then((hydrated) => {
      if (!active) return;
      const savedTheme = hydrated[STORAGE_THEME_KEY] as ThemeId | undefined;
      if (savedTheme && savedTheme in STUDIO_THEMES) setThemeId(savedTheme);
      const savedAccent = hydrated[STORAGE_ACCENT_KEY] as AccentId | undefined;
      if (savedAccent && savedAccent in ACCENT_INKS) setAccentId(savedAccent);
      const savedSettingsRaw = hydrated[STORAGE_SETTINGS_KEY];
      const savedUrl = hydrated['handsign_backend_url'];
      if (savedSettingsRaw || savedUrl) {
        setSettings((prev) => {
          const merged = normalizeLoadedSettings(
            savedSettingsRaw ? parseJsonValue(savedSettingsRaw, prev) : prev
          );
          if (detectPlatform() === 'tauri') {
            return { ...merged, backendUrl: getRuntimeInjectedBackendUrl() || prev.backendUrl || '' };
          }
          return savedUrl ? { ...merged, backendUrl: savedUrl } : merged;
        });
      }
      if (hydrated['handsign_mastered_alpha']) {
        setMasteredAlphabets(parseJsonValue(hydrated['handsign_mastered_alpha'], []));
      }
      if (hydrated['handsign_mastered_nums']) {
        setMasteredNumbers(parseJsonValue(hydrated['handsign_mastered_nums'], []));
      }
    });
    return () => {
      active = false;
    };
  }, []);

  // Persist user preferences cleanly via platform storage adapter
  useEffect(() => {
    void appStorage.setItem(STORAGE_THEME_KEY, themeId);
  }, [themeId]);

  useEffect(() => {
    void appStorage.setItem(STORAGE_ACCENT_KEY, accentId);
  }, [accentId]);

  useEffect(() => {
    const toPersist =
      detectPlatform() === 'tauri' ? { ...settings, backendUrl: '' } : settings;
    void appStorage.setJson(STORAGE_SETTINGS_KEY, toPersist);
  }, [settings]);

  useEffect(() => {
    void appStorage.setJson('handsign_mastered_alpha', masteredAlphabets);
  }, [masteredAlphabets]);

  useEffect(() => {
    void appStorage.setJson('handsign_mastered_nums', masteredNumbers);
  }, [masteredNumbers]);

  // Capture PWA beforeinstallprompt
  useEffect(() => {
    const handler = (e: Event) => {
      e.preventDefault();
      setDeferredInstallPrompt(e as BeforeInstallPromptEvent);
    };
    window.addEventListener('beforeinstallprompt', handler);
    return () => window.removeEventListener('beforeinstallprompt', handler);
  }, []);

  const applyTauriStatus = useCallback((snap: TauriBackendStatus) => {
    setTauriBackend(snap);
    if (snap.phase === 'ready' && snap.url) {
      setRuntimeInjectedBackendUrl(snap.url);
      setSettings((prev) => (prev.backendUrl === snap.url ? prev : { ...prev, backendUrl: snap.url! }));
      setBackendError(null);
    } else if (snap.phase === 'starting' || snap.phase === 'connecting') {
      setBackendError(null);
    } else if (snap.phase === 'failed' || snap.phase === 'stopped') {
      setRuntimeInjectedBackendUrl(null);
      setBackendError(snap.detail ? `${snap.message} — ${snap.detail}` : snap.message);
    }
  }, []);

  useEffect(() => {
    if (detectPlatform() !== 'tauri') return;
    let active = true;
    const unlisten = subscribeTauriBackendStatus((snap) => {
      if (active) applyTauriStatus(snap);
    });
    void fetchTauriBackendStatus().then((snap) => {
      if (active && snap) applyTauriStatus(snap);
    });
    return () => {
      active = false;
      unlisten();
    };
  }, [applyTauriStatus]);

  const handleRestartTauriBackend = useCallback(async () => {
    if (detectPlatform() !== 'tauri') return;
    setRuntimeInjectedBackendUrl(null);
    setSettings((prev) => ({ ...prev, backendUrl: '' }));
    setBackendError(null);
    const snap = await restartTauriBackend();
    if (snap) applyTauriStatus(snap);
  }, [applyTauriStatus]);

  // Load real capabilities + sessions from recognition engine adapter
  const loadBackendData = useCallback(async () => {
    const plat = detectPlatform();
    if (plat === 'capacitor' && !settings.backendUrl.trim()) {
      setBackendError(
        'Enter your Windows laptop Wi-Fi IP (for example http://192.168.1.100:8000) under Settings → Connection.'
      );
      return;
    }
    if (plat === 'tauri' && !settings.backendUrl.trim()) {
      return;
    }
    try {
      const [caps, sessData] = await Promise.all([
        recognitionEngine.getCapabilities(settings.backendUrl),
        recognitionEngine.listSessions(settings.backendUrl),
      ]);
      setCapabilities(caps);
      setSessions(sessData.sessions);
      setSessionsStats(sessData.stats);
      setBackendError(null);
      if (resolveTtsAvailability(caps).hostOfflineSupported) {
        recognitionEngine
          .getHostTtsVoices(settings.backendUrl)
          .then((res) => setHostVoices(res.voices || []))
          .catch(() => {});
      }
    } catch (err) {
      setBackendError(err instanceof Error ? err.message : 'Unable to reach Python HandSign backend.');
    }
  }, [settings.backendUrl]);

  useEffect(() => {
    loadBackendData();
  }, [loadBackendData]);

  // Load Device Voices (Browser SpeechSynthesis or Capacitor Android TTS) & cleanup on unmount
  useEffect(() => {
    let mounted = true;
    const sync = () => {
      void ttsAdapter.listDeviceVoices().then((list) => {
        if (mounted) setVoices(list);
      });
    };
    sync();
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.onvoiceschanged = sync;
    }
    return () => {
      mounted = false;
      if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        window.speechSynthesis.onvoiceschanged = null;
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  // Sentence Builder Computed Text & Undo Helpers
  const fullComposedText = useMemo(() => {
    const pending = currentWordLetters.join('');
    if (!sentence && !pending) return '';
    if (!pending) return sentence;
    if (!sentence) return pending;
    return `${sentence} ${pending}`;
  }, [sentence, currentWordLetters]);

  const pushUndo = useCallback(() => {
    setUndoStack((prev) => [...prev.slice(-24), { sentence, letters: currentWordLetters }]);
  }, [sentence, currentWordLetters]);

  const handleSpeak = useCallback(
    (overrideText?: string) => {
      const target = (overrideText !== undefined ? overrideText : fullComposedText).trim();
      void ttsAdapter.speak(target, {
        engine: settings.ttsEngine,
        rate: settings.speechRate,
        lang: settings.speechLang,
        voiceURI: selectedVoiceURI,
        backendUrl: settings.backendUrl,
        onStatus: setTtsStatus,
        onError: (msg) => addToast(msg, 'warning'),
      });
    },
    [fullComposedText, settings.ttsEngine, settings.speechRate, settings.speechLang, settings.backendUrl, selectedVoiceURI, addToast]
  );

  const handleStopSpeech = useCallback(() => {
    ttsAdapter.stop(settings.ttsEngine, setTtsStatus, settings.backendUrl);
  }, [settings.ttsEngine, settings.backendUrl]);

  const appendConfirmedToken = useCallback(
    (label: string, category: 'Alphabet' | 'Numbers' | 'Gestures', scorePercent: number | null) => {
      const cleanToken = label.trim().toUpperCase();
      if (!cleanToken || cleanToken === 'UNKNOWN' || cleanToken === 'UNCERTAIN' || cleanToken === 'OTHER') {
        return;
      }
      pushUndo();
      if (category === 'Gestures') {
        setSentence((prev) => {
          const pending = currentWordLetters.join('');
          return [prev, pending, cleanToken].filter(Boolean).join(' ');
        });
        setCurrentWordLetters([]);
        if (autoSpeakRef.current) handleSpeak(cleanToken);
      } else {
        setCurrentWordLetters((prev) => [...prev, cleanToken]);
        if (autoSpeakRef.current) handleSpeak(cleanToken);
      }
      setRecentTimeline((prev) => [
        {
          label: cleanToken,
          category,
          confidence: scorePercent,
          state: 'CONFIRMED',
          time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
        },
        ...prev.slice(0, 19),
      ]);
    },
    [pushUndo, currentWordLetters, handleSpeak]
  );

  // Toggle OS/Browser fullscreen safely when inside Fullscreen Studio
  const toggleNativeWindowFullscreen = useCallback(async (forceState?: boolean) => {
    const platform = detectPlatform();
    if (platform === 'capacitor') return;
    try {
      if (platform === 'tauri') {
        const { getCurrentWindow } = await import('@tauri-apps/api/window');
        const win = getCurrentWindow();
        const currentlyFs = await win.isFullscreen();
        const nextFs = forceState !== undefined ? forceState : !currentlyFs;
        await win.setFullscreen(nextFs);
        setNativeWindowFullscreen(nextFs);
      } else if (typeof document !== 'undefined') {
        const nextFs = forceState !== undefined ? forceState : !document.fullscreenElement;
        if (nextFs && !document.fullscreenElement && document.documentElement.requestFullscreen) {
          await document.documentElement.requestFullscreen();
          setNativeWindowFullscreen(true);
        } else if (!nextFs && document.fullscreenElement && document.exitFullscreen) {
          await document.exitFullscreen();
          setNativeWindowFullscreen(false);
        }
      }
    } catch {
      // Non-fatal: CSS full-viewport modal remains active if OS fullscreen is disallowed
    }
  }, []);

  const closeCameraFullscreen = useCallback(() => {
    setIsCameraFullscreen(false);
    if (nativeWindowFullscreen) {
      void toggleNativeWindowFullscreen(false);
    }
  }, [nativeWindowFullscreen, toggleNativeWindowFullscreen]);

  // Stop & cleanup live WebSocket + Camera stream cleanly (invalidating pending launches)
  const stopCamera = useCallback(() => {
    cameraLaunchSeqRef.current += 1;
    if (framePumpCleanupRef.current) {
      framePumpCleanupRef.current();
      framePumpCleanupRef.current = null;
    }
    if (framePumpTimerRef.current !== null) {
      window.clearInterval(framePumpTimerRef.current);
      framePumpTimerRef.current = null;
    }
    if (socketRef.current) {
      socketRef.current.stopHostCamera();
      socketRef.current.disconnect();
      socketRef.current = null;
    }
    stopMediaStream(mediaStreamRef.current);
    mediaStreamRef.current = null;
    if (asyncEncoderRef.current) {
      asyncEncoderRef.current.dispose();
      asyncEncoderRef.current = null;
    }
    if (videoRef.current) videoRef.current.srcObject = null;
    if (fullscreenVideoRef.current) fullscreenVideoRef.current.srcObject = null;
    lastPredictionPerfRef.current = 0;
    staleLandmarksClearedRef.current = true;
    publishLandmarks(null);
    latestPredictionRef.current = null;
    pipelineMetricsRef.current = DEFAULT_PIPELINE_METRICS;
    pumpStatsRef.current = {
      seq: 0,
      encodingInFlight: false,
      pendingRepump: false,
      lastSentPerfMs: 0,
      lastSeenVideoTime: -1,
      lastSentVideoTime: -1,
      lastSeenPresentedFrames: -1,
      lastSentPresentedFrames: -1,
      cameraFrameTimes: [],
      processedFrameTimes: [],
      droppedFrames: 0,
      serverDroppedFrames: 0,
    };
    setHostPreviewUrl(null);
    setCameraState('idle');
    setLatestPrediction(null);
    setPipelineMetrics(DEFAULT_PIPELINE_METRICS);
    setSocketStatus('disconnected');
  }, []);

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, [stopCamera]);

  // Attach browser video stream when switching active page or fullscreen modal
  useEffect(() => {
    if (settings.cameraSource !== 'browser' || cameraState !== 'connected' || !mediaStreamRef.current) return;
    const el = isCameraFullscreen ? fullscreenVideoRef.current : videoRef.current;
    if (el) {
      if (el.srcObject !== mediaStreamRef.current) {
        el.srcObject = mediaStreamRef.current;
      }
      if (typeof el.play === 'function') {
        void el.play().catch(() => {});
      }
      publishLandmarks(latestPredictionRef.current?.landmarks || null);
    }
  }, [isCameraFullscreen, cameraState, settings.cameraSource, activePage]);

  // Release camera cleanly when leaving active recognition screens (Dashboard, Translate, Practice)
  useEffect(() => {
    const usesCamera =
      isCameraFullscreen ||
      activePage === 'dashboard' ||
      activePage === 'translate' ||
      activePage === 'practice';
    if (!usesCamera && (cameraState === 'connected' || cameraState === 'initializing')) {
      stopCamera();
    }
  }, [activePage, isCameraFullscreen, cameraState, stopCamera]);

  // Start Real Recognition Session (Browser WebRTC OR Host PC Webcam) with overlap protection
  const startCamera = useCallback(
    async (overrideSource?: 'browser' | 'host') => {
      stopCamera();
      const launchSeq = cameraLaunchSeqRef.current;
      const source = overrideSource || settings.cameraSource;
      setCameraErrorMsg(null);
      setCameraState('initializing');

      let stream: MediaStream | null = null;
      if (source === 'browser') {
        const res = await openBrowserCamera({
          deviceId: settings.browserDeviceId || undefined,
          facingMode: settings.facingMode,
          resolution: settings.resolution,
        });
        // Prevent leaked parallel streams if Stop Camera or another Start ran during permission prompt.
        if (launchSeq !== cameraLaunchSeqRef.current) {
          stopMediaStream(res.stream || null);
          return;
        }
        if (!res.ok || !res.stream) {
          setCameraErrorMsg(res.message || 'Unable to start camera.');
          if (res.errorType === 'https_required') setCameraState('https_required');
          else if (res.errorType === 'permission_denied') setCameraState('permission_denied');
          else setCameraState('error');
          addToast(res.message || 'Camera initialization failed.', 'warning');
          return;
        }
        stream = res.stream;
        mediaStreamRef.current = stream;
        if (videoRef.current) videoRef.current.srcObject = stream;
        if (fullscreenVideoRef.current) fullscreenVideoRef.current.srcObject = stream;
      }

      const streamProfile = getRecommendedStreamProfile(detectPlatform() === 'capacitor');
      const effectiveFps = Math.max(8, Math.min(streamProfile.maxFps, settings.targetFps));
      effectiveTargetFpsRef.current = effectiveFps;

      let pumpTrigger: (() => void) | null = null;

      const socket = recognitionEngine.createLiveConnection({
        onStatusChange: (status, detail) => {
          setSocketStatus(status);
          if (status === 'error' && detail) {
            setBackendError(detail);
          } else if (status === 'connected') {
            setBackendError(null);
            pumpTrigger?.();
          }
        },
        onReady: (msg) => {
          if (msg.warnings && msg.warnings.length > 0) {
            addToast(msg.warnings[0], 'warning');
          }
          pumpTrigger?.();
        },
        onSlotFree: () => {
          pumpTrigger?.();
        },
        onPrediction: (pred) => {
          const nowPerf = typeof performance !== 'undefined' ? performance.now() : Date.now();
          lastPredictionPerfRef.current = nowPerf;
          staleLandmarksClearedRef.current = false;
          // Always draw landmarks imperatively at native frame cadence across all active viewfinders.
          publishLandmarks(pred.landmarks || null);

          const procFps = updateRollingFps(pumpStatsRef.current.processedFrameTimes, nowPerf);
          const wsRtt =
            typeof pred.client_sent_ms === 'number' && Number.isFinite(pred.client_sent_ms)
              ? Math.max(0, Math.min(9999, Math.round(Date.now() - pred.client_sent_ms)))
              : null;
          const resText =
            Array.isArray(pred.resolution) && pred.resolution.length >= 2
              ? `${pred.resolution[0]}x${pred.resolution[1]}`
              : pipelineMetricsRef.current.resolution;

          const srvDropped =
            typeof (pred as unknown as { server_dropped_frames?: number }).server_dropped_frames === 'number'
              ? (pred as unknown as { server_dropped_frames: number }).server_dropped_frames
              : 0;
          pumpStatsRef.current.serverDroppedFrames = Math.max(pumpStatsRef.current.serverDroppedFrames, srvDropped);

          pipelineMetricsRef.current = {
            cameraFps: pipelineMetricsRef.current.cameraFps,
            processedFps: source === 'host' ? Math.round(pred.fps || procFps) : procFps,
            droppedFrames: pumpStatsRef.current.droppedFrames + pumpStatsRef.current.serverDroppedFrames,
            wsLatencyMs: wsRtt,
            avgBackendMs:
              typeof pred.avg_processing_ms === 'number'
                ? pred.avg_processing_ms
                : pred.processing_ms,
            resolution: resText,
          };

          if (pred.accepted_event) {
            const sig = `${pred.accepted_event.label}:${pred.accepted_event.start_ms}:${pred.accepted_event.end_ms}`;
            if (lastAcceptedEventSigRef.current !== sig) {
              lastAcceptedEventSigRef.current = sig;
              appendConfirmedToken(
                pred.accepted_event.label,
                pred.accepted_event.category,
                pred.confidence !== null
                  ? Math.round(pred.confidence * 100)
                  : Math.round(pred.accepted_event.score * 100)
              );
            }
          }

          const shouldCommitNow = commitShouldTriggerImmediately(latestPredictionRef.current, pred);
          latestPredictionRef.current = pred;
          if (shouldCommitNow || nowPerf - lastUiCommitMsRef.current >= 180) {
            lastUiCommitMsRef.current = nowPerf;
            setLatestPrediction(pred);
            setPipelineMetrics(pipelineMetricsRef.current);
            if (pred.preview) setHostPreviewUrl(pred.preview);
          }
        },
        onError: (message) => {
          addToast(message, 'error');
        },
      });
      socketRef.current = socket;
      socket.connect({
        mode: recognitionMode,
        showLandmarks: settings.showLandmarks,
        enableHybridTracking: settings.enableHybridTracking,
        source,
        cameraIndex: settings.hostCameraIndex,
        targetFps: effectiveFps,
        backendUrl: settings.backendUrl,
      });

      setCameraState('connected');
      if (settings.autoFullscreenCamera) setIsCameraFullscreen(true);

      if (source === 'browser') {
        if (!captureCanvasRef.current) captureCanvasRef.current = document.createElement('canvas');
        if (!asyncEncoderRef.current) asyncEncoderRef.current = createAsyncJpegEncoder();
        let pumpDisposed = false;
        let rafId: number | null = null;
        let vfcId: number | null = null;
        let lastObservedVideoEl: HTMLVideoElement | null = null;

        type VideoFrameMeta = { presentedFrames?: number };
        type VideoWithVfc = HTMLVideoElement & {
          requestVideoFrameCallback?: (cb: (now: number, meta?: VideoFrameMeta) => void) => number;
          cancelVideoFrameCallback?: (id: number) => void;
        };

        const pumpLatestFrame = (presentedFrames?: number) => {
          if (pumpDisposed || launchSeq !== cameraLaunchSeqRef.current) return;
          const sock = socketRef.current;
          const activeEl = (fullscreenVideoRef.current?.srcObject
            ? fullscreenVideoRef.current
            : videoRef.current) as VideoWithVfc | null;
          if (!sock || !activeEl || !captureCanvasRef.current) return;
          if (activeEl.readyState < 2 || activeEl.videoWidth <= 0 || activeEl.videoHeight <= 0) return;

          const stats = pumpStatsRef.current;
          const nowPerf = typeof performance !== 'undefined' ? performance.now() : Date.now();
          const hasPresented = typeof presentedFrames === 'number' && Number.isFinite(presentedFrames);
          const videoTime = activeEl.currentTime;
          const hasValidTime = Number.isFinite(videoTime);
          // On Android WebView, HTMLVideoElement.currentTime can stall for ~100ms while requestVideoFrameCallback
          // reports every real camera frame via metadata.presentedFrames.
          const isNewPresentedFrame = hasPresented && presentedFrames !== stats.lastSeenPresentedFrames;
          const isNewVideoTime = hasValidTime && videoTime !== stats.lastSeenVideoTime;
          const isNewCameraFrame = isNewPresentedFrame || isNewVideoTime;
          const hasUnsentFrame =
            (hasPresented && presentedFrames !== stats.lastSentPresentedFrames) ||
            (!hasPresented && (!hasValidTime || videoTime !== stats.lastSentVideoTime)) ||
            (stats.pendingRepump && stats.lastSentPerfMs > 0);

          if (isNewCameraFrame) {
            if (isNewPresentedFrame && hasPresented) stats.lastSeenPresentedFrames = presentedFrames!;
            if (isNewVideoTime) stats.lastSeenVideoTime = videoTime;
            pipelineMetricsRef.current = {
              ...pipelineMetricsRef.current,
              cameraFps: updateRollingFps(stats.cameraFrameTimes, nowPerf),
              resolution: `${activeEl.videoWidth}x${activeEl.videoHeight}`,
            };
          } else if (
            stats.lastSentPerfMs > 0 &&
            !hasUnsentFrame &&
            nowPerf - stats.lastSentPerfMs < 75
          ) {
            // Skip duplicate timestamps inside normal frame cadence while recovering if WebView stalls metadata.
            return;
          }

          const cappedTarget = Math.max(8, Math.min(streamProfile.maxFps, effectiveTargetFpsRef.current));
          const minIntervalMs = Math.max(8, Math.floor(1000 / cappedTarget) - 10);
          if (nowPerf - stats.lastSentPerfMs < minIntervalMs) {
            if (isNewCameraFrame) stats.pendingRepump = true;
            return;
          }

          if (!sock.canSendFrame() || stats.encodingInFlight) {
            if (isNewCameraFrame && hasUnsentFrame) {
              stats.pendingRepump = true;
              stats.droppedFrames += 1;
              pipelineMetricsRef.current = {
                ...pipelineMetricsRef.current,
                droppedFrames: stats.droppedFrames + stats.serverDroppedFrames,
              };
            }
            return;
          }

          stats.encodingInFlight = true;
          stats.pendingRepump = false;
          stats.lastSentPerfMs = nowPerf;
          if (hasValidTime) stats.lastSentVideoTime = videoTime;
          if (hasPresented) stats.lastSentPresentedFrames = presentedFrames!;
          else if (stats.lastSeenPresentedFrames >= 0) stats.lastSentPresentedFrames = stats.lastSeenPresentedFrames;
          const seq = ++stats.seq;
          const sentEpochMs = Date.now();
          const canvas = captureCanvasRef.current;
          const workerEnc = asyncEncoderRef.current;
          const sendBuf = typeof sock.sendBinaryJpegBuffer === 'function' ? sock.sendBinaryJpegBuffer.bind(sock) : null;
          const sendBin = typeof sock.sendBinaryFrame === 'function' ? sock.sendBinaryFrame.bind(sock) : null;
          const finishEncode = () => {
            stats.encodingInFlight = false;
            if (!pumpDisposed && stats.pendingRepump) {
              pumpLatestFrame();
            }
          };

          if (workerEnc && sendBuf) {
            void workerEnc
              .encode(activeEl, streamProfile.maxWidth, streamProfile.jpegQuality)
              .then(async (jpegBuf) => {
                if (pumpDisposed || !socketRef.current) return;
                if (jpegBuf) {
                  sendBuf(jpegBuf, { seq, sentMs: sentEpochMs });
                } else if (sendBin) {
                  const captured = await captureVideoFrameJpegBlob(
                    activeEl,
                    canvas,
                    streamProfile.maxWidth,
                    streamProfile.jpegQuality
                  );
                  if (pumpDisposed || !socketRef.current) return;
                  if (captured) await sendBin(captured.blob, { seq, sentMs: sentEpochMs });
                }
              })
              .catch(() => {})
              .finally(finishEncode);
          } else if (sendBin) {
            void captureVideoFrameJpegBlob(
              activeEl,
              canvas,
              streamProfile.maxWidth,
              streamProfile.jpegQuality
            )
              .then(async (captured) => {
                if (pumpDisposed || !socketRef.current) return;
                if (captured) {
                  await sendBin(captured.blob, {
                    seq,
                    sentMs: sentEpochMs,
                  });
                } else {
                  const dataUrl = captureVideoFrameJpeg(
                    activeEl,
                    canvas,
                    streamProfile.maxWidth,
                    streamProfile.jpegQuality
                  );
                  if (dataUrl) {
                    socketRef.current.sendFrame(dataUrl, {
                      seq,
                      sentMs: sentEpochMs,
                    });
                  }
                }
              })
              .catch(() => {})
              .finally(finishEncode);
          } else {
            try {
              const dataUrl = captureVideoFrameJpeg(
                activeEl,
                canvas,
                streamProfile.maxWidth,
                streamProfile.jpegQuality
              );
              if (dataUrl) {
                sock.sendFrame(dataUrl, { seq, sentMs: sentEpochMs });
              }
            } finally {
              finishEncode();
            }
          }
        };

        const bindVideoFrameCallback = () => {
          const activeEl = (fullscreenVideoRef.current?.srcObject
            ? fullscreenVideoRef.current
            : videoRef.current) as VideoWithVfc | null;
          if (!activeEl || activeEl === lastObservedVideoEl) return;
          if (lastObservedVideoEl && vfcId !== null) {
            (lastObservedVideoEl as VideoWithVfc).cancelVideoFrameCallback?.(vfcId);
            vfcId = null;
          }
          lastObservedVideoEl = activeEl;
          pumpStatsRef.current.lastSeenVideoTime = -1;
          pumpStatsRef.current.lastSentVideoTime = -1;
          pumpStatsRef.current.lastSeenPresentedFrames = -1;
          pumpStatsRef.current.lastSentPresentedFrames = -1;
          if (typeof activeEl.play === 'function') {
            void activeEl.play().catch(() => {});
          }
          if (typeof activeEl.requestVideoFrameCallback === 'function') {
            const onVfc = (_now: number, meta?: VideoFrameMeta) => {
              if (pumpDisposed) return;
              pumpLatestFrame(meta?.presentedFrames);
              if (typeof activeEl.requestVideoFrameCallback === 'function') {
                vfcId = activeEl.requestVideoFrameCallback(onVfc);
              }
            };
            vfcId = activeEl.requestVideoFrameCallback(onVfc);
          }
        };

        const onRafTick = () => {
          if (pumpDisposed) return;
          bindVideoFrameCallback();
          pumpLatestFrame();
          rafId = window.requestAnimationFrame(onRafTick);
        };

        pumpTrigger = pumpLatestFrame;
        bindVideoFrameCallback();
        rafId = window.requestAnimationFrame(onRafTick);
        framePumpTimerRef.current = window.setInterval(() => {
          const nowPerf = typeof performance !== 'undefined' ? performance.now() : Date.now();
          if (
            cameraStateRef.current === 'connected' &&
            lastPredictionPerfRef.current > 0 &&
            !staleLandmarksClearedRef.current &&
            nowPerf - lastPredictionPerfRef.current > 1200
          ) {
            staleLandmarksClearedRef.current = true;
            publishLandmarks(null);
          }
          bindVideoFrameCallback();
          pumpLatestFrame();
        }, 120);

        framePumpCleanupRef.current = () => {
          pumpDisposed = true;
          if (rafId !== null) window.cancelAnimationFrame(rafId);
          if (lastObservedVideoEl && vfcId !== null) {
            (lastObservedVideoEl as VideoWithVfc).cancelVideoFrameCallback?.(vfcId);
          }
          if (framePumpTimerRef.current !== null) {
            window.clearInterval(framePumpTimerRef.current);
            framePumpTimerRef.current = null;
          }
        };
      }
    },
    [
      stopCamera,
      settings.cameraSource,
      settings.browserDeviceId,
      settings.facingMode,
      settings.resolution,
      settings.hostCameraIndex,
      settings.targetFps,
      settings.showLandmarks,
      settings.enableHybridTracking,
      settings.backendUrl,
      settings.autoFullscreenCamera,
      recognitionMode,
      addToast,
      appendConfirmedToken,
    ]
  );

  // Sync live mode / overlay / FPS toggles cleanly to open WebSocket without stopping camera
  useEffect(() => {
    const profile = getRecommendedStreamProfile(detectPlatform() === 'capacitor');
    const cappedFps = Math.max(8, Math.min(profile.maxFps, settings.targetFps));
    effectiveTargetFpsRef.current = cappedFps;
    socketRef.current?.updateConfig({
      mode: recognitionMode,
      showLandmarks: settings.showLandmarks,
      enableHybridTracking: settings.enableHybridTracking,
      targetFps: cappedFps,
    });
  }, [recognitionMode, settings.showLandmarks, settings.enableHybridTracking, settings.targetFps]);

  const handleSwitchCameraSource = useCallback(() => {
    const next = settings.cameraSource === 'browser' ? 'host' : 'browser';
    stopCamera();
    setSettings((s) => ({ ...s, cameraSource: next }));
    addToast(
      `Camera source set to ${next === 'browser' ? 'Device Browser Camera' : 'Host PC OpenCV Webcam'}.`,
      'info'
    );
  }, [settings.cameraSource, stopCamera, addToast]);

  const handleFlipBrowserCamera = useCallback(() => {
    const nextFacing = settings.facingMode === 'user' ? 'environment' : 'user';
    setSettings((s) => ({
      ...s,
      facingMode: nextFacing,
      browserDeviceId: '',
      mirrorCamera: nextFacing === 'user',
    }));
    if (cameraState === 'connected' && settings.cameraSource === 'browser') {
      window.setTimeout(() => startCamera('browser'), 60);
    }
  }, [settings.facingMode, settings.cameraSource, cameraState, startCamera]);

  // Sentence Editing Handlers
  const handleCommitSpace = useCallback(() => {
    pushUndo();
    setSentence((prev) => {
      const pending = currentWordLetters.join('');
      if (pending) return prev ? `${prev} ${pending}` : pending;
      return prev ? `${prev} ` : '';
    });
    setCurrentWordLetters([]);
  }, [pushUndo, currentWordLetters]);

  const handleBackspace = useCallback(() => {
    pushUndo();
    if (currentWordLetters.length > 0) {
      setCurrentWordLetters((prev) => prev.slice(0, -1));
    } else if (sentence.length > 0) {
      setSentence((prev) => prev.slice(0, -1));
    }
  }, [pushUndo, currentWordLetters, sentence]);

  const handleClearWord = useCallback(() => {
    if (!currentWordLetters.length) return;
    pushUndo();
    setCurrentWordLetters([]);
  }, [pushUndo, currentWordLetters]);

  const handleClearSentence = useCallback(() => {
    if (!fullComposedText) return;
    pushUndo();
    setSentence('');
    setCurrentWordLetters([]);
    addToast('Sentence cleared.', 'info');
  }, [pushUndo, fullComposedText, addToast]);

  const handleUndo = useCallback(() => {
    setUndoStack((prev) => {
      if (!prev.length) return prev;
      const top = prev[prev.length - 1];
      setSentence(top.sentence);
      setCurrentWordLetters(top.letters);
      return prev.slice(0, -1);
    });
  }, []);

  const handleInsertPunctuation = useCallback(
    (mark: string) => {
      pushUndo();
      setSentence((prev) => {
        const pending = currentWordLetters.join('');
        const combined = [prev, pending].filter(Boolean).join(' ').trimEnd();
        return combined ? `${combined}${mark}` : mark;
      });
      setCurrentWordLetters([]);
    },
    [pushUndo, currentWordLetters]
  );

  const handleManualTextChange = useCallback(
    (nextText: string) => {
      pushUndo();
      setSentence(nextText);
      setCurrentWordLetters([]);
    },
    [pushUndo]
  );

  const handleCopyText = useCallback(
    async (text = fullComposedText) => {
      if (!text.trim()) {
        addToast('Nothing to copy yet.', 'warning');
        return;
      }
      try {
        await navigator.clipboard.writeText(text);
        addToast('Copied sentence to clipboard.', 'success');
      } catch {
        addToast('Clipboard permission unavailable in this browser.', 'warning');
      }
    },
    [fullComposedText, addToast]
  );

  const handleDownloadTxt = useCallback(() => {
    if (!fullComposedText.trim()) return;
    const blob = new Blob([fullComposedText], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `handsign-${new Date().toISOString().slice(0, 10)}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  }, [fullComposedText]);

  const handleSaveSession = useCallback(
    async (overrideText?: string, overrideMode?: string) => {
      const txt = (overrideText ?? fullComposedText).trim();
      if (!txt) {
        addToast('Cannot save an empty sentence.', 'warning');
        return;
      }
      try {
        const confVals = recentTimeline
          .map((e) => e.confidence)
          .filter((c): c is number => c !== null);
        const avgConf = confVals.length
          ? Math.round(confVals.reduce((a, b) => a + b, 0) / confVals.length)
          : null;
        const res = await recognitionEngine.saveSession(
          {
            mode: overrideMode || recognitionMode,
            text: txt,
            events: recentTimeline.slice(0, 30),
            avg_confidence: avgConf,
          },
          settings.backendUrl
        );
        setSessions((prev) => [res.session, ...prev]);
        setSessionsStats(res.stats);
        addToast('Session saved to history.', 'success');
      } catch (err) {
        addToast(err instanceof Error ? err.message : 'Unable to save session.', 'error');
      }
    },
    [fullComposedText, recognitionMode, recentTimeline, settings.backendUrl, addToast]
  );

  const handleDeleteSession = useCallback(
    async (id: string) => {
      try {
        await recognitionEngine.deleteSession(id, settings.backendUrl);
        setSessions((prev) => prev.filter((s) => s.id !== id));
        setSessionsStats((prev) => ({ ...prev, total_sessions: Math.max(0, prev.total_sessions - 1) }));
        addToast('Session deleted.', 'info');
      } catch (err) {
        addToast(err instanceof Error ? err.message : 'Failed to delete session.', 'error');
      }
    },
    [settings.backendUrl, addToast]
  );

  const handleClearAllSessions = useCallback(async () => {
    try {
      await recognitionEngine.clearSessions(settings.backendUrl);
      setSessions([]);
      setSessionsStats({ total_sessions: 0, total_words: 0, total_events: 0 });
      addToast('All saved sessions cleared.', 'info');
    } catch (err) {
      addToast(err instanceof Error ? err.message : 'Failed to clear history.', 'error');
    }
  }, [settings.backendUrl, addToast]);

  // Subscribe to native & web lifecycle events (background/pause/screen lock, foreground, network, Android back)
  useEffect(() => {
    return subscribeAppLifecycle({
      onBackground: () => {
        const wasActive =
          cameraStateRef.current === 'connected' || cameraStateRef.current === 'initializing';
        resumeCameraOnForegroundRef.current = wasActive;
        if (wasActive) {
          stopCamera();
        }
        handleStopSpeech();
      },
      onForeground: () => {
        void loadBackendData();
        if (resumeCameraOnForegroundRef.current) {
          resumeCameraOnForegroundRef.current = false;
          const page = activePageRef.current;
          if (page === 'dashboard' || page === 'translate' || page === 'practice') {
            void startCamera();
          }
        }
      },
      onOffline: () => {
        setBackendError('Device appears offline. Reconnect to the same Wi-Fi network as your laptop.');
      },
      onOnline: () => {
        void loadBackendData();
      },
      onAndroidBack: () => {
        if (commandPaletteOpen) {
          setCommandPaletteOpen(false);
          return true;
        }
        if (quickRefOpen) {
          setQuickRefOpen(false);
          return true;
        }
        if (shortcutsModalOpen) {
          setShortcutsModalOpen(false);
          return true;
        }
        if (themeMenuOpen) {
          setThemeMenuOpen(false);
          return true;
        }
        if (isCameraFullscreen) {
          setIsCameraFullscreen(false);
          return true;
        }
        if (sidebarOpen) {
          setSidebarOpen(false);
          return true;
        }
        const prev = pageHistoryRef.current.pop();
        if (prev && prev !== activePageRef.current) {
          setActivePage(prev);
          return true;
        }
        if (activePageRef.current !== 'dashboard') {
          setActivePage('dashboard');
          return true;
        }
        stopCamera();
        return false;
      },
    });
  }, [
    stopCamera,
    startCamera,
    handleStopSpeech,
    loadBackendData,
    commandPaletteOpen,
    quickRefOpen,
    shortcutsModalOpen,
    themeMenuOpen,
    isCameraFullscreen,
    sidebarOpen,
  ]);

  // Global keyboard shortcuts (paused during active typing)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName?.toLowerCase();
      const editing = tag === 'input' || tag === 'textarea' || tag === 'select';
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCommandPaletteOpen((o) => !o);
        return;
      }
      if (e.key === 'Escape') {
        setCommandPaletteOpen(false);
        setQuickRefOpen(false);
        closeCameraFullscreen();
        setShortcutsModalOpen(false);
        setThemeMenuOpen(false);
        return;
      }
      if (editing) return;
      if (e.key.toLowerCase() === 'f' && (activePage === 'translate' || activePage === 'dashboard' || isCameraFullscreen)) {
        e.preventDefault();
        if (isCameraFullscreen) closeCameraFullscreen();
        else setIsCameraFullscreen(true);
      } else if (e.code === 'Space' && (activePage === 'translate' || isCameraFullscreen)) {
        e.preventDefault();
        if (cameraState === 'connected') stopCamera();
        else startCamera();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && activePage === 'translate') {
        e.preventDefault();
        handleUndo();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [activePage, isCameraFullscreen, cameraState, startCamera, stopCamera, handleUndo, closeCameraFullscreen]);

  const recognitionState: RecognitionState =
    cameraState !== 'connected'
      ? 'DISCONNECTED'
      : latestPrediction?.recognition_state || 'NO_HAND';

  const cameraProps = {
    videoRef,
    cameraState,
    cameraSource: settings.cameraSource,
    socketStatus,
    hostPreviewUrl,
    errorMessage: cameraErrorMsg,
    mirrorCamera: settings.mirrorCamera,
    showLandmarks: settings.showLandmarks,
    showLinks: settings.showHandBodyLinks,
    landmarkSubRef,
    subscribeLandmarks,
    pipelineMetrics,
    onStart: () => startCamera(),
    onStop: stopCamera,
    onToggleSource: handleSwitchCameraSource,
    onToggleLandmarks: () => setSettings((s) => ({ ...s, showLandmarks: !s.showLandmarks })),
    onToggleMirror: () => setSettings((s) => ({ ...s, mirrorCamera: !s.mirrorCamera })),
    onFullscreen: () => setIsCameraFullscreen(true),
    onFlipBrowserCamera: handleFlipBrowserCamera,
    aspectRatio: settings.aspectRatio || 'auto',
    onChangeAspectRatio: (aspectRatio: CameraAspectRatio) => setSettings((s) => ({ ...s, aspectRatio })),
  };

  const openPracticeWith = (category: RecognitionMode, value: string) => {
    setPracticeTarget({ category, value });
    setPracticeLaunchMode('webcam');
    navigateTo('practice');
    setQuickRefOpen(false);
    setIsCameraFullscreen(false);
    setSidebarOpen(false);
  };

  const navItemClass = (active: boolean) =>
    `w-full flex items-center justify-between px-3 py-2.5 rounded-xl text-xs font-medium hs-press ${
      active ? `${accentSoft} border` : `${activeTheme.textMuted} ${activeTheme.hoverRow}`
    }`;

  const pageTitles: Record<PageId, string> = {
    dashboard: 'System Overview',
    translate: 'HandSign Translator',
    alphabet: 'Alphabets (A–Z)',
    numbers: 'Numbers (0–9)',
    gestures: 'Word Mode Vocabulary',
    practice: 'Practice & Media Analyzer',
    history: 'Translation History',
    settings: 'Settings & Connection',
    help: 'Help & Mobile Setup',
  };

  const mobileNavItems: Array<{ id: PageId; label: string; icon: React.ReactNode }> = [
    { id: 'translate', label: 'Translate', icon: <Video className="w-4 h-4" /> },
    { id: 'practice', label: 'Practice', icon: <Target className="w-4 h-4" /> },
    { id: 'gestures', label: 'Library', icon: <Sparkles className="w-4 h-4" /> },
    { id: 'dashboard', label: 'Overview', icon: <LayoutDashboard className="w-4 h-4" /> },
    { id: 'settings', label: 'Settings', icon: <Settings className="w-4 h-4" /> },
  ];

  return (
    <div
      className={`min-h-dvh-full lg:h-dvh-full lg:overflow-hidden flex ${activeTheme.bgPage} ${settings.reducedMotion ? 'reduced-motion' : ''} pt-safe`}
    >
      {/* Mobile Sidebar Backdrop */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/60 backdrop-blur-xs lg:hidden hs-backdrop"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* SIDEBAR (Desktop collapsible rail / Mobile drawer) */}
      <aside
        className={`fixed inset-y-0 left-0 z-50 w-64 ${
          sidebarCollapsed ? 'lg:w-[72px]' : 'lg:w-64'
        } border-r pt-safe pb-safe flex flex-col justify-between transition-[transform,width] duration-200 lg:sticky lg:top-0 lg:h-dvh-full lg:translate-x-0 ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full'
        } ${activeTheme.bgSidebar}`}
      >
        <div className={`${sidebarCollapsed ? 'lg:p-2.5 p-4' : 'p-4'} space-y-5 overflow-y-auto`}>
          <div className={`flex items-center ${sidebarCollapsed ? 'lg:justify-center justify-between' : 'justify-between'} gap-1.5`}>
            <button
              type="button"
              onClick={() => {
                navigateTo('translate');
                setSidebarOpen(false);
              }}
              className="flex items-center gap-2.5 text-left"
              title="HandSign Home"
            >
              <HandSignLogo size={32} accentHex={accent.hexPrimary} darkMode={darkMode} />
              <div className={sidebarCollapsed ? 'lg:hidden' : ''}>
                <div className="text-sm font-bold tracking-tight">HandSign</div>
                <div className={`text-[10px] font-mono ${activeTheme.textMuted}`}>ISL TRANSLATOR</div>
              </div>
            </button>
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={toggleSidebarCollapsed}
                className={`hidden lg:inline-flex p-1.5 rounded-lg border ${activeTheme.btnSecondary} hs-press`}
                aria-label={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
                title={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
              >
                {sidebarCollapsed ? <ChevronRight className="w-3.5 h-3.5" /> : <ChevronLeft className="w-3.5 h-3.5" />}
              </button>
              <button
                type="button"
                onClick={() => setSidebarOpen(false)}
                className={`lg:hidden p-1.5 rounded-lg border ${activeTheme.btnSecondary}`}
                aria-label="Close navigation menu"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          </div>

          <nav className="space-y-1">
            <button
              type="button"
              title="Live Translate"
              onClick={() => { navigateTo('translate'); setSidebarOpen(false); }}
              className={`${navItemClass(activePage === 'translate')} ${sidebarCollapsed ? 'lg:justify-center lg:px-0' : ''}`}
            >
              <span className="flex items-center gap-2.5">
                <Video className="w-4 h-4 shrink-0" style={{ color: activePage === 'translate' ? accent.hexPrimary : undefined }} />
                <span className={sidebarCollapsed ? 'lg:hidden' : ''}>Live Translate</span>
              </span>
              {cameraState === 'connected' && <span className={`w-2 h-2 rounded-full bg-emerald-500 hs-live-dot ${sidebarCollapsed ? 'lg:hidden' : ''}`} />}
            </button>

            <button
              type="button"
              title="Practice & Media"
              onClick={() => { navigateTo('practice'); setSidebarOpen(false); }}
              className={`${navItemClass(activePage === 'practice')} ${sidebarCollapsed ? 'lg:justify-center lg:px-0' : ''}`}
            >
              <span className="flex items-center gap-2.5">
                <Target className="w-4 h-4 shrink-0" style={{ color: activePage === 'practice' ? accent.hexPrimary : undefined }} />
                <span className={sidebarCollapsed ? 'lg:hidden' : ''}>Practice &amp; Media</span>
              </span>
            </button>

            <div>
              <button
                type="button"
                title="Signs Reference (Alphabets A–Z)"
                onClick={() => {
                  if (sidebarCollapsed) {
                    navigateTo('alphabet');
                  } else {
                    setSignsMenuOpen((o) => !o);
                  }
                }}
                className={`${navItemClass(activePage === 'alphabet' || activePage === 'numbers')} ${sidebarCollapsed ? 'lg:justify-center lg:px-0' : ''}`}
              >
                <span className="flex items-center gap-2.5">
                  <Type className="w-4 h-4 shrink-0" style={{ color: activePage === 'alphabet' || activePage === 'numbers' ? accent.hexPrimary : undefined }} />
                  <span className={sidebarCollapsed ? 'lg:hidden' : ''}>Signs Reference</span>
                </span>
              </button>
              {signsMenuOpen && (
                <div className={`ml-5 pl-3 mt-1 space-y-1 border-l ${activeTheme.borderHairline} ${sidebarCollapsed ? 'lg:hidden' : ''}`}>
                  <button
                    type="button"
                    onClick={() => { navigateTo('alphabet'); setSidebarOpen(false); }}
                    className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-md text-xs ${
                      activePage === 'alphabet' ? `${accentSoft} border` : `${activeTheme.textMuted} ${activeTheme.hoverRow}`
                    }`}
                  >
                    <span>Alphabets</span>
                    <span className="font-mono text-[10px]">A–Z</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => { navigateTo('numbers'); setSidebarOpen(false); }}
                    className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-md text-xs ${
                      activePage === 'numbers' ? `${accentSoft} border` : `${activeTheme.textMuted} ${activeTheme.hoverRow}`
                    }`}
                  >
                    <span>Numbers</span>
                    <span className="font-mono text-[10px]">0–9</span>
                  </button>
                </div>
              )}
              {sidebarCollapsed && (
                <button
                  type="button"
                  title="Numbers (0–9)"
                  onClick={() => navigateTo('numbers')}
                  className={`hidden lg:flex ${navItemClass(activePage === 'numbers')} justify-center px-0 mt-1`}
                >
                  <Hash className="w-4 h-4 shrink-0" style={{ color: activePage === 'numbers' ? accent.hexPrimary : undefined }} />
                </button>
              )}
            </div>

            <button
              type="button"
              title="Word Vocabulary"
              onClick={() => { navigateTo('gestures'); setSidebarOpen(false); }}
              className={`${navItemClass(activePage === 'gestures')} ${sidebarCollapsed ? 'lg:justify-center lg:px-0' : ''}`}
            >
              <span className="flex items-center gap-2.5">
                <Sparkles className="w-4 h-4 shrink-0" style={{ color: activePage === 'gestures' ? accent.hexPrimary : undefined }} />
                <span className={sidebarCollapsed ? 'lg:hidden' : ''}>Word Vocabulary</span>
              </span>
            </button>

            <button
              type="button"
              title="Settings"
              onClick={() => { navigateTo('settings'); setSidebarOpen(false); }}
              className={`${navItemClass(activePage === 'settings')} ${sidebarCollapsed ? 'lg:justify-center lg:px-0' : ''}`}
            >
              <span className="flex items-center gap-2.5">
                <Settings className="w-4 h-4 shrink-0" style={{ color: activePage === 'settings' ? accent.hexPrimary : undefined }} />
                <span className={sidebarCollapsed ? 'lg:hidden' : ''}>Settings</span>
              </span>
            </button>

            <div className={`pt-2 mt-2 border-t ${activeTheme.borderHairline}`}>
              <button
                type="button"
                onClick={() => setMoreNavOpen((v) => !v)}
                className={`w-full flex items-center justify-between px-3 py-2 rounded-xl text-[11px] font-mono uppercase tracking-wider ${activeTheme.textMuted} ${activeTheme.hoverRow} ${
                  sidebarCollapsed ? 'lg:hidden' : ''
                }`}
              >
                <span>More</span>
                {moreNavOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
              </button>
              {(moreNavOpen || sidebarCollapsed) && (
                <div className={`mt-1 space-y-1 ${moreNavOpen ? '' : 'hidden lg:block'}`}>
                  <button
                    type="button"
                    title="System Overview"
                    onClick={() => { navigateTo('dashboard'); setSidebarOpen(false); }}
                    className={`${navItemClass(activePage === 'dashboard')} ${sidebarCollapsed ? 'lg:justify-center lg:px-0' : ''}`}
                  >
                    <span className="flex items-center gap-2.5">
                      <LayoutDashboard className="w-4 h-4 shrink-0" style={{ color: activePage === 'dashboard' ? accent.hexPrimary : undefined }} />
                      <span className={sidebarCollapsed ? 'lg:hidden' : ''}>System Overview</span>
                    </span>
                  </button>
                  <button
                    type="button"
                    title="History"
                    onClick={() => { navigateTo('history'); setSidebarOpen(false); }}
                    className={`${navItemClass(activePage === 'history')} ${sidebarCollapsed ? 'lg:justify-center lg:px-0' : ''}`}
                  >
                    <span className="flex items-center gap-2.5">
                      <History className="w-4 h-4 shrink-0" style={{ color: activePage === 'history' ? accent.hexPrimary : undefined }} />
                      <span className={sidebarCollapsed ? 'lg:hidden' : ''}>History</span>
                    </span>
                    <span className={`font-mono text-[10px] opacity-70 ${sidebarCollapsed ? 'lg:hidden' : ''}`}>{sessions.length}</span>
                  </button>
                  <button
                    type="button"
                    title="Help & Mobile Setup"
                    onClick={() => { navigateTo('help'); setSidebarOpen(false); }}
                    className={`${navItemClass(activePage === 'help')} ${sidebarCollapsed ? 'lg:justify-center lg:px-0' : ''}`}
                  >
                    <span className="flex items-center gap-2.5">
                      <HelpCircle className="w-4 h-4 shrink-0" style={{ color: activePage === 'help' ? accent.hexPrimary : undefined }} />
                      <span className={sidebarCollapsed ? 'lg:hidden' : ''}>Help &amp; Mobile Setup</span>
                    </span>
                  </button>
                </div>
              )}
            </div>
          </nav>
        </div>

        {/* Bottom Theme Swatch & Shortcut Link */}
        <div className={`${sidebarCollapsed ? 'lg:p-2 p-3.5' : 'p-3.5'} border-t ${activeTheme.borderHairline} space-y-3`}>
          <div className={`grid grid-cols-5 gap-1.5 ${sidebarCollapsed ? 'lg:hidden' : ''}`}>
            {Object.values(STUDIO_THEMES).map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setThemeId(t.id)}
                title={t.name}
                className="h-6 rounded-md border flex items-center justify-center hs-press"
                style={{
                  backgroundColor: t.swatch[0],
                  borderColor: themeId === t.id ? accent.hexPrimary : 'rgba(128,128,128,0.28)',
                }}
              >
                <span className="w-2 h-2 rounded-full" style={{ backgroundColor: t.swatch[2] }} />
              </button>
            ))}
          </div>
          <button
            type="button"
            title="Keyboard Shortcuts"
            onClick={() => setShortcutsModalOpen(true)}
            className={`w-full flex items-center justify-center gap-1.5 py-1.5 rounded-lg border text-[11px] ${activeTheme.btnSecondary}`}
          >
            <Keyboard className="w-3.5 h-3.5" />
            <span className={sidebarCollapsed ? 'lg:hidden' : ''}>Shortcuts</span>
          </button>
        </div>
      </aside>

      {/* MAIN CONTENT SHELL */}
      <div className="flex-1 flex flex-col min-w-0 lg:h-dvh-full lg:overflow-y-auto">
        <header className={`sticky top-0 z-30 h-14 border-b ${activeTheme.bgSidebar} px-4 lg:px-7 flex items-center justify-between gap-3`}>
          <div className="flex items-center gap-2.5 min-w-0">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              className={`lg:hidden p-2 rounded-lg border ${activeTheme.btnSecondary}`}
              aria-label="Open menu"
            >
              <Menu className="w-4 h-4" />
            </button>
            <h1 className="text-sm sm:text-[15px] font-semibold truncate">{pageTitles[activePage]}</h1>
          </div>

          <button
            type="button"
            onClick={() => { setCommandQuery(''); setCommandPaletteOpen(true); }}
            className={`hidden md:flex items-center justify-between gap-4 px-3 py-1.5 rounded-lg border text-xs w-64 lg:w-80 ${activeTheme.bgInset} ${activeTheme.textMuted}`}
          >
            <span className="flex items-center gap-2 truncate">
              <Search className="w-3.5 h-3.5 shrink-0" />
              <span className="truncate">Jump to sign, page, or tool...</span>
            </span>
            <kbd className={`px-1.5 py-0.5 rounded text-[10px] font-mono border ${activeTheme.bgCard}`}>Ctrl K</kbd>
          </button>

          <div className="flex items-center gap-1.5 relative">
            <button
              type="button"
              onClick={() => setIsCameraFullscreen(true)}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium hs-press ${
                cameraState === 'connected' ? accentSoft : activeTheme.btnSecondary
              }`}
              title="Fullscreen Camera (F)"
            >
              <span className={`w-1.5 h-1.5 rounded-full ${cameraState === 'connected' ? 'bg-emerald-500 hs-live-dot' : 'bg-zinc-500'}`} />
              <Maximize2 className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Cam</span>
            </button>

            <button
              type="button"
              onClick={() => setQuickRefOpen((o) => !o)}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium hs-press ${
                quickRefOpen ? accentSoft : activeTheme.btnSecondary
              }`}
              aria-label="Toggle quick sign reference"
            >
              <BookOpen className="w-3.5 h-3.5" />
            </button>

            <div className="relative">
              <button
                type="button"
                onClick={() => setThemeMenuOpen((o) => !o)}
                className={`p-2 rounded-lg border hs-press ${themeMenuOpen ? accentSoft : activeTheme.btnSecondary}`}
                aria-label="Theme menu"
              >
                <Palette className="w-3.5 h-3.5" />
              </button>
              {themeMenuOpen && (
                <div className={`absolute right-0 mt-2 w-56 rounded-xl border p-3 shadow-2xl z-50 space-y-3 hs-pop ${activeTheme.bgCard}`}>
                  <div className="space-y-1">
                    {Object.values(STUDIO_THEMES).map((t) => (
                      <button
                        key={t.id}
                        type="button"
                        onClick={() => { setThemeId(t.id); setThemeMenuOpen(false); }}
                        className={`w-full flex items-center justify-between px-2 py-1.5 rounded-lg text-xs ${
                          themeId === t.id ? `${accentSoft} border` : activeTheme.hoverRow
                        }`}
                      >
                        <span>{t.name}</span>
                        <span className="w-3 h-3 rounded-full border border-white/20" style={{ backgroundColor: t.swatch[0] }} />
                      </button>
                    ))}
                  </div>
                  <div className="flex flex-wrap gap-1.5 pt-2 border-t border-white/10">
                    {Object.values(ACCENT_INKS).map((ink) => (
                      <button
                        key={ink.id}
                        type="button"
                        onClick={() => setAccentId(ink.id)}
                        className="w-6 h-6 rounded-full border border-white/20"
                        style={{
                          backgroundColor: ink.hexPrimary,
                          boxShadow: accentId === ink.id ? `0 0 0 2px white` : 'none',
                        }}
                        title={ink.name}
                      />
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        </header>

        {/* Desktop Sidecar Starting Banner */}
        {detectPlatform() === 'tauri' &&
          !backendError &&
          (tauriBackend?.phase === 'starting' || tauriBackend?.phase === 'connecting') && (
            <div className="bg-indigo-500/10 border-b border-indigo-500/25 px-4 lg:px-7 py-2.5 flex items-center justify-between gap-2 text-xs text-indigo-300">
              <div className="flex items-center gap-2 min-w-0">
                <RefreshCw className="w-3.5 h-3.5 animate-spin shrink-0" />
                <span className="truncate">{tauriBackend.message}</span>
              </div>
              <span className="text-[10px] font-mono opacity-80 shrink-0">{tauriBackend.mode}</span>
            </div>
          )}

        {/* Backend Offline Banner */}
        {backendError && (
          <div className="bg-amber-500/15 border-b border-amber-500/30 px-4 lg:px-7 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs text-amber-300">
            <div className="flex items-center gap-2 min-w-0">
              <WifiOff className="w-4 h-4 shrink-0" />
              <span className="truncate">
                {detectPlatform() === 'tauri'
                  ? `Desktop backend issue: ${backendError}`
                  : `Python backend unreachable (${settings.backendUrl || 'same origin'}): ${backendError}`}
              </span>
            </div>
            <div className="flex items-center gap-2">
              {detectPlatform() === 'tauri' && (
                <button
                  type="button"
                  onClick={() => void handleRestartTauriBackend()}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-amber-400/40 text-xs font-medium hover:bg-amber-500/20"
                >
                  <RefreshCw className="w-3 h-3" /> Restart Backend
                </button>
              )}
              <button
                type="button"
                onClick={loadBackendData}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-amber-400/40 text-xs font-medium hover:bg-amber-500/20"
              >
                <RefreshCw className="w-3 h-3" /> Retry
              </button>
              {detectPlatform() !== 'tauri' && (
                <button
                  type="button"
                  onClick={() => navigateTo('settings')}
                  className="px-2.5 py-1 rounded border border-amber-400/40 text-xs font-medium hover:bg-amber-500/20"
                >
                  Configure Host
                </button>
              )}
            </div>
          </div>
        )}

        {/* Active Screen Viewport (padded cleanly for mobile bottom nav & taskbar clearance) */}
        <main className="flex-1 p-4 lg:p-7 pb-24 lg:pb-8 max-w-7xl w-full mx-auto">
          <div key={activePage} className="hs-page-enter">
          {activePage === 'dashboard' && (
            <DashboardScreen
              theme={activeTheme}
              accent={accent}
              padCard={padCard}
              capabilities={capabilities}
              sessions={sessions}
              sessionsStats={sessionsStats}
              masteredAlphabets={masteredAlphabets}
              masteredNumbers={masteredNumbers}
              cameraProps={cameraProps}
              recognitionMode={recognitionMode}
              onModeChange={setRecognitionMode}
              latestPrediction={latestPrediction}
              pipelineMetrics={pipelineMetrics}
              recognitionState={recognitionState}
              fullComposedText={fullComposedText}
              onNavigate={navigateTo}
              onOpenMediaUpload={() => {
                setPracticeLaunchMode('media');
                navigateTo('practice');
              }}
              onSpeak={() => handleSpeak()}
            />
          )}

          {activePage === 'translate' && (
            <LiveTranslateScreen
              theme={activeTheme}
              accent={accent}
              padCard={padCard}
              recognitionMode={recognitionMode}
              onModeChange={setRecognitionMode}
              settings={settings}
              setSettings={setSettings}
              cameraProps={cameraProps}
              latestPrediction={latestPrediction}
              pipelineMetrics={pipelineMetrics}
              recognitionState={recognitionState}
              recentTimeline={recentTimeline}
              sentenceProps={{
                currentWordLetters,
                sentence,
                fullComposedText,
                isManualEdit,
                setIsManualEdit,
                onManualTextChange: handleManualTextChange,
                onAddSpace: handleCommitSpace,
                onBackspace: handleBackspace,
                onClearWord: handleClearWord,
                onClearSentence: handleClearSentence,
                onUndo: handleUndo,
                undoCount: undoStack.length,
                onInsertPunctuation: handleInsertPunctuation,
                onCopy: () => handleCopyText(),
                onDownload: handleDownloadTxt,
                onSaveSession: () => handleSaveSession(),
                ttsStatus,
                onSpeak: () => handleSpeak(),
                onPauseResume: () => ttsAdapter.togglePauseResume(setTtsStatus),
                onStopSpeech: handleStopSpeech,
                settings,
                setSettings,
                voices,
                hostVoices,
                selectedVoiceURI,
                setSelectedVoiceURI,
                onAcceptCandidate: (candidate) => {
                  appendConfirmedToken(
                    candidate,
                    recognitionMode === 'word' ? 'Gestures' : recognitionMode === 'numbers' ? 'Numbers' : 'Alphabet',
                    latestPrediction?.confidence ? Math.round(latestPrediction.confidence * 100) : null
                  );
                },
              }}
              onResetRecognition={() => {
                socketRef.current?.reset();
                setLatestPrediction(null);
                addToast('Motion & stabilization buffers reset.', 'info');
              }}
              onOpenQuickRef={() => setQuickRefOpen(true)}
              onAppendExternalText={(txt, mode) => {
                pushUndo();
                setSentence((prev) => [prev, txt].filter(Boolean).join(' '));
                navigateTo('translate');
                addToast(`Added ${mode} analysis text to Sentence Builder.`, 'success');
              }}
              addToast={addToast}
            />
          )}

          {activePage === 'alphabet' && (
            <AlphabetScreen
              theme={activeTheme}
              accent={accent}
              padCard={padCard}
              capabilities={capabilities}
              mastered={masteredAlphabets}
              onToggleMastered={(l) =>
                setMasteredAlphabets((prev) => (prev.includes(l) ? prev.filter((x) => x !== l) : [...prev, l]))
              }
              onPractice={(l) => openPracticeWith('alphabet', l)}
            />
          )}

          {activePage === 'numbers' && (
            <NumbersScreen
              theme={activeTheme}
              accent={accent}
              padCard={padCard}
              capabilities={capabilities}
              mastered={masteredNumbers}
              onToggleMastered={(n) =>
                setMasteredNumbers((prev) => (prev.includes(n) ? prev.filter((x) => x !== n) : [...prev, n]))
              }
              onPractice={(n) => openPracticeWith('numbers', n)}
            />
          )}

          {activePage === 'gestures' && (
            <GestureLibraryScreen
              theme={activeTheme}
              accent={accent}
              padCard={padCard}
              capabilities={capabilities}
              onPractice={(w) => openPracticeWith('word', w)}
            />
          )}

          {activePage === 'practice' && (
            <PracticeScreen
              theme={activeTheme}
              accent={accent}
              padCard={padCard}
              capabilities={capabilities}
              target={practiceTarget}
              setTarget={setPracticeTarget}
              launchMode={practiceLaunchMode}
              backendUrl={settings.backendUrl}
              cameraProps={{
                videoRef,
                cameraState,
                cameraSource: settings.cameraSource,
                socketStatus,
                hostPreviewUrl,
                errorMessage: cameraErrorMsg,
                mirrorCamera: settings.mirrorCamera,
                showLandmarks: settings.showLandmarks,
                showLinks: settings.showHandBodyLinks,
                landmarkSubRef,
                subscribeLandmarks,
                pipelineMetrics,
                onStart: () => startCamera(),
                onStop: stopCamera,
                onToggleSource: handleSwitchCameraSource,
                onToggleLandmarks: () => setSettings((s) => ({ ...s, showLandmarks: !s.showLandmarks })),
                onToggleMirror: () => setSettings((s) => ({ ...s, mirrorCamera: !s.mirrorCamera })),
                onFlipBrowserCamera: handleFlipBrowserCamera,
              }}
              onSyncBackendMode={setRecognitionMode}
              latestPrediction={latestPrediction}
              recognitionState={recognitionState}
              onSpeak={(txt) => handleSpeak(txt)}
              onSaveAttemptHistory={(txt, mode) => handleSaveSession(txt, mode)}
              addToast={addToast}
            />
          )}

          {activePage === 'history' && (
            <HistoryScreen
              theme={activeTheme}
              accent={accent}
              padCard={padCard}
              sessions={sessions}
              onDeleteSession={handleDeleteSession}
              onClearAll={handleClearAllSessions}
              onSpeakText={(txt) => handleSpeak(txt)}
              onCopyText={(txt) => handleCopyText(txt)}
            />
          )}

          {activePage === 'settings' && (
            <SettingsScreen
              theme={activeTheme}
              accent={accent}
              padCard={padCard}
              themeId={themeId}
              setThemeId={setThemeId}
              accentId={accentId}
              setAccentId={setAccentId}
              settings={settings}
              setSettings={setSettings}
              capabilities={capabilities}
              tauriBackend={tauriBackend}
              onRestartTauriBackend={handleRestartTauriBackend}
              onBackendChanged={loadBackendData}
              canInstallPwa={Boolean(deferredInstallPrompt)}
              onInstallPwa={async () => {
                if (!deferredInstallPrompt) return;
                await deferredInstallPrompt.prompt();
                setDeferredInstallPrompt(null);
              }}
              addToast={addToast}
            />
          )}

          {activePage === 'help' && <HelpScreen theme={activeTheme} accent={accent} padCard={padCard} />}
          </div>
        </main>

        {/* Mobile Bottom Navigation Bar (44px+ accessible touch targets, safe area) */}
        <nav
          aria-label="Mobile navigation"
          className={`fixed bottom-0 inset-x-0 z-30 lg:hidden border-t ${activeTheme.bgSidebar} px-2 py-1.5 pb-safe grid grid-cols-5 gap-1`}
        >
          {mobileNavItems.map((item) => {
            const active = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => navigateTo(item.id)}
                className={`min-h-[44px] flex flex-col items-center justify-center gap-0.5 rounded-xl text-[10px] font-medium hs-press ${
                  active ? accentText : activeTheme.textMuted
                }`}
              >
                {item.icon}
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      {/* FULLSCREEN CAMERA MODAL — full-bleed responsive edge-to-edge on Desktop, Android & Web */}
      {isCameraFullscreen && (
        <div
          role="dialog"
          aria-label="Fullscreen Camera Studio"
          className={`fixed inset-0 z-50 h-dvh-full w-full ${activeTheme.bgPage} pt-safe pb-safe px-2.5 sm:px-5 flex flex-col overflow-hidden hs-pop`}
        >
          <div className="flex-1 min-h-0 w-full flex flex-col gap-2.5 py-2 sm:py-3">
          <div className="flex items-center justify-between gap-2 min-h-[40px] shrink-0">
            <div className="flex items-center gap-2 min-w-0">
              <span
                className={`w-2.5 h-2.5 rounded-full shrink-0 ${
                  cameraState === 'connected' ? 'bg-emerald-500 hs-live-dot' : 'bg-zinc-500'
                }`}
              />
              <span className="text-xs sm:text-sm font-semibold truncate">
                HandSign Studio · {recognitionMode.toUpperCase()}
              </span>
              <ConfidenceBadge
                state={cameraState === 'connected' ? recognitionState : 'DISCONNECTED'}
                themeMode={activeTheme.mode}
                compact
              />
            </div>
            <div className="flex items-center gap-1.5 shrink-0">
              <button
                type="button"
                onClick={() => handleSpeak()}
                className={`min-h-[36px] inline-flex items-center gap-1.5 px-2.5 sm:px-3 py-1.5 rounded-lg text-xs font-semibold ${accent.solid}`}
              >
                <Volume2 className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">Speak Sentence</span>
                <span className="sm:hidden">Speak</span>
              </button>
              {detectPlatform() !== 'capacitor' && (
                <button
                  type="button"
                  onClick={() => void toggleNativeWindowFullscreen()}
                  className={`min-h-[36px] inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs ${activeTheme.btnSecondary}`}
                  title={nativeWindowFullscreen ? 'Restore window size' : 'Expand OS window fullscreen'}
                  aria-label="Toggle OS fullscreen"
                >
                  {nativeWindowFullscreen ? (
                    <Minimize2 className="w-3.5 h-3.5" />
                  ) : (
                    <Maximize2 className="w-3.5 h-3.5" />
                  )}
                  <span className="hidden md:inline">
                    {nativeWindowFullscreen ? 'Restore' : 'OS Full'}
                  </span>
                </button>
              )}
              <button
                type="button"
                onClick={closeCameraFullscreen}
                className={`min-h-[36px] inline-flex items-center gap-1.5 px-2.5 sm:px-3 py-1.5 rounded-lg border text-xs ${activeTheme.btnSecondary}`}
              >
                <Minimize2 className="w-3.5 h-3.5" />
                <span>Exit</span>
              </button>
            </div>
          </div>

          <div className="flex-1 min-h-0 w-full flex flex-col">
            <CameraViewfinder
              theme={activeTheme}
              accent={accent}
              videoRef={fullscreenVideoRef}
              cameraState={cameraState}
              cameraSource={settings.cameraSource}
              socketStatus={socketStatus}
              hostPreviewUrl={hostPreviewUrl}
              errorMessage={cameraErrorMsg}
              mirrorCamera={settings.mirrorCamera}
              showLandmarks={settings.showLandmarks}
              showLinks={settings.showHandBodyLinks}
              latestPrediction={latestPrediction}
              pipelineMetrics={pipelineMetrics}
              landmarkSubRef={landmarkSubRef}
              subscribeLandmarks={subscribeLandmarks}
              recognitionState={recognitionState}
              onStart={() => startCamera()}
              onStop={stopCamera}
              onToggleSource={handleSwitchCameraSource}
              onToggleLandmarks={() => setSettings((s) => ({ ...s, showLandmarks: !s.showLandmarks }))}
              onToggleMirror={() => setSettings((s) => ({ ...s, mirrorCamera: !s.mirrorCamera }))}
              onFlipBrowserCamera={handleFlipBrowserCamera}
              aspectRatio={settings.aspectRatio || 'auto'}
              onChangeAspectRatio={(aspectRatio) => setSettings((s) => ({ ...s, aspectRatio }))}
              compactToolbar
              fillContainer
            />
          </div>

          <div className={`shrink-0 rounded-2xl border ${activeTheme.bgCard} px-3.5 py-2.5 sm:px-5 sm:py-3 flex flex-wrap items-center justify-between gap-3`}>
            <div className="flex items-center gap-3 min-w-0">
              <div
                data-testid="fullscreen-sign-readout"
                className={`text-3xl sm:text-5xl font-bold tracking-tight truncate max-w-[55vw] sm:max-w-[320px] ${
                  cameraState === 'connected' && recognitionState === 'CONFIRMED'
                    ? 'text-emerald-400'
                    : cameraState === 'connected' &&
                      (latestPrediction?.lifecycle_state === 'SIGNING' ||
                        latestPrediction?.lifecycle_state === 'CANDIDATE' ||
                        latestPrediction?.lifecycle_state === 'FINALIZING')
                    ? 'text-zinc-400'
                    : ''
                }`}
              >
                {cameraState === 'connected' &&
                recognitionState !== 'NO_HAND' &&
                recognitionState !== 'UNKNOWN'
                  ? latestPrediction?.label || latestPrediction?.candidate || '—'
                  : recognitionState === 'UNKNOWN'
                  ? 'UNKNOWN'
                  : '—'}
              </div>
              <div className={`text-xs font-mono ${activeTheme.textMuted}`}>
                <div>
                  {latestPrediction?.confidence != null
                    ? `${Math.round(latestPrediction.confidence * 100)}% score`
                    : 'Waiting for clear sign'}
                </div>
                {latestPrediction?.lifecycle_state && (
                  <div className="text-[10px] uppercase">
                    {latestPrediction.lifecycle_state}
                  </div>
                )}
              </div>
            </div>

            <div className="min-w-0 flex-1 flex flex-col sm:items-end gap-1">
              <div className="text-sm sm:text-base font-medium truncate max-w-full">
                Sentence:{' '}
                {fullComposedText || (
                  <span className={activeTheme.textMuted}>Waiting for confirmed signs...</span>
                )}
              </div>
              <div className={`font-mono text-[11px] flex items-center gap-2.5 ${activeTheme.textMuted}`}>
                {cameraState === 'connected' && pipelineMetrics.processedFps > 0 && (
                  <span>
                    {pipelineMetrics.processedFps} FPS
                    {pipelineMetrics.avgBackendMs != null
                      ? ` (${Math.round(pipelineMetrics.avgBackendMs)} ms)`
                      : ''}
                  </span>
                )}
                <button
                  type="button"
                  onClick={handleCommitSpace}
                  className={`px-2 py-0.5 rounded border text-[10px] ${activeTheme.btnSecondary}`}
                >
                  Space
                </button>
                <button
                  type="button"
                  onClick={handleBackspace}
                  className={`px-2 py-0.5 rounded border text-[10px] ${activeTheme.btnSecondary}`}
                >
                  Backspace
                </button>
              </div>
            </div>
          </div>
          </div>
        </div>
      )}

      {/* QUICK SIGN REFERENCE DRAWER */}
      {quickRefOpen && (
        <div className="fixed inset-0 z-50 bg-black/50 flex justify-end hs-backdrop" onClick={() => setQuickRefOpen(false)}>
          <div
            className={`w-full max-w-sm h-full border-l p-4 overflow-y-auto space-y-4 ${activeTheme.bgCard} hs-drawer-right`}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold">Quick Sign Lookup</h2>
              <button type="button" onClick={() => setQuickRefOpen(false)} className="p-1 rounded-md opacity-75 hover:opacity-100">
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="space-y-2">
              <div className={`text-[10px] font-mono uppercase ${activeTheme.textMuted}`}>Live Word Vocabulary</div>
              <div className="flex flex-wrap gap-1.5">
                {(capabilities?.supported.words || WORD_GESTURE_CATALOG.map((w) => w.name)).map((w) => (
                  <button
                    key={w}
                    type="button"
                    onClick={() => openPracticeWith('word', w)}
                    className={`px-2.5 py-1 rounded-lg border text-xs ${activeTheme.btnSecondary}`}
                  >
                    {w}
                  </button>
                ))}
              </div>
            </div>
            <div className="space-y-2">
              <div className={`text-[10px] font-mono uppercase ${activeTheme.textMuted}`}>Alphabets</div>
              <div className="grid grid-cols-6 gap-1.5">
                {ALPHABET_DATA.map((a) => (
                  <button
                    key={a.letter}
                    type="button"
                    onClick={() => openPracticeWith('alphabet', a.letter)}
                    className={`py-1.5 rounded-md border text-xs font-mono ${activeTheme.btnSecondary}`}
                  >
                    {a.letter}
                  </button>
                ))}
              </div>
            </div>
            <div className="space-y-2">
              <div className={`text-[10px] font-mono uppercase ${activeTheme.textMuted}`}>Numbers</div>
              <div className="grid grid-cols-5 gap-1.5">
                {NUMBERS_DATA.map((n) => (
                  <button
                    key={n.num}
                    type="button"
                    onClick={() => openPracticeWith('numbers', n.num)}
                    className={`py-1.5 rounded-md border text-xs font-mono ${activeTheme.btnSecondary}`}
                  >
                    {n.num}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* COMMAND PALETTE (CTRL+K) */}
      {commandPaletteOpen && (
        <div
          className="fixed inset-0 z-50 bg-black/60 backdrop-blur-xs flex items-start justify-center pt-16 p-4 hs-backdrop"
          onClick={() => setCommandPaletteOpen(false)}
        >
          <div className={`w-full max-w-lg rounded-2xl border shadow-2xl overflow-hidden ${activeTheme.bgCard} hs-pop`} onClick={(e) => e.stopPropagation()}>
            <div className={`px-4 py-3 border-b ${activeTheme.borderHairline} flex items-center gap-2.5`}>
              <Command className="w-4 h-4 opacity-60" />
              <input
                type="text"
                autoFocus
                value={commandQuery}
                onChange={(e) => setCommandQuery(e.target.value)}
                placeholder="Search pages, signs, or actions..."
                className="flex-1 bg-transparent text-xs focus:outline-none"
              />
            </div>
            <div className="max-h-72 overflow-y-auto p-2 space-y-1">
              {[
                { label: cameraState === 'connected' ? 'Stop Camera' : 'Start Camera', tag: 'Camera', run: () => (cameraState === 'connected' ? stopCamera() : startCamera()) },
                { label: 'Speak Current Sentence', tag: 'Speech', run: () => handleSpeak() },
                { label: 'Open Live Translate Studio', tag: 'Page', run: () => navigateTo('translate') },
                { label: 'Open Image & Video Analyzer', tag: 'Media', run: () => { setPracticeLaunchMode('media'); navigateTo('practice'); } },
                { label: 'Open Connection & Wi-Fi Setup', tag: 'Settings', run: () => navigateTo('settings') },
                ...ALPHABET_DATA.map((a) => ({ label: `Practice Letter ${a.letter}`, tag: 'A–Z', run: () => openPracticeWith('alphabet', a.letter) })),
                ...(capabilities?.supported.words || []).map((w) => ({ label: `Practice Word: ${w}`, tag: 'Word', run: () => openPracticeWith('word', w) })),
              ]
                .filter((cmd) => cmd.label.toLowerCase().includes(commandQuery.toLowerCase()) || cmd.tag.toLowerCase().includes(commandQuery.toLowerCase()))
                .slice(0, 10)
                .map((cmd, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => { setCommandPaletteOpen(false); cmd.run(); }}
                    className={`w-full flex items-center justify-between px-3 py-2 rounded-lg text-xs text-left ${activeTheme.hoverRow}`}
                  >
                    <span>{cmd.label}</span>
                    <span className={`text-[10px] font-mono px-2 py-0.5 rounded border ${activeTheme.bgInset}`}>{cmd.tag}</span>
                  </button>
                ))}
            </div>
          </div>
        </div>
      )}

      {/* SHORTCUTS MODAL */}
      {shortcutsModalOpen && (
        <div className="fixed inset-0 z-50 bg-black/60 backdrop-blur-xs flex items-center justify-center p-4 hs-backdrop" onClick={() => setShortcutsModalOpen(false)}>
          <div className={`w-full max-w-md rounded-2xl border p-5 shadow-2xl space-y-3 ${activeTheme.bgCard} hs-pop`} onClick={(e) => e.stopPropagation()}>
            <div className="flex items-center justify-between">
              <span className="text-sm font-semibold">Keyboard Shortcuts</span>
              <button type="button" onClick={() => setShortcutsModalOpen(false)}><X className="w-4 h-4" /></button>
            </div>
            <div className={`divide-y ${activeTheme.divideHairline} border rounded-xl ${activeTheme.borderHairline} text-xs`}>
              {[
                { key: 'Ctrl + K', desc: 'Command & sign jump menu' },
                { key: 'F', desc: 'Toggle fullscreen camera studio' },
                { key: 'Space', desc: 'Start / Stop camera in Studio' },
                { key: 'Ctrl + Z', desc: 'Undo sentence change' },
                { key: 'Esc', desc: 'Close overlays & fullscreen' },
              ].map((s) => (
                <div key={s.key} className="flex items-center justify-between px-3 py-2">
                  <span>{s.desc}</span>
                  <kbd className={`px-2 py-0.5 rounded font-mono text-[10px] border ${activeTheme.bgInset}`}>{s.key}</kbd>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* TOAST STACK */}
      <div
        aria-live="polite"
        className="fixed bottom-16 lg:bottom-4 left-4 sm:left-auto right-4 z-[70] space-y-2 max-w-xs w-auto sm:w-full pointer-events-none"
      >
        {toasts.map((t) => (
          <div
            key={t.id}
            className={`pointer-events-auto rounded-xl border px-3.5 py-2.5 shadow-xl text-xs flex items-center gap-2.5 hs-toast-in ${activeTheme.bgCard}`}
          >
            {t.type === 'success' ? (
              <CheckCircle2 className="w-4 h-4 text-emerald-500 shrink-0" />
            ) : t.type === 'warning' || t.type === 'error' ? (
              <AlertTriangle className="w-4 h-4 text-amber-500 shrink-0" />
            ) : (
              <Info className="w-4 h-4 shrink-0" style={{ color: accent.hexPrimary }} />
            )}
            <span className="leading-snug">{t.message}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function App() {
  return (
    <StudioErrorBoundary>
      <HandSignStudioApp />
    </StudioErrorBoundary>
  );
}
