# HandSign

[![HandSign CI](https://github.com/morevighnesh34/HandSign/actions/workflows/ci.yml/badge.svg)](https://github.com/morevighnesh34/HandSign/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![React 19](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=111111)](frontend/package.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Real-time Indian Sign Language (ISL) recognition and communication studio for web, Windows desktop, and Android.**

HandSign pairs a shared React + TypeScript studio (`frontend/`) with a Python recognition engine. It recognizes static alphabet letters, numbers, dynamic **J/Z**, and body-aware word signs; builds sentences; and speaks them with browser, Android, or host operating-system TTS. The same interface runs as a **Web/PWA**, a **Tauri 2 Windows desktop app**, an **Android Capacitor companion**, and a legacy **PySide6 desktop app**.

## Highlights

- **Live Translate:** stream webcam frames over WebSocket, inspect landmarks and confidence, confirm signs, build a sentence, and speak it.
- **Multiple vocabularies:** static alphabet A–Z, digits 0–9, motion-based J/Z, and hands + face + upper-body word recognition.
- **Honest confidence states:** `CONFIRMED`, `TENTATIVE`, `UNCERTAIN`, and `UNKNOWN` prevent weak or ambiguous poses from being forced into a sentence.
- **Media analysis:** analyze uploaded images and recorded videos, including timestamped events and uncertainty intervals.
- **Cross-platform UI:** shared responsive studio UI with a PWA manifest, Capacitor Android shell, and Tauri 2 desktop shell.
- **Local-first architecture:** the Python server binds to loopback by default, and raw datasets, participant landmarks, trained word/dynamic models, logs, and build outputs stay untracked.

## Quick Start (Windows 11)

### Prerequisites

- 64-bit Python **3.12**
- Node.js **24+** and npm for the React studio and native shells
- A webcam for live recognition
- Optional: Android Studio/SDK 36, JDK 17–23, Rust/Cargo, WebView2, NSIS, and Visual Studio C++ build tools for native builds

### 1. Create the Python environment

From the project root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements-server.txt` is a lighter headless inference profile for packaging or server-only deployments.

### 2. Download the required MediaPipe hand model

```powershell
Invoke-WebRequest `
  -Uri 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' `
  -OutFile .\model\assets\hand_landmarker.task
Get-FileHash .\model\assets\hand_landmarker.task -Algorithm SHA256
```

The verified SHA-256 is `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`. Optional face and pose models for body-aware Word Mode are documented in [`model/assets/README.md`](model/assets/README.md).

### 3. Launch HandSign Studio

```powershell
.\.venv\Scripts\python.exe -B .\main.py --web
```

Open <http://127.0.0.1:8000>. The server serves the built frontend from `frontend/dist/`; if that directory is missing, build it with `cd frontend; npm ci; npm run build` first.

## Run Modes

| Command | Purpose |
| --- | --- |
| `python -B .\main.py --web` | Web/PWA studio on `127.0.0.1:8000` |
| `python -B .\main.py --web --host 0.0.0.0 --port 8000` | LAN mode for a phone on the same Wi-Fi network |
| `python -B .\main.py --live-recognition` | Legacy PySide6 Live Recognition window |
| `python -B .\main.py --recorded-video` | Legacy PySide6 Recorded Video Analysis window |
| `python -B .\main.py` | Hand-tracking preview only |
| `python -B .\main.py --help` | Full CLI reference |

### Mobile Wi-Fi and camera notes

- Keep the laptop and phone on the same private Wi-Fi network. Do not expose `--host 0.0.0.0` to the public internet.
- In a mobile browser, `127.0.0.1` refers to the phone. Enter the laptop's LAN IP under **Settings → Connection**.
- Mobile browsers require HTTPS or localhost for direct browser camera access. Either use **Settings → Camera → Camera Source → Host PC OpenCV Webcam**, or start `--web` with `--ssl-certfile` and `--ssl-keyfile`.
- The Android Capacitor app uses `https://localhost` inside its WebView and streams frames to the LAN backend over WebSocket.
- On Windows, allow `python.exe` on Private networks or open TCP `8000` for Private profiles when prompted.

## Recognition Models

HandSign resolves models from `model/trained/` and reports missing artifacts in the UI rather than pretending they are available.

| Mode | Preferred artifact | Fallback / notes |
| --- | --- | --- |
| Static alphabet A–Z | `static_alphabet_v3` | Falls back to `static_alphabet_v2`, then `static_alphabet_v1`; all three are tracked in Git |
| Digits 0–9 | `static_numbers_v1` | Falls back to digits 1–5 from `static_signs` when the 0–9 model is absent |
| Dynamic J/Z | `dynamic_jz_v3`, then `v2`, `v1` | Requires a locally trained motion model |
| Word Mode | Highest available `word_signs_body_v8` … `v1` | Body-aware models are local training artifacts and are intentionally not committed |
| Confidence layer | `CONFIRMED` / `TENTATIVE` / `UNCERTAIN` / `UNKNOWN` | Scores are uncalibrated model outputs and should not be treated as clinical or legal certainty |

Tracked static artifacts are checksum-verified. Git attributes preserve exact model bytes so checksums remain stable across Windows/Linux checkouts. Raw datasets, participant-derived landmarks, dynamic/word model artifacts, and optional face/pose bundles are excluded by `.gitignore`.

## Frontend Development

The React studio lives in `frontend/` and uses Vite, TypeScript, React 19, Tailwind CSS 4, and Vitest.

```powershell
cd frontend
npm ci
npm run dev       # hot-reload UI on http://localhost:5173, proxied to :8000
npm run build     # writes frontend/dist/ for single-port --web serving
npm test          # Vitest suite
```

## Android Companion (Capacitor)

The Android shell in `frontend/android/` connects to the Python backend over your private LAN. It requires Android SDK Platform/Build-Tools 36+ and JDK 17–23.

```powershell
cd frontend
npm ci
npm run cap:sync

$env:ANDROID_HOME = "$env:LOCALAPPDATA\Android\Sdk"
$env:ANDROID_SDK_ROOT = $env:ANDROID_HOME
cd android
.\gradlew.bat assembleDebug
```

Install the APK with `adb install -r app\build\outputs\apk\debug\app-debug.apk`. Development LAN traffic uses cleartext HTTP/WS via `frontend/android/app/src/main/res/xml/network_security_config.xml`; use HTTPS/WSS before any remote deployment.

## Windows Desktop (Tauri 2)

The Tauri shell in `frontend/src-tauri/` launches a bundled Python sidecar on an OS-assigned loopback port, waits for `/api/health`, and injects the backend URL into the React UI.

```powershell
# 1. Package the Python sidecar
.\.venv\Scripts\python.exe .\packaging\package_backend.py

# 2. Run in development (uses the local .venv backend)
cd frontend
npm ci
npm run tauri:dev

# 3. Build the Windows installer
npm run tauri:build
```

Prerequisites include Node.js 24+, Rust/Cargo, Microsoft Edge WebView2 Runtime, NSIS, and Visual Studio 2022 Desktop development with C++ and the Windows SDK (or a compatible LLVM/xwin toolchain). The installer is written to `frontend/src-tauri/target/release/bundle/nsis/`.

## Training and Dataset Tools

The repository includes tooling for public-video word datasets, dynamic J/Z templates, and static webcam collection. Review the provenance, consent, and split notes in [`dataset/README.md`](dataset/README.md), [`SIGNER_DATA_COLLECTION_PROTOCOL.md`](SIGNER_DATA_COLLECTION_PROTOCOL.md), and [`reports/word_dataset_findings.md`](reports/word_dataset_findings.md) before collecting or publishing data.

```powershell
$python = '.\.venv\Scripts\python.exe'

# Public word dataset: import, review boundaries, then train a candidate
& $python -B -m dataset import-words --download
& $python -B -m dataset review-online-words
& $python -B -m recognition train-words `
  --dataset .\dataset\processed\words_online_v1 `
  --output .\model\trained\word_signs_reviewed_v1

# Dynamic J/Z and static alphabet model training
& $python -B -m recognition train-dynamic --public --v3
& $python -B -m recognition train-alphabet --v3

# Collect static webcam examples and prepare features
& $python -B -m dataset capture-static --signer P01 --session S01 --consent-ref consent-p01
& $python -B -m dataset prepare-webcam --output dataset/processed/webcam_static_v1
```

Evaluation and audit reports live under [`reports/`](reports/) and [`PROJECT_STATUS.md`](PROJECT_STATUS.md). Use those reports for measured accuracy and known limitations; webcam reliability varies with lighting, camera angle, signing style, and regional ISL variation.

## Testing

```powershell
.\.venv\Scripts\python.exe -m pytest tests

cd frontend
npm test
npm run build
```

Python tests cover camera lifecycle, landmark tracking, feature extraction, recognition routing, confidence states, dataset preparation, API/WebSocket endpoints, and media analysis. Frontend tests cover the studio UI and platform adapters. GitHub Actions runs both suites on pushes and pull requests through `.github/workflows/ci.yml`; tests that require optional local trained models or participant data skip cleanly when those artifacts are absent.

## Project Layout

| Path | Responsibility |
| --- | --- |
| `main.py` | CLI entry point for `--web`, `--live-recognition`, `--recorded-video`, and preview modes |
| `api/` | Starlette/Uvicorn REST + WebSocket server, live engine, sessions, media jobs, TTS bridge |
| `recognition/` | Static, dynamic J/Z, body-aware word models, confidence states, and evaluation tools |
| `hand_tracking/` | MediaPipe hand, face, and upper-body tracking plus overlays |
| `hand_features/` | Hand geometry, two-hand relationships, and temporal movement features |
| `dataset/` | Dataset capture, import, review, preparation, and provenance utilities |
| `model/` | MediaPipe assets, training code, tracked static models, and local ignored model artifacts |
| `frontend/` | React + TypeScript studio, PWA assets, Capacitor Android shell, Tauri 2 desktop shell |
| `packaging/` | PyInstaller sidecar packaging for Tauri |
| `tests/` | Python regression, API, WebSocket, media, and dataset tests |
| `reports/` | Evaluation findings, audits, and dataset notes |

## Documentation

- [Model assets and checksums](model/assets/README.md)
- [Hybrid recognition and confidence findings](reports/hybrid_evaluation_report.json)
- [Word dataset findings and limitations](reports/word_dataset_findings.md)
- [Live alphabet diagnostics](reports/live_alphabet_debug_findings.md)
- [Project status](PROJECT_STATUS.md)
- [Dataset strategy](DATASET_STRATEGY.md)

## License

HandSign source code is released under the [MIT License](LICENSE). Third-party datasets, MediaPipe model bundles, and other external assets remain subject to their original licenses and attribution requirements; see the dataset and report documentation for provenance details.
