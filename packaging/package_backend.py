"""Build a reproducible standalone Windows PyInstaller sidecar for HandSign."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
ENTRY_SCRIPT = REPO_ROOT / "api" / "__main__.py"
ASSETS_DIR = REPO_ROOT / "model" / "assets"
TRAINED_DIR = REPO_ROOT / "model" / "trained"

REQUIRED_ASSETS = (
    "hand_landmarker.task",
    "face_landmarker.task",
    "pose_landmarker_lite.task",
    "README.md",
)

# Runtime-only model bundles (excludes evaluation.json, old online baselines, and training caches).
RUNTIME_MODEL_DIRS = (
    "static_alphabet_v3",
    "static_alphabet_v2",
    "static_alphabet_v1",
    "dynamic_jz_v3",
    "dynamic_jz_v2",
    "dynamic_jz_v1",
    "static_numbers_v1",
    "static_signs",
    "word_signs_body_v8",
    "word_signs_body_v7",
    "word_signs_body_v6",
    "word_signs_body_v5",
    "word_signs_body_v3",
    "word_signs_body_v2",
)

EXCLUDED_MODULES = (
    "PySide6",
    "shiboken6",
    "PyQt5",
    "PyQt6",
    "tkinter",
    "_tkinter",
    "sklearn",
    "scikit-learn",
    "scipy",
    "pandas",
    "pyarrow",
    "matplotlib.backends.backend_qtagg",
    "matplotlib.backends.backend_qt5agg",
    "matplotlib.backends.backend_qt",
    "matplotlib.backends.qt_compat",
    "matplotlib.backends.backend_tkagg",
    "matplotlib.backends.backend_wxagg",
    "matplotlib.backends.backend_gtk3agg",
    "matplotlib.backends.backend_gtk4agg",
    "streamlit",
    "altair",
    "pydeck",
    "pytest",
    "IPython",
    "jupyter",
    "mediapipe.tasks.python.test",
)

HIDDEN_IMPORTS = (
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.protocols.websockets.websockets_impl",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "websockets",
    "websockets.legacy",
    "websockets.asyncio",
    "python_multipart",
    "multipart",
    "av",
)


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


def build_sidecar(
    *,
    python_exe: Path,
    build_root: Path,
    tauri_resources_dir: Path | None,
) -> Path:
    if not ENTRY_SCRIPT.is_file():
        raise FileNotFoundError(f"Missing headless entrypoint: {ENTRY_SCRIPT}")

    data_mappings: list[tuple[Path, str]] = []
    for asset_name in REQUIRED_ASSETS:
        src = ASSETS_DIR / asset_name
        if not src.is_file():
            raise FileNotFoundError(f"Missing required MediaPipe asset: {src}")
        data_mappings.append((src, "model/assets"))

    for model_name in RUNTIME_MODEL_DIRS:
        mdir = TRAINED_DIR / model_name
        model_json = mdir / "model.json"
        if not model_json.is_file():
            if model_name in ("static_alphabet_v2", "dynamic_jz_v1", "static_numbers_v1", "word_signs_body_v3"):
                raise FileNotFoundError(f"Missing required trained runtime model: {model_json}")
            continue
        data_mappings.append((model_json, f"model/trained/{model_name}"))
        meta_json = mdir / "metadata.json"
        if meta_json.is_file():
            data_mappings.append((meta_json, f"model/trained/{model_name}"))

    dist_dir = build_root / "sidecar"
    work_dir = build_root / "pyinstaller"
    packaged_dir = dist_dir / "handsign-backend"
    # Clear prior staging directories explicitly so PyInstaller COLLECT cannot leave stale bundles behind.
    if packaged_dir.exists():
        shutil.rmtree(packaged_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    dist_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    sep = ";" if os.name == "nt" else ":"
    cmd = [
        str(python_exe),
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--console",
        "--name",
        "handsign-backend",
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(work_dir),
        "--specpath",
        str(work_dir),
        "--paths",
        str(REPO_ROOT),
        "--collect-all",
        "mediapipe",
        "--collect-binaries",
        "cv2",
        "--collect-binaries",
        "av",
        "--collect-submodules",
        "av",
    ]
    for hidden in HIDDEN_IMPORTS:
        cmd.extend(["--hidden-import", hidden])
    for excluded in EXCLUDED_MODULES:
        cmd.extend(["--exclude-module", excluded])
    for src_path, dest_rel in data_mappings:
        cmd.extend(["--add-data", f"{src_path}{sep}{dest_rel}"])
    cmd.append(str(ENTRY_SCRIPT))

    t0 = time.perf_counter()
    print(f"Packaging HandSign headless backend with {python_exe}...", flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"PyInstaller exited with status {proc.returncode}")

    packaged_dir = dist_dir / "handsign-backend"
    exe_path = packaged_dir / ("handsign-backend.exe" if os.name == "nt" else "handsign-backend")
    if not exe_path.is_file():
        raise FileNotFoundError(f"Expected packaged executable was not produced: {exe_path}")

    if tauri_resources_dir is not None:
        target_dir = tauri_resources_dir / "backend"
        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(packaged_dir, target_dir)
        for model_name in RUNTIME_MODEL_DIRS:
            src_json = TRAINED_DIR / model_name / "model.json"
            dst_json = target_dir / "_internal" / "model" / "trained" / model_name / "model.json"
            if src_json.is_file() and not dst_json.is_file():
                raise RuntimeError(f"Packaged Tauri backend is missing expected model: {dst_json}")
        print(f"Synced packaged backend to Tauri resources: {target_dir}", flush=True)

    elapsed = time.perf_counter() - t0
    size_mb = _dir_size_bytes(packaged_dir) / (1024 * 1024)
    print(f"Packaged backend ready at {exe_path} ({size_mb:.1f} MiB total bundle) in {elapsed:.1f}s.", flush=True)
    return exe_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Package the HandSign Python backend sidecar.")
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
        help="Python interpreter containing requirements-server.txt + PyInstaller.",
    )
    parser.add_argument(
        "--build-root",
        type=Path,
        default=REPO_ROOT / "build",
        help="Output staging root for PyInstaller work and sidecar bundle.",
    )
    parser.add_argument(
        "--tauri-resources",
        type=Path,
        default=REPO_ROOT / "frontend" / "src-tauri" / "resources",
        help="Destination Tauri resources directory (pass --no-sync to skip copying).",
    )
    parser.add_argument("--no-sync", action="store_true", help="Do not copy output into frontend/src-tauri/resources.")
    args = parser.parse_args(argv)

    build_sidecar(
        python_exe=args.python,
        build_root=args.build_root,
        tauri_resources_dir=None if args.no_sync else args.tauri_resources,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
