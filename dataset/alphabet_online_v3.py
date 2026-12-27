"""Download, deduplicate, and extract landmarks from extra public ISL alphabet datasets (v3).

Sources added on top of RealSign (CC0-1.0), Multimodal v2 (CC-BY-4.0), and ISLAN Multi-Signers (CC-BY-4.0):
- akritRihal/Indian_Sign_Language_dataset (HuggingFace, public community dataset; license unspecified on card):
  23 letters (A-G, I, K-U, W-Z) real-webcam photos across varied home backgrounds.
  `train` split feeds training ONLY (capped per letter for balance); `test` split is strictly held out
  as an independent unseen-signer real-webcam evaluation benchmark (`akrit_test.npz`).
- prathumarikeri/indian-sign-language-isl (Kaggle, same image set as vaishnaviasonawane/HF Hemg/suneetpaul):
  Balanced evenly-spaced subsample across all 26 letters (A-Z), strictly training ONLY.
- Multimodal ISL v2 (Mendeley DOI 10.17632/2tj6c7pzfk.2, CC-BY-4.0): remaining RGB images (incl. J/Z).
- ISLAN Alphabets.zip (Mendeley DOI 10.17632/rc349j45m5.1, CC-BY-4.0): verified ISL double-handed A-Z
  (except J) + single-handed C/I/L/O/U/V, strictly training ONLY (never overlapping Multi-Signers test).
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
from string import ascii_uppercase
import tempfile
import time
import zipfile

import cv2
import numpy as np
import pyarrow.parquet as pq
import requests

from config.settings import HAND_MODEL_PATH
from dataset.acquisition import PublisherFile, RemoteZip
from dataset.manifest import file_digest
from hand_features import FeatureExtractor
from hand_tracking.detector import HandDetector
from recognition.alphabet_data import HAND_COUNTS, extractor_identity, load_realsign, DEFAULT_DATASET, DEFAULT_ARCHIVE
from recognition.static_features import TWO_HAND_COLUMNS, frame_features
from utils.artifacts import staged_output

RAW_V3 = Path("dataset/raw/alphabet-online-v3")
CACHE_V3 = Path("dataset/processed/alphabet_online_v3_features")

AKRIT_TRAIN_URL = "https://huggingface.co/datasets/akritRihal/Indian_Sign_Language_dataset/resolve/main/data/train-00000-of-00001.parquet"
AKRIT_TEST_URL = "https://huggingface.co/datasets/akritRihal/Indian_Sign_Language_dataset/resolve/main/data/test-00000-of-00001.parquet"
AKRIT_LABELS = {
    10: "A", 11: "B", 12: "C", 13: "D", 14: "E", 15: "F", 16: "G", 17: "I",
    18: "K", 19: "L", 20: "M", 21: "N", 22: "O", 23: "P", 24: "Q", 25: "R",
    26: "S", 27: "T", 28: "U", 29: "W", 30: "X", 31: "Y", 32: "Z",
}

PRATHU_SLUG = "prathumarikeri/indian-sign-language-isl"
MULTIMODAL_V2_URL = "https://data.mendeley.com/public-files/datasets/2tj6c7pzfk/files/6b88e649-3fae-41e1-b0eb-b78788a00f03/file_downloaded"
MULTIMODAL_V2_SIZE = 1289793002
ISLAN_ALPHABETS_URL = "https://data.mendeley.com/public-files/datasets/rc349j45m5/files/db0df065-3190-45ed-9f1f-53bf257a41f8/file_downloaded"
ISLAN_ALPHABETS_SIZE = 1151256692
ONE_HAND_ISL = frozenset("CILOUV")


def _download_file(url: str, dest: Path, *, attempts: int = 4) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 10_000:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            with requests.get(url, stream=True, headers={"User-Agent": "HandSign/0.9"}, timeout=(25, 180)) as r:
                r.raise_for_status()
                with tmp.open("wb") as fh:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)
            tmp.replace(dest)
            return dest
        except Exception as exc:
            last_exc = exc
            tmp.unlink(missing_ok=True)
            if attempt < attempts:
                time.sleep(min(8.0, 2.0 * attempt))
    assert last_exc is not None
    raise last_exc


def _decode_bytes(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def _extract_batch(items: list[tuple[str, str, bytes]], detector_model: Path, workers: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], dict[str, int]]:
    """Run MediaPipe IMAGE-mode detection + static_features extraction in parallel shards."""
    if not items:
        return (
            np.empty((0, len(TWO_HAND_COLUMNS)), dtype=np.float32),
            np.empty(0, dtype="<U1"),
            np.empty(0, dtype=np.uint8),
            [],
            {},
        )
    cv2.setNumThreads(1)
    n = len(items)
    worker_count = max(1, min(workers, n))
    geom = np.zeros((n, len(TWO_HAND_COLUMNS)), dtype=np.float32)
    labels = np.empty(n, dtype="<U1")
    hands_arr = np.zeros(n, dtype=np.uint8)
    ok = np.zeros(n, dtype=bool)
    shas = [""] * n
    sources: list[str] = [""] * n

    def run_shard(start: int) -> None:
        ext = FeatureExtractor()
        with HandDetector(detector_model, static_images=True) as det:
            for idx in range(start, n, worker_count):
                src, lbl, payload = items[idx]
                labels[idx] = lbl
                sources[idx] = src
                shas[idx] = hashlib.sha256(payload).hexdigest()
                img = _decode_bytes(payload)
                if img is None:
                    continue
                try:
                    found = det.detect(img)
                except Exception:
                    continue
                if not found:
                    continue
                h, w = img.shape[:2]
                frame = ext.extract(found, frame_width=w, frame_height=h, timestamp_ms=0)
                try:
                    vec = frame_features(frame, HAND_COUNTS)
                except ValueError:
                    continue
                geom[idx] = vec
                hands_arr[idx] = len(found)
                ok[idx] = True
                if start == 0 and ((idx // worker_count) + 1) % 150 == 0:
                    print(f"  extracting ~{min(n, idx + worker_count)}/{n}...", flush=True)

    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        list(pool.map(run_shard, range(worker_count)))

    keep_idx = np.flatnonzero(ok)
    kept_shas = [shas[i] for i in keep_idx]
    src_counts = dict(sorted(Counter(sources[i] for i in keep_idx).items()))
    return geom[keep_idx], labels[keep_idx], hands_arr[keep_idx], kept_shas, src_counts


def _fetch_prathu_subset(per_letter: int, raw_dir: Path) -> list[tuple[str, str, bytes]]:
    out_dir = raw_dir / "prathumarikeri"
    manifest = out_dir / "manifest.json"
    if manifest.is_file():
        rows = json.loads(manifest.read_text(encoding="utf-8"))
        if len(rows) >= per_letter * 20:
            return [("prathumarikeri", r["label"], Path(r["path"]).read_bytes()) for r in rows if Path(r["path"]).is_file()]

    zip_path = raw_dir / "prathumarikeri.zip"
    if not (zip_path.is_file() and zip_path.stat().st_size > 200_000_000):
        rk = requests.get(
            f"https://www.kaggle.com/api/v1/datasets/download/{PRATHU_SLUG}",
            headers={"User-Agent": "HandSign/0.9"}, allow_redirects=False, timeout=25,
        )
        rk.raise_for_status()
        print("Downloading prathumarikeri ZIP (~281 MB) once for fast local extraction...", flush=True)
        _download_file(rk.headers["Location"], zip_path)

    zf = zipfile.ZipFile(zip_path)
    by_l: dict[str, list[zipfile.ZipInfo]] = {}
    for m in zf.infolist():
        if m.is_dir() or not m.filename.startswith("Indian/") or not m.filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        parts = m.filename[len("Indian/"):].split("/")
        if len(parts) == 2 and len(parts[0]) == 1 and parts[0].isalpha():
            by_l.setdefault(parts[0].upper(), []).append(m)

    chosen: list[tuple[str, zipfile.ZipInfo]] = []
    for ch in ascii_uppercase:
        ms = sorted(by_l.get(ch, []), key=lambda x: x.filename)
        if not ms:
            continue
        take = min(per_letter, len(ms))
        picks = [ms[min(len(ms) - 1, (2 * i + 1) * len(ms) // (2 * take))] for i in range(take)]
        for p in picks:
            chosen.append((ch, p))

    print(f"Extracting {len(chosen)} balanced prathumarikeri A-Z frames from local ZIP...", flush=True)
    rows = []
    out_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for ch, info in chosen:
        dst = out_dir / ch / Path(info.filename).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        data = zf.read(info)
        if not (dst.is_file() and dst.stat().st_size == len(data)):
            dst.write_bytes(data)
        rows.append({"label": ch, "member": info.filename, "path": str(dst)})
        items.append(("prathumarikeri", ch, data))
    zf.close()
    manifest.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return items


def _parallel_remote_zip_read(url: str, name: str, size: int, jobs: list[tuple[str, Path, zipfile.ZipInfo]], *, max_workers: int = 8) -> list[tuple[str, str, bytes]]:
    import threading

    tls = threading.local()
    pfile = PublisherFile(name, url, size, "")

    def fetch_one(job: tuple[str, str, Path, zipfile.ZipInfo]) -> tuple[str, str, bytes]:
        src, ch, dst, info = job
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_file() and dst.stat().st_size > 100:
            return (src, ch, dst.read_bytes())
        rz = getattr(tls, "zf", None)
        if rz is None:
            rz = zipfile.ZipFile(RemoteZip(pfile))
            tls.zf = rz
        data = rz.read(info)
        dst.write_bytes(data)
        return (src, ch, data)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(fetch_one, jobs))


def _fetch_multimodal_remaining(raw_dir: Path) -> list[tuple[str, str, bytes]]:
    out_dir = raw_dir / "multimodal_v2_extra"
    existing_dir = Path("dataset/raw/online/multimodal_isl/multimodal/v2/Dataset/English/RGB")
    existing_names = {
        (ch, f.name)
        for ch in ascii_uppercase
        if (existing_dir / ch).is_dir()
        for f in (existing_dir / ch).glob("*.jpg")
    }
    zf = zipfile.ZipFile(RemoteZip(PublisherFile("Dataset.zip", MULTIMODAL_V2_URL, MULTIMODAL_V2_SIZE, "")))
    jobs = []
    for m in zf.infolist():
        if m.is_dir() or "/English/RGB/" not in m.filename or not m.filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        rel = m.filename.split("/English/RGB/", 1)[1]
        parts = rel.split("/")
        if len(parts) != 2 or len(parts[0]) != 1 or not parts[0].isalpha():
            continue
        ch, fname = parts[0].upper(), parts[1]
        if (ch, fname) in existing_names:
            continue
        jobs.append(("multimodal_v2_extra", ch, out_dir / ch / fname, m))
    print(f"Fetching {len(jobs)} remaining Multimodal v2 English RGB frames (8 workers)...", flush=True)
    return _parallel_remote_zip_read(MULTIMODAL_V2_URL, "Dataset.zip", MULTIMODAL_V2_SIZE, jobs, max_workers=8)


def _fetch_islan_alphabets(raw_dir: Path, *, allow_download: bool = True) -> list[tuple[str, str, bytes]]:
    out_dir = raw_dir / "islan_alphabets"
    done_marker = out_dir / ".complete"
    if done_marker.is_file() or not allow_download:
        items = []
        if out_dir.is_dir():
            for p in sorted(out_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    items.append(("islan_alphabets", p.parent.name.upper(), p.read_bytes()))
        if not allow_download:
            print(f"Skipping ISLAN Alphabets.zip download; using {len(items)} locally fetched photos.", flush=True)
        return items

    zip_path = raw_dir / "islan_alphabets.zip"
    print("Downloading ISLAN Alphabets.zip (~1.15 GB) once for fast local extraction...", flush=True)
    _download_file(ISLAN_ALPHABETS_URL, zip_path)
    items = []
    with zipfile.ZipFile(zip_path) as zf:
        for m in zf.infolist():
            if m.is_dir() or "/._" in m.filename or not m.filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            parts = m.filename.split("/")
            if len(parts) < 4:
                continue
            hand_grp, lbl = parts[1], parts[2].upper()
            if len(lbl) != 1 or not lbl.isalpha():
                continue
            # Only keep Double Handed ISL forms (plus J/Z where applicable) and genuine 1-hand C/I/L/O/U/V.
            if hand_grp == "Single Handed" and lbl not in ONE_HAND_ISL:
                continue
            dst = out_dir / hand_grp.replace(" ", "_") / lbl / Path(m.filename).name
            dst.parent.mkdir(parents=True, exist_ok=True)
            data = zf.read(m)
            if not (dst.is_file() and dst.stat().st_size == len(data)):
                dst.write_bytes(data)
            items.append(("islan_alphabets", lbl, data))
    out_dir.mkdir(parents=True, exist_ok=True)
    done_marker.write_text(f"{len(items)}\n", encoding="utf-8")
    zip_path.unlink(missing_ok=True)
    print(f"Extracted {len(items)} verified ISLAN Alphabets.zip photos (removed temp zip).", flush=True)
    return items


def _read_akrit_parquet(path: Path, *, max_per_letter: int | None, tag: str) -> list[tuple[str, str, bytes]]:
    table = pq.read_table(path, columns=["image", "label"])
    labels_col = table["label"].to_pylist()
    img_col = table["image"].to_pylist()
    by_l: dict[str, list[bytes]] = {}
    for raw_lbl, img_obj in zip(labels_col, img_col, strict=True):
        ch = AKRIT_LABELS.get(int(raw_lbl))
        if ch is None:
            continue
        payload = img_obj.get("bytes") if isinstance(img_obj, dict) else None
        if not payload:
            continue
        by_l.setdefault(ch, []).append(payload)
    items: list[tuple[str, str, bytes]] = []
    for ch in sorted(by_l):
        rows = by_l[ch]
        if max_per_letter is not None and len(rows) > max_per_letter:
            idxs = [min(len(rows) - 1, (2 * i + 1) * len(rows) // (2 * max_per_letter)) for i in range(max_per_letter)]
            rows = [rows[i] for i in idxs]
        for b in rows:
            items.append((tag, ch, b))
    print(f"Loaded {len(items)} images from {path.name} ({tag})", flush=True)
    return items


def prepare_online_v3_features(
    *,
    raw_dir: Path = RAW_V3,
    cache_dir: Path = CACHE_V3,
    detector_model: Path = HAND_MODEL_PATH,
    workers: int = 6,
    prathu_per_letter: int = 90,
    akrit_train_per_letter: int = 200,
    skip_islan_zip: bool = False,
) -> dict:
    """Fetch, deduplicate vs RealSign val/test, and cache static feature NPZs for v3 training & cross-dataset testing."""
    data = load_realsign(DEFAULT_DATASET, DEFAULT_ARCHIVE)
    realsign_non_train = {
        s.sha256 for sp in ("validation", "testing") for s in data.partitions[sp]
    }
    realsign_train = {s.sha256 for s in data.partitions["training"]}

    akrit_dir = raw_dir / "akritRihal"
    print("Ensuring akritRihal train & test parquets...", flush=True)
    ak_train_pq = _download_file(AKRIT_TRAIN_URL, akrit_dir / "train.parquet")
    ak_test_pq = _download_file(AKRIT_TEST_URL, akrit_dir / "test.parquet")

    train_items: list[tuple[str, str, bytes]] = []
    train_items.extend(_read_akrit_parquet(ak_train_pq, max_per_letter=akrit_train_per_letter, tag="akrit_train"))
    test_items = _read_akrit_parquet(ak_test_pq, max_per_letter=None, tag="akrit_test")
    train_items.extend(_fetch_prathu_subset(prathu_per_letter, raw_dir))
    train_items.extend(_fetch_multimodal_remaining(raw_dir))
    train_items.extend(_fetch_islan_alphabets(raw_dir, allow_download=not skip_islan_zip))

    # Strict SHA deduplication across RealSign val/test AND akrit_test!
    ak_test_shas = {hashlib.sha256(b).hexdigest() for _, _, b in test_items}
    blocked = realsign_non_train | realsign_train | ak_test_shas
    seen: set[str] = set()
    clean_train: list[tuple[str, str, bytes]] = []
    dup_skipped = 0
    for src, lbl, payload in train_items:
        h = hashlib.sha256(payload).hexdigest()
        if h in blocked or h in seen:
            dup_skipped += 1
            continue
        seen.add(h)
        clean_train.append((src, lbl, payload))

    clean_test: list[tuple[str, str, bytes]] = []
    seen_test: set[str] = set()
    for src, lbl, payload in test_items:
        h = hashlib.sha256(payload).hexdigest()
        if h in realsign_non_train or h in realsign_train or h in seen_test:
            continue
        seen_test.add(h)
        clean_test.append((src, lbl, payload))

    print(f"Extracting MediaPipe landmarks: train_extra={len(clean_train)} (skipped_dups={dup_skipped}), akrit_test={len(clean_test)}", flush=True)
    tr_x, tr_y, tr_h, tr_s, tr_src = _extract_batch(clean_train, detector_model, workers)
    te_x, te_y, te_h, te_s, te_src = _extract_batch(clean_test, detector_model, workers)

    with staged_output(cache_dir) as staged:
        np.savez_compressed(staged / "extra_train.npz", geometry=tr_x, labels=tr_y, hands=tr_h, sha256=np.asarray(tr_s))
        np.savez_compressed(staged / "akrit_test.npz", geometry=te_x, labels=te_y, hands=te_h, sha256=np.asarray(te_s))
        summary = {
            "extractor": extractor_identity(detector_model),
            "extra_train_usable": int(len(tr_y)),
            "extra_train_sources": tr_src,
            "extra_train_per_letter": dict(sorted(Counter(tr_y.tolist()).items())),
            "extra_train_hands": dict(sorted(Counter(tr_h.tolist()).items())),
            "akrit_test_usable": int(len(te_y)),
            "akrit_test_sources": te_src,
            "akrit_test_per_letter": dict(sorted(Counter(te_y.tolist()).items())),
            "akrit_test_hands": dict(sorted(Counter(te_h.tolist()).items())),
            "duplicates_skipped": dup_skipped,
            "licenses": {
                "akritRihal": "Public HuggingFace dataset (license unspecified on card; separate train/test splits)",
                "prathumarikeri": "Public Kaggle dataset (same image set as vaishnaviasonawane/Hemg/suneetpaul)",
                "multimodal_v2_extra": "CC-BY-4.0 (DOI 10.17632/2tj6c7pzfk.2)",
                "islan_alphabets": "CC-BY-4.0 (DOI 10.17632/rc349j45m5.1)",
            },
        }
        (staged / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--prathu-per-letter", type=int, default=90)
    cli.add_argument("--akrit-per-letter", type=int, default=200)
    cli.add_argument("--skip-islan-zip", action="store_true")
    args = cli.parse_args()
    out = prepare_online_v3_features(
        workers=args.workers,
        prathu_per_letter=args.prathu_per_letter,
        akrit_train_per_letter=args.akrit_per_letter,
        skip_islan_zip=args.skip_islan_zip,
    )
    print(json.dumps({
        "extra_train_usable": out["extra_train_usable"],
        "extra_train_sources": out["extra_train_sources"],
        "akrit_test_usable": out["akrit_test_usable"],
        "duplicates_skipped": out["duplicates_skipped"],
    }, indent=2), flush=True)
