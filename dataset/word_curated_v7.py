"""Assemble the curated v7 public Word Mode dataset for the existing 18-word whitelist.

Extends `word_curated_v6` strictly within `CURATED_V6_WHITELIST` (zero new classes) using:
- ISL500/ISL-DATA (HuggingFace, 15 distinct signers `User001..User015`, research/academic use only;
  strictly signer-disjoint split: User001..010 train, User011..012 val, User013..015 test).
- ISLRTC Data.gov.in dictionary re-encode (HuggingFace Vignesh3816, MIT mirror; training only).
- CISLR v1 (Kaggle tcoa08kabhishek/cislr-v1, AFL-3.0; visually deduplicated vs ISLRTC, training only).
- subhi01 ISL-50 `thank you` (Kaggle, CC-BY-4.0; training only under `subhi01-isl50`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
import json
from pathlib import Path
import tempfile
import time
import zipfile

import av
import cv2
import requests

from dataset.acquisition import PublisherFile, RemoteZip
from dataset.manifest import file_digest
from dataset.word_curated_v3 import (
    CURATED_V3_DATASET,
    EXPANDED_V2_DATASET,
    PUBLIC_MEDIA,
    _fetch_member_if_missing,
)
from dataset.word_curated_v5 import CURATED_V5_DATASET
from dataset.word_curated_v6 import (
    CURATED_V6_DATASET,
    CURATED_V6_WHITELIST,
    HOLISTIC_V6_CACHE,
    SUBHI01_URL,
    collect_v6_videos,
)
from dataset.word_holistic import extract_holistic
from dataset.word_import import import_words
from dataset.word_sources import Annotation, WordVideo

CURATED_V7_DATASET = Path("dataset/processed/words_online_v7_curated")
HOLISTIC_V7_CACHE = Path("dataset/processed/words_online_holistic_v7")

ISL500_URL = "https://huggingface.co/datasets/ISL500/ISL-DATA"
ISLRTC_URL = "https://huggingface.co/datasets/Vignesh3816/Indian_Sign_Language_Data.gov_Rencoded"
CISLR_URL = "https://huggingface.co/datasets/Exploration-Lab/CISLR"

# Verified ISL500 vocabulary prefixes matching our existing 18-word whitelist + 4 matched OTHER controls
# (including OTHER from the same 15 users prevents studio-background shortcut learning).
_ISL500_TARGETS: dict[str, tuple[str, str]] = {
    "Hello": ("hello", "HELLO"),
    "Thankyou": ("thankyou", "THANK YOU"),
    "Help": ("help", "HELP"),
    "Goodmorning": ("goodmorning", "GOOD MORNING"),
    "Family": ("family", "FAMILY"),
    "Student": ("student", "STUDENT"),
    "School": ("school", "SCHOOL"),
    "Work": ("work", "WORK"),
    "Food": ("food", "FOOD"),
    "Drink": ("drink", "DRINK"),
    "Yesterday": ("yesterday", "YESTERDAY"),
    "Night": ("night", "NIGHT"),
    "I": ("i", "I"),
    "You": ("you", "YOU"),
    # Matched negative controls from the exact same 15 signers:
    "Bad": ("bad", "OTHER"),
    "Doctor": ("doctor", "OTHER"),
    "Friend": ("friend", "OTHER"),
    "Today": ("today", "OTHER"),
}

_ISL500_USERS = tuple(f"User{idx:03d}" for idx in range(1, 16))

# Visually inspected CISLR UIDs excluded as ISLRTC duplicates or incompatible variants.
_CISLR_EXCLUDE_PREFIXES = (
    "zyvgHgT6",  # LOVE mismatch: points forward instead of crossed-arms chest hug
    "1f6OchgCQrE",  # I duplicate of ISLRTC I_Me.mp4
    "ZIECMK4",  # NAME duplicate of ISLRTC Name.mp4
    "3I1fwIgG",  # NAME duplicate of ISLRTC Name_(Sign_2).mp4
    "SjflsGRn",  # NAME duplicate of ISLRTC Name_(Sign_2).mp4
    "GIoPLi8l",  # NAME duplicate of ISLRTC Name_(Sign_5).mp4
    "TIPPyhh3",  # SORRY duplicate of ISLRTC Sorry.mp4
    "Yz4vZ5AL",  # THANK YOU duplicate of ISLRTC Thank_You.mp4
    "t9pvXOaq",  # WORK duplicate of ISLRTC Work.mp4
    "rayOhAzh",  # NIGHT duplicate of ISLRTC Night.mp4
    "Cgs1MibM",  # EAT duplicate of ISLRTC Eat.mp4
    "IVY4EYIV",  # FOOD duplicate of ISLRTC Food.mp4
    "L37McuHc",  # GOOD MORNING duplicate of ISLRTC Good_Morning.mp4
)


def _isl500_user_split(user_name: str) -> tuple[str, str]:
    idx = int(user_name.replace("User", ""))
    grp = f"isl500-u{idx:03d}"
    if idx <= 10:
        return "training", grp
    if idx <= 12:
        return "validation", grp
    return "testing", grp


def _transcode_compact(src_path: Path, dest_path: Path, max_dim: int = 640) -> None:
    """Downscale a raw 2560x1440 ISL500 clip to compact H.264 MP4 preserving timing & landmarks."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".tmp.mp4")
    in_c = av.open(str(src_path))
    try:
        vs = in_c.streams.video[0]
        src_w, src_h = vs.codec_context.width, vs.codec_context.height
        scale = min(1.0, max_dim / max(src_w, src_h))
        dst_w = max(2, (int(round(src_w * scale)) // 2) * 2)
        dst_h = max(2, (int(round(src_h * scale)) // 2) * 2)
        rate = vs.average_rate or Fraction(30, 1)
        # Snap unusual rational rates safely while keeping real duration.
        if float(rate) <= 0 or float(rate) > 120:
            rate = Fraction(30, 1)
        out_c = av.open(str(tmp_path), "w")
        try:
            out_s = out_c.add_stream("libx264", rate=Fraction(round(float(rate) * 100), 100))
            out_s.width = dst_w
            out_s.height = dst_h
            out_s.pix_fmt = "yuv420p"
            out_s.options = {"crf": "23", "preset": "veryfast"}
            for frame in in_c.decode(video=0):
                bgr = frame.to_ndarray(format="bgr24")
                if bgr.shape[1] != dst_w or bgr.shape[0] != dst_h:
                    bgr = cv2.resize(bgr, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
                vf = av.VideoFrame.from_ndarray(bgr, format="bgr24")
                for pkt in out_s.encode(vf):
                    out_c.mux(pkt)
            for pkt in out_s.encode():
                out_c.mux(pkt)
        finally:
            out_c.close()
    finally:
        in_c.close()
    tmp_path.replace(dest_path)


def _request_with_retry(url: str, *, stream: bool = False, timeout: tuple[int, int] = (25, 90), attempts: int = 4) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            resp = requests.get(url, stream=stream, timeout=timeout)
            resp.raise_for_status()
            return resp
        except (requests.RequestException, OSError, TimeoutError) as exc:
            last_exc = exc
            if attempt == attempts:
                break
            time.sleep(min(8.0, 1.5 * attempt))
    assert last_exc is not None
    raise last_exc


def _write_isl500_manifest(out_root: Path, manifest_path: Path, existing_map: dict[str, dict]) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(sorted(existing_map.values(), key=lambda x: (x["user"], x["word"])), indent=2),
        encoding="utf-8",
    )


def _ensure_isl500_raw(cache: Path) -> None:
    out_root = cache / "isl500"
    manifest_path = out_root / "manifest.json"
    existing_map: dict[str, dict] = {}
    if manifest_path.is_file():
        for row in json.loads(manifest_path.read_text(encoding="utf-8")):
            if Path(row["path"]).is_file() and Path(row["path"]).stat().st_size > 10_000:
                existing_map[f"{row['user']}/{row['word']}"] = row

    # Recover any valid transcoded clips already on disk that manifest.json missed.
    if out_root.is_dir():
        for user in _ISL500_USERS:
            user_dir = out_root / user
            if not user_dir.is_dir():
                continue
            for word, (pub_lbl, target_lbl) in _ISL500_TARGETS.items():
                key = f"{user}/{word}"
                if key in existing_map:
                    continue
                dest = user_dir / f"{word.lower()}.mp4"
                if dest.is_file() and dest.stat().st_size > 10_000:
                    existing_map[key] = {
                        "user": user,
                        "word": word,
                        "pub": pub_lbl,
                        "target": target_lbl,
                        "rel": f"Videos/{user}/{word}",
                        "path": str(dest),
                    }

    if existing_map:
        _write_isl500_manifest(out_root, manifest_path, existing_map)

    jobs: list[tuple[str, str, str, str, Path]] = []
    for user in _ISL500_USERS:
        missing_for_user = [w for w in _ISL500_TARGETS if f"{user}/{w}" not in existing_map]
        if not missing_for_user:
            continue
        api_url = f"https://huggingface.co/api/datasets/ISL500/ISL-DATA/tree/main/Videos/{user}"
        resp = _request_with_retry(api_url, timeout=(20, 45))
        files = {f["path"].split("/")[-1].split("__", 1)[0]: f["path"] for f in resp.json()}
        for word in missing_for_user:
            rel = files.get(word)
            if not rel:
                continue
            pub_lbl, target_lbl = _ISL500_TARGETS[word]
            dest = out_root / user / f"{word.lower()}.mp4"
            jobs.append((user, word, rel, target_lbl, dest))

    if jobs:
        print(f"Downloading & transcoding {len(jobs)} ISL500 clips across 15 signers...", flush=True)

        def fetch_one(job: tuple[str, str, str, str, Path]) -> dict:
            user, word, rel, target_lbl, dest = job
            pub_lbl, _ = _ISL500_TARGETS[word]
            if not (dest.is_file() and dest.stat().st_size > 10_000):
                dl_url = f"https://huggingface.co/datasets/ISL500/ISL-DATA/resolve/main/{rel}"
                last_exc: Exception | None = None
                for attempt in range(1, 5):
                    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
                        tmp_path = Path(tmp.name)
                    try:
                        with _request_with_retry(dl_url, stream=True, timeout=(25, 90), attempts=2) as r:
                            with tmp_path.open("wb") as fh:
                                for chunk in r.iter_content(chunk_size=1024 * 1024):
                                    if chunk:
                                        fh.write(chunk)
                        _transcode_compact(tmp_path, dest, max_dim=640)
                        last_exc = None
                        break
                    except Exception as exc:
                        last_exc = exc
                        dest.with_suffix(".tmp.mp4").unlink(missing_ok=True)
                        if attempt < 4:
                            time.sleep(min(8.0, 2.0 * attempt))
                    finally:
                        tmp_path.unlink(missing_ok=True)
                if last_exc is not None:
                    raise last_exc
            return {
                "user": user,
                "word": word,
                "pub": pub_lbl,
                "target": target_lbl,
                "rel": rel,
                "path": str(dest),
            }

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(fetch_one, job) for job in jobs]
            for idx, fut in enumerate(as_completed(futs), 1):
                row = fut.result()
                existing_map[f"{row['user']}/{row['word']}"] = row
                if idx % 10 == 0 or idx == len(jobs):
                    print(f"  ISL500 ready {idx}/{len(jobs)}", flush=True)
                    _write_isl500_manifest(out_root, manifest_path, existing_map)

    _write_isl500_manifest(out_root, manifest_path, existing_map)


def _ensure_subhi_thank_you(cache: Path) -> None:
    ty_dir = cache / "subhi01" / "thank_you"
    if ty_dir.is_dir() and len(list(ty_dir.glob("*"))) >= 10:
        return
    resp = requests.get(
        "https://www.kaggle.com/api/v1/datasets/download/subhi01/indian-sign-language-dataset",
        headers={"User-Agent": "HandSign/0.7"},
        allow_redirects=False,
        timeout=25,
    )
    resp.raise_for_status()
    url = resp.headers["Location"]
    size = int(requests.head(url, headers={"User-Agent": "HandSign/0.7"}, timeout=25).headers["Content-Length"])
    zf = zipfile.ZipFile(RemoteZip(PublisherFile("subhi01.zip", url, size, "")))
    members = sorted(
        (m for m in zf.infolist() if not m.is_dir() and m.filename.startswith("ISL-50/thank you/") and m.filename.lower().endswith((".mov", ".mp4"))),
        key=lambda x: x.filename,
    )[:10]
    print(f"Fetching {len(members)} subhi01 thank_you clips...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_fetch_member_if_missing, url, m, ty_dir / Path(m.filename).name) for m in members]
        for fut in futs:
            fut.result()


def _ensure_v7_raw(cache: Path, download: bool) -> None:
    if not download:
        return
    _ensure_subhi_thank_you(cache)
    _ensure_isl500_raw(cache)


def collect_v7_videos(cache: Path = PUBLIC_MEDIA, *, parent: Path = EXPANDED_V2_DATASET) -> list[WordVideo]:
    parent_inv = json.loads((parent / "inventory.json").read_text(encoding="utf-8"))
    seen_sha = {e["video"]["sha256"] for e in parent_inv["entries"] if not e.get("excluded")}
    seen_ids = {e["sample_id"] for e in parent_inv["entries"]}
    videos: list[WordVideo] = []

    def add_video(item: WordVideo) -> None:
        if item.sha256 in seen_sha or item.sample_id in seen_ids:
            return
        seen_sha.add(item.sha256)
        seen_ids.add(item.sample_id)
        videos.append(item)

    # 1. Preserve all curated v6 entries unchanged.
    for item in collect_v6_videos(cache, parent=parent):
        add_video(item)

    # 2. subhi01 ISL-50 thank_you (CC-BY-4.0, training only under existing subhi01-isl50 group).
    ty_dir = cache / "subhi01" / "thank_you"
    if ty_dir.is_dir():
        for path in sorted(ty_dir.glob("*")):
            if not path.is_file() or path.suffix.lower() not in {".mov", ".mp4"}:
                continue
            add_video(WordVideo(
                annotation=Annotation(f"subhi01/thank_you/{path.name}", "thank you", "THANK YOU", "training", "subhi01-isl50", "subhi01-isl50"),
                source="subhi01_isl",
                release="kaggle-v1",
                license="CC-BY-4.0",
                source_url=SUBHI01_URL,
                path=path.resolve(),
                sha256=file_digest(path),
            ))

    # 3. ISLRTC Data.gov.in dictionary MP4s (MIT mirror Vignesh3816; strictly training only).
    islrtc_manifest = cache / "islrtc_datagov" / "manifest.json"
    if islrtc_manifest.is_file():
        for row in json.loads(islrtc_manifest.read_text(encoding="utf-8")):
            p = Path(row["path"])
            if not p.is_file():
                continue
            target_lbl = row["target"]
            if target_lbl not in CURATED_V6_WHITELIST:
                continue
            add_video(WordVideo(
                annotation=Annotation(f"islrtc/{row['rel']}", row["pub"], target_lbl, "training", "islrtc-dict", "islrtc-dict"),
                source="islrtc_dict",
                release="datagov-v1",
                license="MIT",
                source_url=ISLRTC_URL,
                path=p.resolve(),
                sha256=file_digest(p),
            ))

    # 4. Unique visually verified CISLR v1 MP4s (AFL-3.0; strictly training only, deduped vs ISLRTC).
    cislr_manifest = cache / "cislr" / "manifest.json"
    if cislr_manifest.is_file():
        for row in json.loads(cislr_manifest.read_text(encoding="utf-8")):
            uid = str(row["uid"])
            if any(uid.startswith(pref) for pref in _CISLR_EXCLUDE_PREFIXES):
                continue
            p = Path(row["path"])
            if not p.is_file():
                continue
            target_lbl = row["target"]
            if target_lbl not in CURATED_V6_WHITELIST:
                continue
            add_video(WordVideo(
                annotation=Annotation(f"cislr/{target_lbl}/{uid}.mp4", row["gloss"], target_lbl, "training", "cislr-dict", "cislr-dict"),
                source="cislr_isl",
                release="v1.5",
                license="AFL-3.0",
                source_url=CISLR_URL,
                path=p.resolve(),
                sha256=file_digest(p),
            ))

    # 5. ISL500/ISL-DATA (15 distinct signers, strictly signer-disjoint User001..010 / 011..012 / 013..015).
    isl500_manifest = cache / "isl500" / "manifest.json"
    if isl500_manifest.is_file():
        for row in json.loads(isl500_manifest.read_text(encoding="utf-8")):
            p = Path(row["path"])
            if not p.is_file():
                continue
            sp, grp = _isl500_user_split(row["user"])
            add_video(WordVideo(
                annotation=Annotation(f"isl500/{row['user']}/{row['word']}.mp4", row["pub"], row["target"], sp, grp, grp),
                source="isl500",
                release="hf-v1",
                license="Research-Academic-Only",
                source_url=ISL500_URL,
                path=p.resolve(),
                sha256=file_digest(p),
            ))

    if not videos:
        raise ValueError("No curated v7 videos resolved in cache.")
    return videos


def prepare_curated_v7_dataset(
    cache: Path = PUBLIC_MEDIA,
    *,
    parent: Path = EXPANDED_V2_DATASET,
    dataset: Path = CURATED_V7_DATASET,
    reuse_dataset: Path = CURATED_V6_DATASET,
    parent_holistic: Path = HOLISTIC_V6_CACHE,
    holistic_output: Path = HOLISTIC_V7_CACHE,
    download: bool = False,
) -> dict:
    _ensure_v7_raw(cache, download=download)
    videos = collect_v7_videos(cache, parent=parent)
    summary = import_words(
        videos,
        dataset,
        extend=parent,
        reuse=(reuse_dataset, CURATED_V5_DATASET, CURATED_V3_DATASET, parent),
        progress=lambda stage, done, total: (
            print(f"{stage}: {done}" + (f"/{total}" if total else ""), flush=True)
            if total and (done % 40 == 0 or done == total) else None
        ),
    )
    hol_summary = extract_holistic(dataset, holistic_output, reuse=parent_holistic)
    return {
        "whitelist": list(CURATED_V6_WHITELIST),
        "new_videos_added": len(videos),
        "dataset_summary": summary,
        "holistic_summary": hol_summary,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, default=CURATED_V7_DATASET)
    cli.add_argument("--holistic-output", type=Path, default=HOLISTIC_V7_CACHE)
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    out = prepare_curated_v7_dataset(
        dataset=args.dataset,
        holistic_output=args.holistic_output,
        download=args.download,
    )
    print(json.dumps({
        "whitelist_size": len(out["whitelist"]),
        "new_videos_added": out["new_videos_added"],
        "reused_sequences": out["dataset_summary"].get("reused_sequences"),
        "split_conflicts": out["dataset_summary"].get("split_conflicts"),
        "holistic_videos": out["holistic_summary"].get("videos"),
    }, indent=2), flush=True)
