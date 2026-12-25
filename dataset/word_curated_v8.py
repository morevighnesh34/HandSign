"""Assemble the curated v8 public Word Mode dataset for the existing 18-word whitelist.

Extends `word_curated_v7` strictly within `CURATED_V6_WHITELIST` (zero new classes):
- Excludes visually verified mismatched `CISLR` `UJHjwQ7yclM` (1-hand "you're welcome" reply-to-thanks
  video identical to `ISLRTC Welcome_(Reply_to_Thanks).mp4`, conflicting with the 2-hand `WELCOME` sign
  used across `amrita`, `omkar`, and `CISLR WpleZf7o6Gc_1`).
- Adds `ISL500/Morning` across all 15 distinct signers (`User001..010` train, `User011..012` val,
  `User013..015` test; `Research-Academic-Only`), visually verified against `ISL500/Goodmorning`,
  `INCLUDE Days_and_Time/82. Morning`, `CISLR morning`, and `ISLRTC Morning.mp4`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import tempfile
import time

from dataset.manifest import file_digest
from dataset.word_curated_v3 import CURATED_V3_DATASET, EXPANDED_V2_DATASET, PUBLIC_MEDIA
from dataset.word_curated_v5 import CURATED_V5_DATASET
from dataset.word_curated_v6 import CURATED_V6_DATASET, CURATED_V6_WHITELIST
from dataset.word_curated_v7 import (
    CURATED_V7_DATASET,
    HOLISTIC_V7_CACHE,
    ISL500_URL,
    _ISL500_USERS,
    _isl500_user_split,
    _request_with_retry,
    _transcode_compact,
    collect_v7_videos,
)
from dataset.word_holistic import extract_holistic
from dataset.word_import import import_words
from dataset.word_sources import WordVideo, Annotation

CURATED_V8_DATASET = Path("dataset/processed/words_online_v8_curated")
HOLISTIC_V8_CACHE = Path("dataset/processed/words_online_holistic_v8")

# Visually proven wrong sign: 1-hand "you're welcome (reply to thanks)" vs 2-hand WELCOME.
_V8_EXCLUDE_VIDEO_IDS = (
    "cislr/WELCOME/UJHjwQ7yclM.mp4",
)


def _write_manifest(manifest_path: Path, existing_map: dict[str, dict]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(sorted(existing_map.values(), key=lambda x: (x["user"], x["word"])), indent=2),
        encoding="utf-8",
    )


def _ensure_isl500_morning(cache: Path) -> None:
    out_root = cache / "isl500"
    manifest_path = out_root / "morning_manifest.json"
    existing_map: dict[str, dict] = {}
    if manifest_path.is_file():
        for row in json.loads(manifest_path.read_text(encoding="utf-8")):
            p = Path(row["path"])
            if p.is_file() and p.stat().st_size > 10_000:
                existing_map[row["user"]] = row

    for user in _ISL500_USERS:
        if user in existing_map:
            continue
        dest = out_root / user / "morning.mp4"
        if dest.is_file() and dest.stat().st_size > 10_000:
            existing_map[user] = {
                "user": user,
                "word": "Morning",
                "pub": "morning",
                "target": "GOOD MORNING",
                "rel": f"Videos/{user}/Morning",
                "path": str(dest),
            }

    jobs: list[tuple[str, str, Path]] = []
    for user in _ISL500_USERS:
        if user in existing_map:
            continue
        api_url = f"https://huggingface.co/api/datasets/ISL500/ISL-DATA/tree/main/Videos/{user}"
        resp = _request_with_retry(api_url, timeout=(20, 45))
        rel = next((f["path"] for f in resp.json() if f["path"].split("/")[-1].startswith("Morning__")), None)
        if not rel:
            continue
        jobs.append((user, rel, out_root / user / "morning.mp4"))

    if jobs:
        print(f"Downloading & transcoding {len(jobs)} ISL500 Morning clips...", flush=True)

        def fetch_one(job: tuple[str, str, Path]) -> dict:
            user, rel, dest = job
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
                "word": "Morning",
                "pub": "morning",
                "target": "GOOD MORNING",
                "rel": rel,
                "path": str(dest),
            }

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(fetch_one, job) for job in jobs]
            for idx, fut in enumerate(as_completed(futs), 1):
                row = fut.result()
                existing_map[row["user"]] = row
                if idx % 5 == 0 or idx == len(jobs):
                    print(f"  ISL500 Morning ready {idx}/{len(jobs)}", flush=True)
                    _write_manifest(manifest_path, existing_map)

    _write_manifest(manifest_path, existing_map)


def collect_v8_videos(cache: Path = PUBLIC_MEDIA, *, parent: Path = EXPANDED_V2_DATASET) -> list[WordVideo]:
    videos: list[WordVideo] = []
    seen_sha: set[str] = set()
    seen_ids: set[str] = set()

    for item in collect_v7_videos(cache, parent=parent):
        if item.annotation.video_id in _V8_EXCLUDE_VIDEO_IDS:
            continue
        if item.sha256 in seen_sha or item.sample_id in seen_ids:
            continue
        seen_sha.add(item.sha256)
        seen_ids.add(item.sample_id)
        videos.append(item)

    morning_manifest = cache / "isl500" / "morning_manifest.json"
    if morning_manifest.is_file():
        for row in json.loads(morning_manifest.read_text(encoding="utf-8")):
            p = Path(row["path"])
            if not p.is_file():
                continue
            sp, grp = _isl500_user_split(row["user"])
            item = WordVideo(
                annotation=Annotation(f"isl500/{row['user']}/Morning.mp4", row["pub"], row["target"], sp, grp, grp),
                source="isl500",
                release="hf-v1",
                license="Research-Academic-Only",
                source_url=ISL500_URL,
                path=p.resolve(),
                sha256=file_digest(p),
            )
            if item.sha256 in seen_sha or item.sample_id in seen_ids:
                continue
            seen_sha.add(item.sha256)
            seen_ids.add(item.sample_id)
            videos.append(item)

    if not videos:
        raise ValueError("No curated v8 videos resolved in cache.")
    return videos


def prepare_curated_v8_dataset(
    cache: Path = PUBLIC_MEDIA,
    *,
    parent: Path = EXPANDED_V2_DATASET,
    dataset: Path = CURATED_V8_DATASET,
    reuse_dataset: Path = CURATED_V7_DATASET,
    parent_holistic: Path = HOLISTIC_V7_CACHE,
    holistic_output: Path = HOLISTIC_V8_CACHE,
    download: bool = False,
) -> dict:
    if download:
        _ensure_isl500_morning(cache)
    videos = collect_v8_videos(cache, parent=parent)
    summary = import_words(
        videos,
        dataset,
        extend=parent,
        reuse=(reuse_dataset, CURATED_V6_DATASET, CURATED_V5_DATASET, CURATED_V3_DATASET, parent),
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
    cli.add_argument("--dataset", type=Path, default=CURATED_V8_DATASET)
    cli.add_argument("--holistic-output", type=Path, default=HOLISTIC_V8_CACHE)
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    out = prepare_curated_v8_dataset(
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
