"""Offline commands for static sign training, evaluation, and video analysis."""

import argparse
import csv
import json
import sys
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path

from recognition.classifier import StaticClassifier
from recognition.sign_events import DEFAULT_STABILIZATION, StabilizationOptions
from recognition.static_features import read_feature_rows
from recognition.word_recognition import WORDS, WORD_PROFILES

DEFAULT_DATASET = Path("dataset/processed/static_digits")
DEFAULT_MODEL = Path("model/trained/static_digits")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("train", "evaluate"):
        command = commands.add_parser(action)
        command.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
        command.add_argument("--seed", type=int)
        command.add_argument("--class", dest="classes", action="append", default=[],
                             help="Include a particular static label. Repeat to select a vocabulary.")
        command.add_argument("--min-samples-per-class", type=int,
                             help="Minimum usable samples per selected class (default: 3).")
        if action == "train":
            command.add_argument("--output", type=Path, default=DEFAULT_MODEL)
    alphabet = commands.add_parser(
        "train-alphabet", help="Train and evaluate the offline RealSign A-Z baseline or v2 ensemble.",
        argument_default=argparse.SUPPRESS,
    )
    alphabet.add_argument("--dataset", type=Path, help="RealSign partition manifests (default: realsign_alphabet_v1).")
    alphabet.add_argument("--archive", type=Path, help="Path to the original RealSign ZIP.")
    alphabet.add_argument("--cache", type=Path, help="Root of the partition feature caches.")
    alphabet.add_argument("--v2", action="store_true", help="Train the ExtraTrees ensemble (static_alphabet_v2).")
    alphabet.add_argument("--v3", action="store_true", help="Train the expanded online A-Z ensemble (static_alphabet_v3).")
    alphabet.add_argument("--extra-static", type=Path, help="Optional processed CC-BY-4.0 alphabet_static directory.")
    alphabet.add_argument("--extra-v3-cache", type=Path, help="Optional alphabet_online_v3_features directory.")
    alphabet.add_argument("--output", type=Path, help="New model directory (default: static_alphabet_v1, v2, or v3).")
    alphabet.add_argument("--workers", type=int, help="Extraction and forest workers (default: 6).")
    alphabet.add_argument("--seed", type=int, help="Forest random seed (default: 52).")
    dynamic = commands.add_parser("train-dynamic", help="Fit and evaluate J/Z motion templates from webcam sessions or public ISLAN.",
                                  argument_default=argparse.SUPPRESS)
    dynamic.add_argument("--raw", dest="root", type=Path, help="Confirmed dynamic webcam sessions.")
    dynamic.add_argument("--public", action="store_true", help="Fit signer-disjoint ISLAN J/Z with ISL OTHER controls.")
    dynamic.add_argument("--v3", action="store_true", help="Fit dynamic_jz_v3 with real hand counts, shape/path/duration gates, and v8 word controls.")
    dynamic.add_argument("--validation-only", action="store_true", help="Validate public dynamic parameters without testing.")
    dynamic.add_argument("--output", type=Path, help="New motion model directory (default: dynamic_jz_v1).")
    words = commands.add_parser("train-words", help="Fit and evaluate Word Mode on reviewed public clips or webcam sessions.",
                                argument_default=argparse.SUPPRESS)
    word_source = words.add_mutually_exclusive_group()
    word_source.add_argument("--raw", dest="root", type=Path, help="Confirmed word webcam sessions.")
    word_source.add_argument("--dataset", type=Path, help="Prepared online word dataset directory.")
    words.add_argument("--publisher-baseline", action="store_true",
                       help="Use exact publisher labels for a provisional public-clip baseline before human review.")
    words.add_argument("--profile", choices=WORD_PROFILES, help="Public-clip encoder, distance, and live boundary profile.")
    words.add_argument("--compare-model", type=Path, help="Replay a saved word model on the identical held-out clips.")
    words.add_argument("--output", type=Path, help="New word model directory (default: word_signs_v1).")
    words.add_argument("--labels", nargs="+", type=str.upper, choices=WORDS, help="Words to fit (default: all ten).")
    compare = commands.add_parser("compare-words", help="Replay fitted public word models on their pinned test videos.")
    compare.add_argument("--dataset", type=Path, required=True)
    compare.add_argument("--models", type=Path, nargs="+", required=True)
    compare.add_argument("--face-cache", type=Path, help="Optional synchronized face cache for v4 comparisons.")
    predict = commands.add_parser("predict")
    predict.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    predict.add_argument("--features", type=Path, default=DEFAULT_DATASET / "static/features.csv")
    predict.add_argument("--sample-id", required=True)
    analyze = commands.add_parser(
        "analyze-video", help="Emit timestamped frame predictions and stable static signs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    analyze.add_argument("video", type=Path)
    analyze.add_argument("--min-support-ms", type=int, default=DEFAULT_STABILIZATION.min_support_ms,
                         help="Minimum time covered by supporting frames.")
    analyze.add_argument("--min-support-frames", type=int, default=DEFAULT_STABILIZATION.min_support_frames,
                         help="Minimum number of supporting frames.")
    analyze.add_argument("--max-gap-ms", type=int, default=DEFAULT_STABILIZATION.max_gap_ms,
                         help="Maximum interruption between supporting frames.")
    analyze.add_argument("--max-frame-span-ms", type=int, default=DEFAULT_STABILIZATION.max_frame_span_ms,
                         help="Maximum time a single frame can support a label.")
    analyze.add_argument("--min-support-ratio", type=float, default=DEFAULT_STABILIZATION.min_support_ratio,
                         help="Minimum fraction of the event covered by supporting frames.")
    analyze.add_argument("--min-model-score", type=float, default=DEFAULT_STABILIZATION.min_model_score,
                         help="Minimum raw, uncalibrated model score for a supporting frame.")
    args = parser.parse_args(argv)
    try:
        if args.command == "analyze-video":
            from recognition.video_analysis import analyze_video

            options = StabilizationOptions(
                min_support_ms=args.min_support_ms,
                min_support_frames=args.min_support_frames,
                max_gap_ms=args.max_gap_ms,
                max_frame_span_ms=args.max_frame_span_ms,
                min_support_ratio=args.min_support_ratio,
                min_model_score=args.min_model_score,
            )
            analysis = analyze_video(args.video, stabilization=options)
            json.dump(asdict(analysis), sys.stdout, indent=2, allow_nan=False)
            print()
            return 0 if analysis.complete else 1
        if args.command == "predict":
            model = StaticClassifier.load(args.model)
            rows = read_feature_rows(args.features, model.hand_counts, sample_id=args.sample_id)
            if args.sample_id not in rows:
                raise ValueError(f"Sample ID is missing from the feature CSV: {args.sample_id}.")
            result = asdict(model.predict(model.columns, rows[args.sample_id][1]))
        elif args.command == "train-alphabet":
            from recognition.alphabet_training import train_alphabet, train_alphabet_v2, train_alphabet_v3

            options = vars(args).copy()
            del options["command"]
            use_v3 = options.pop("v3", False)
            use_v2 = options.pop("v2", False)
            with redirect_stdout(sys.stderr):
                if use_v3:
                    result = train_alphabet_v3(**options)
                elif use_v2:
                    options.pop("extra_v3_cache", None)
                    result = train_alphabet_v2(**options)
                else:
                    options.pop("extra_v3_cache", None)
                    result = train_alphabet(**options)
        elif args.command == "train-dynamic":
            from recognition.dynamic_training import train_dynamic, train_public_dynamic, train_public_dynamic_v3

            options = vars(args).copy()
            del options["command"]
            use_v3 = options.pop("v3", False)
            if options.pop("public", False):
                result = train_public_dynamic_v3(**options) if use_v3 else train_public_dynamic(**options)
            else:
                options.pop("validation_only", False)
                result = train_dynamic(**options)
        elif args.command == "compare-words":
            from recognition.word_audit import compare_word_models

            result = compare_word_models(args.dataset, args.models, face_cache=args.face_cache)
        elif args.command == "train-words":
            from recognition.word_training import train_online_words, train_words

            options = vars(args).copy()
            del options["command"]
            if "labels" in options:
                options["labels"] = tuple(options["labels"])
            if "dataset" in options:
                result = train_online_words(**options)
            else:
                if options.pop("publisher_baseline", False):
                    raise ValueError("--publisher-baseline requires an imported --dataset.")
                if "profile" in options or "compare_model" in options:
                    raise ValueError("--profile and --compare-model require an imported --dataset.")
                result = train_words(**options)
        else:
            try:
                from recognition.training import DEFAULT_MIN_SAMPLES, DEFAULT_SEED, evaluate, load_static_dataset, train
            except ModuleNotFoundError as error:
                if error.name != "sklearn":
                    raise
                raise ValueError("Install the scikit-learn dependency from requirements.txt.") from error
            minimum = DEFAULT_MIN_SAMPLES if args.min_samples_per_class is None else args.min_samples_per_class
            data = load_static_dataset(args.dataset, tuple(args.classes), minimum)
            seed = DEFAULT_SEED if args.seed is None else args.seed
            if args.command == "train":
                result = train(data, args.output, seed)
            else:
                result = evaluate(data, seed)
    except (OSError, csv.Error, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
