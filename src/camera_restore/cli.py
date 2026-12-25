"""Command-line interface for Camera Restore."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, hardware, models, paths


def _print_check(json_output: bool = False) -> int:
    cfg = paths.load_config()
    missing = models.missing_models(Path(cfg["models_dir"]))
    complete = paths.is_setup_complete(cfg, check_models=False)
    device = None
    device_error = None
    try:
        device = hardware.select_device(preference="auto").describe()
    except Exception as exc:  # torch is absent before setup
        device_error = str(exc)
    report = {
        "version": __version__,
        "setup_complete": complete and not missing,
        "config": cfg,
        "missing_models": missing,
        "device": device,
        "device_error": device_error,
    }
    if json_output:
        print(json.dumps(report, indent=2))
    else:
        print(f"Camera Restore {__version__}")
        print(f"Install folder: {cfg['install_dir']}")
        print(f"Models folder:  {cfg['models_dir']}")
        print(f"Photos folder:  {cfg['output_dir']}")
        print(f"Setup complete: {'yes' if report['setup_complete'] else 'no'}")
        if missing:
            print("Missing models: " + ", ".join(missing))
        if device:
            print(f"Device: {device}")
        elif device_error:
            print(f"Device: unavailable ({device_error})")
    return 0 if report["setup_complete"] else 1


def _run_photos(args: argparse.Namespace) -> int:
    from . import engine

    cfg = paths.load_config()
    models_dir = Path(args.models_dir).expanduser() if args.models_dir else Path(cfg["models_dir"])
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else Path(cfg["output_dir"])
    if args.output and len(args.photos) > 1:
        print("error: --output only works with a single photo; use --out DIR for batches",
              file=sys.stderr)
        return 2
    if args.tile is not None and (args.tile < 64 or args.tile > 2048 or args.tile % 8):
        print("error: --tile must be a multiple of 8 between 64 and 2048", file=sys.stderr)
        return 2
    if not models.models_ready(models_dir):
        missing = models.missing_models(models_dir, deep=True)
        print("error: models are not ready in " + str(models_dir), file=sys.stderr)
        if missing:
            print("missing: " + ", ".join(missing), file=sys.stderr)
        print("Run Camera Restore Setup or: python -m camera_restore.bootstrap", file=sys.stderr)
        return 3
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        device = hardware.select_device(preference=args.device)
    except hardware.HardwareError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    results: list[dict] = []
    errors: list[dict] = []
    quiet = args.json
    for index, photo in enumerate(args.photos, 1):
        source = Path(photo).expanduser()

        def on_progress(percent: int, message: str, i: int = index, total: int = len(args.photos)) -> None:
            if not quiet:
                print(f"\r[{i}/{total}] {percent:3d}% {message[:60]:<60}", end="", file=sys.stderr,
                      flush=True)

        try:
            info = engine.process_file(
                source, mode=args.mode, models_dir=models_dir,
                output_path=args.output, output_dir=None if args.output else out_dir,
                progress=on_progress, tile_override=args.tile, device=device,
            )
            results.append(info)
            if not quiet:
                print(f"\r[{index}/{len(args.photos)}] Done: {info['output_path']}"
                      + " " * 30, file=sys.stderr, flush=True)
        except Exception as exc:
            errors.append({"input": str(source), "error": str(exc)})
            if not quiet:
                print(f"\r[{index}/{len(args.photos)}] Failed: {source}: {exc}"
                      + " " * 20, file=sys.stderr, flush=True)
    if not quiet:
        print("", file=sys.stderr)
    if args.json:
        print(json.dumps({"results": results, "errors": errors}, indent=2, default=str))
    else:
        for info in results:
            print(info["output_path"])
        for err in errors:
            print(f"failed: {err['input']}: {err['error']}", file=sys.stderr)
    return 0 if not errors else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="camera-restore",
        description="Rebuild fine detail and clarity in photos locally on this computer.",
    )
    parser.add_argument("photos", nargs="*", help="photo files to restore (HEIC, JPEG, PNG, TIFF, WebP)")
    parser.add_argument("--gui", action="store_true", help="open the Camera Restore window")
    parser.add_argument("--mode", choices=("clarity", "restore"), default="clarity",
                        help="clarity = restore + edge-coherent grain-cleaning blend (default)")
    parser.add_argument("--out", dest="out_dir", help="folder for restored copies")
    parser.add_argument("--output", help="exact output path (single photo only)")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--tile", type=int, help="tile size in pixels (multiple of 8)")
    parser.add_argument("--models-dir", help="override the models folder")
    parser.add_argument("--check", action="store_true", help="show setup status and device")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--version", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        print(f"Camera Restore {__version__}")
        return 0
    if args.check:
        return _print_check(args.json)
    if args.gui or not args.photos:
        from . import app

        return app.main()
    return _run_photos(args)


if __name__ == "__main__":
    raise SystemExit(main())
