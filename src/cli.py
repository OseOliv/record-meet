"""Command-line interface for Record Meet."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from typing import TextIO

from config import Settings
from preflight import PreflightReport, PreflightStatus, run_preflight
from runtime import bootstrap_cuda_libraries


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="record-meet",
        description="Local meeting recorder with transcription and speaker diarization.",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default=None,
        help="Inference device (overrides DEVICE from .env).",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Local server bind address (overrides HOST from .env).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Local server port (overrides PORT from .env).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Whisper model name (overrides WHISPER_MODEL from .env).",
    )
    parser.add_argument(
        "--compute-type",
        default=None,
        help="ctranslate2 compute type (overrides WHISPER_COMPUTE_TYPE from .env).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run environment preflight checks and exit.",
    )
    return parser


def _format_status(status: PreflightStatus) -> str:
    return f"[{status.value.upper():5}]"


def _print_summary(settings: Settings, report: PreflightReport, stream: TextIO) -> None:
    print("Record Meet configuration:", file=stream)
    for key, value in settings.public_summary().items():
        print(f"  {key}: {value}", file=stream)

    print("\nPreflight checks:", file=stream)
    for check in report.checks:
        print(f"  {_format_status(check.status)} {check.name}: {check.message}", file=stream)
        if check.hint:
            print(f"          Hint: {check.hint}", file=stream)


def _run_server(settings: Settings) -> int:
    """Create the FastAPI application and run it locally with Uvicorn."""
    import uvicorn

    from web.app import create_app

    app = create_app(settings)
    uvicorn.run(app, host=settings.host, port=settings.port)
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    settings_factory: Callable[[], Settings] = Settings,
    preflight_runner: Callable[[Settings], PreflightReport] = run_preflight,
    cuda_bootstrapper: Callable[[], object] = bootstrap_cuda_libraries,
    server_runner: Callable[[Settings], int] | None = None,
    stream: TextIO | None = None,
) -> int:
    """CLI entrypoint returning process exit code."""
    out = stream or sys.stdout
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        settings = settings_factory().with_overrides(
            device=args.device,
            host=args.host,
            port=args.port,
            whisper_model=args.model,
            whisper_compute_type=args.compute_type,
        )
    except ValueError as exc:
        print(f"Invalid configuration: {exc}", file=sys.stderr)
        return 2

    if settings.device == "cuda":
        cuda_bootstrapper()

    report = preflight_runner(settings)
    _print_summary(settings, report, out)

    if report.has_errors:
        print("\nPreflight failed due to critical error(s).", file=out)
        return 1

    if args.check:
        print("\nPreflight passed.", file=out)
        return 0

    print(
        f"\nPreflight passed. Starting local server at http://{settings.host}:{settings.port}",
        file=out,
    )
    runner = server_runner or _run_server
    return runner(settings)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
