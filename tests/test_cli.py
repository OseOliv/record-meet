"""Tests for the Record Meet CLI (record_meet.cli)."""

from __future__ import annotations

import io

import pytest

from record_meet.cli import main
from record_meet.config import Settings
from record_meet.preflight import PreflightCheck, PreflightReport, PreflightStatus


def _ok_report(_settings: Settings) -> PreflightReport:
    return PreflightReport(
        checks=(
            PreflightCheck(
                name="pw-record",
                status=PreflightStatus.OK,
                message="Found pw-record",
            ),
            PreflightCheck(
                name="device",
                status=PreflightStatus.OK,
                message="Device ready",
            ),
        )
    )


def _error_report(_settings: Settings) -> PreflightReport:
    return PreflightReport(
        checks=(
            PreflightCheck(
                name="device",
                status=PreflightStatus.ERROR,
                message="CUDA unavailable",
                hint="Run with --device cpu to use CPU mode (small/int8).",
            ),
        )
    )


def test_cli_check_cpu_returns_zero_and_skips_cuda_bootstrap() -> None:
    output = io.StringIO()
    bootstrapped = False

    def mark_bootstrap() -> None:
        nonlocal bootstrapped
        bootstrapped = True

    code = main(
        ["--device", "cpu", "--host", "0.0.0.0", "--port", "9090", "--check"],
        settings_factory=lambda: Settings(_env_file=None),
        preflight_runner=_ok_report,
        cuda_bootstrapper=mark_bootstrap,
        stream=output,
    )

    text = output.getvalue()
    assert code == 0
    assert bootstrapped is False
    assert "device: cpu" in text
    assert "whisper_model: small" in text
    assert "whisper_compute_type: int8" in text
    assert "host: 0.0.0.0" in text
    assert "port: 9090" in text
    assert "Preflight passed." in text


def test_cli_check_cuda_bootstraps_and_returns_nonzero_on_error() -> None:
    output = io.StringIO()
    bootstrapped = False

    def mark_bootstrap() -> None:
        nonlocal bootstrapped
        bootstrapped = True

    code = main(
        ["--device", "cuda", "--model", "medium", "--compute-type", "int8_float16", "--check"],
        settings_factory=lambda: Settings(_env_file=None, hf_token="hf_do_not_print_me"),
        preflight_runner=_error_report,
        cuda_bootstrapper=mark_bootstrap,
        stream=output,
    )

    text = output.getvalue()
    assert code == 1
    assert bootstrapped is True
    assert "whisper_model: medium" in text
    assert "whisper_compute_type: int8_float16" in text
    assert "hf_token: configured" in text
    assert "hf_do_not_print_me" not in text
    assert "--device cpu" in text
    assert "Preflight failed" in text


def test_cli_without_check_flag_returns_zero() -> None:
    output = io.StringIO()
    code = main(
        ["--device", "cpu"],
        settings_factory=lambda: Settings(_env_file=None),
        preflight_runner=_ok_report,
        cuda_bootstrapper=lambda: None,
        stream=output,
    )
    text = output.getvalue()
    assert code == 0
    assert "Preflight passed." in text
    assert "upcoming issues" in text


def test_cli_invalid_port_returns_two_and_writes_stderr(
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = io.StringIO()
    code = main(
        ["--port", "99999", "--check"],
        settings_factory=lambda: Settings(_env_file=None),
        preflight_runner=_ok_report,
        cuda_bootstrapper=lambda: None,
        stream=output,
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "Invalid configuration" in captured.err
