"""Tests for environment preflight checks and CUDA runtime bootstrap."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from config import Settings
from preflight import (
    CudaProbeResult,
    DatabaseProbeResult,
    PreflightStatus,
    probe_cuda_runtime,
    probe_database_connection,
    run_preflight,
)
from runtime import (
    bootstrap_cuda_libraries,
    discover_nvidia_lib_dirs,
    verify_cuda_libraries,
)


def _settings(**kwargs: object) -> Settings:
    return Settings(_env_file=None, **kwargs)


def _ok_cuda_probe() -> CudaProbeResult:
    return CudaProbeResult(
        torch_available=True,
        torch_device_name="NVIDIA GeForce RTX 3060",
        ct2_device_count=1,
        ct2_compute_types=frozenset({"float16", "int8", "float32"}),
        lib_errors=(),
    )


def test_preflight_all_ok_cuda() -> None:
    settings = _settings(
        device="cuda",
        hf_token="hf_test_secret_value",
        database_url="postgresql://localhost:5432/record_meet",
    )
    report = run_preflight(
        settings,
        which=lambda cmd: "/usr/bin/pw-record" if cmd == "pw-record" else None,
        cuda_probe=_ok_cuda_probe,
    )

    assert report.ok is True
    assert report.has_errors is False
    assert report.has_warnings is False
    by_name = {c.name: c for c in report.checks}
    assert by_name["pw-record"].status == PreflightStatus.OK
    assert by_name["device"].status == PreflightStatus.OK
    assert "RTX 3060" in by_name["device"].message
    assert by_name["hf_token"].status == PreflightStatus.OK
    assert "hf_test_secret_value" not in by_name["hf_token"].message
    assert by_name["database_url"].status == PreflightStatus.OK


def test_preflight_missing_pw_record_warns() -> None:
    settings = _settings(device="cpu", hf_token="hf_dummy", database_url="postgresql://x/y")
    report = run_preflight(settings, which=lambda _: None)

    assert report.ok is True
    by_name = {c.name: c for c in report.checks}
    assert by_name["pw-record"].status == PreflightStatus.WARN
    assert "pw-record" in by_name["pw-record"].message


def test_preflight_cuda_failure_suggests_cpu_flag() -> None:
    settings = _settings(device="cuda")

    def failing_probe() -> CudaProbeResult:
        return CudaProbeResult(
            torch_available=False,
            torch_device_name=None,
            ct2_device_count=0,
            ct2_compute_types=frozenset(),
            lib_errors=("libcudnn_ops.so.9: cannot open shared object file",),
        )

    report = run_preflight(
        settings,
        which=lambda _: "/usr/bin/pw-record",
        cuda_probe=failing_probe,
    )

    assert report.ok is False
    assert report.has_errors is True
    device_check = next(c for c in report.checks if c.name == "device")
    assert device_check.status == PreflightStatus.ERROR
    assert "libcudnn_ops.so.9" in device_check.message
    assert device_check.hint is not None
    assert "--device cpu" in device_check.hint


def test_preflight_cuda_unsupported_compute_type_errors() -> None:
    settings = _settings(device="cuda", whisper_compute_type="float16")

    def limited_probe() -> CudaProbeResult:
        return CudaProbeResult(
            torch_available=True,
            torch_device_name="Old GPU",
            ct2_device_count=1,
            ct2_compute_types=frozenset({"float32"}),
            lib_errors=(),
        )

    report = run_preflight(
        settings,
        which=lambda _: "/usr/bin/pw-record",
        cuda_probe=limited_probe,
    )

    assert report.has_errors is True
    device_check = next(c for c in report.checks if c.name == "device")
    assert device_check.status == PreflightStatus.ERROR
    assert "float16" in device_check.message
    assert device_check.hint is not None
    assert "--device cpu" in device_check.hint


def test_preflight_cpu_mode_skips_cuda_probe() -> None:
    called = False

    def fail_if_called() -> CudaProbeResult:
        nonlocal called
        called = True
        raise AssertionError("CUDA probe should not run in CPU mode")

    settings = _settings(device="cpu")
    report = run_preflight(
        settings,
        which=lambda _: "/usr/bin/pw-record",
        cuda_probe=fail_if_called,
    )

    assert called is False
    assert report.ok is True
    device_check = next(c for c in report.checks if c.name == "device")
    assert device_check.status == PreflightStatus.OK
    assert "CPU mode active" in device_check.message


def test_preflight_missing_hf_token_and_database_url_warn_without_blocking() -> None:
    settings = _settings(device="cpu", hf_token=None, database_url=None)
    report = run_preflight(settings, which=lambda _: "/usr/bin/pw-record")

    assert report.ok is True
    assert report.has_warnings is True
    by_name = {c.name: c for c in report.checks}

    hf_check = by_name["hf_token"]
    assert hf_check.status == PreflightStatus.WARN
    assert hf_check.hint is not None
    assert "pyannote/speaker-diarization-3.1" in hf_check.hint
    assert "pyannote/segmentation-3.0" in hf_check.hint
    assert ".env.example" in hf_check.hint

    db_check = by_name["database_url"]
    assert db_check.status == PreflightStatus.WARN


def test_bootstrap_cuda_libraries_preloads_in_priority_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cublas_dir = tmp_path / "cublas" / "lib"
    cudnn_dir = tmp_path / "cudnn" / "lib"
    cublas_dir.mkdir(parents=True)
    cudnn_dir.mkdir(parents=True)

    for name in ("libcublas.so.12", "libcublasLt.so.12"):
        (cublas_dir / name).write_bytes(b"")
    for name in ("libcudnn_cnn.so.9", "libcudnn.so.9", "libcudnn_ops.so.9", "libcudnn_adv.so.9"):
        (cudnn_dir / name).write_bytes(b"")

    monkeypatch.setenv("LD_LIBRARY_PATH", "/existing/path")
    loaded: list[str] = []

    result = bootstrap_cuda_libraries(
        lib_dirs=[cublas_dir, cudnn_dir],
        loader=lambda path: loaded.append(Path(path).name),
    )

    assert result.errors == ()
    assert loaded[:5] == [
        "libcublasLt.so.12",
        "libcublas.so.12",
        "libcudnn.so.9",
        "libcudnn_ops.so.9",
        "libcudnn_cnn.so.9",
    ]
    assert "libcudnn_adv.so.9" in loaded
    ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    assert str(cublas_dir) in ld_path
    assert str(cudnn_dir) in ld_path


def test_verify_cuda_libraries_reports_missing() -> None:
    def fake_loader(name: str) -> None:
        if name == "libcudnn_ops.so.9":
            raise OSError("not found")

    failures = verify_cuda_libraries(
        required_libs=("libcublas.so.12", "libcudnn_ops.so.9"),
        loader=fake_loader,
    )
    assert len(failures) == 1
    assert "libcudnn_ops.so.9" in failures[0]


def test_discover_nvidia_lib_dirs_missing_parent_namespace_returns_empty() -> None:
    assert discover_nvidia_lib_dirs(("nonexistent_pkg.subpkg",)) == []


@pytest.mark.parametrize("compute_type", ["auto", "default"])
def test_preflight_cuda_accepts_auto_and_default_compute_type(compute_type: str) -> None:
    settings = _settings(device="cuda", whisper_compute_type=compute_type)
    report = run_preflight(
        settings,
        which=lambda _: "/usr/bin/pw-record",
        cuda_probe=_ok_cuda_probe,
    )
    device_check = next(c for c in report.checks if c.name == "device")
    assert report.ok is True
    assert device_check.status == PreflightStatus.OK


def test_probe_cuda_runtime_handles_torch_is_available_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    def broken_is_available() -> bool:
        raise RuntimeError("driver error")

    monkeypatch.setattr(torch.cuda, "is_available", broken_is_available)
    result = probe_cuda_runtime()
    assert result.torch_available is False
    assert result.error is not None
    assert "driver error" in result.error


@pytest.mark.parametrize(
    "bad_url",
    [
        "sqlite:///tmp/record_meet.db",
        "postgresql+asyncpg://rm:SecretPass99@127.0.0.1:5432/record_meet",
    ],
)
def test_preflight_invalid_database_url_errors_without_leaking_password(bad_url: str) -> None:
    settings = _settings(device="cpu", database_url=bad_url)
    report = run_preflight(settings, which=lambda _: "/usr/bin/pw-record")

    assert report.ok is False
    db_check = next(c for c in report.checks if c.name == "database_url")
    assert db_check.status == PreflightStatus.ERROR
    assert "SecretPass99" not in db_check.message


def test_preflight_optional_db_probe_reports_reachable_and_unreachable() -> None:
    secret = "HiddenDbSecret123"
    settings = _settings(
        device="cpu",
        database_url=f"postgresql://rm:{secret}@127.0.0.1:5432/record_meet",
    )

    ok_report = run_preflight(
        settings,
        which=lambda _: "/usr/bin/pw-record",
        db_probe=lambda _: DatabaseProbeResult(
            reachable=True,
            safe_url="postgresql+psycopg://rm:***@127.0.0.1:5432/record_meet",
        ),
    )
    ok_check = next(c for c in ok_report.checks if c.name == "database_url")
    assert ok_report.ok is True
    assert ok_check.status == PreflightStatus.OK
    assert secret not in ok_check.message

    fail_report = run_preflight(
        settings,
        which=lambda _: "/usr/bin/pw-record",
        db_probe=lambda _: DatabaseProbeResult(
            reachable=False,
            safe_url="postgresql+psycopg://rm:***@127.0.0.1:5432/record_meet",
            error=f"connection refused for {secret}",
        ),
    )
    fail_check = next(c for c in fail_report.checks if c.name == "database_url")
    assert fail_report.ok is False
    assert fail_check.status == PreflightStatus.ERROR
    assert secret not in fail_check.message
    assert fail_check.hint is not None


def test_probe_database_connection_returns_error_when_unconfigured() -> None:
    settings = _settings(device="cpu", database_url=None)
    result = probe_database_connection(settings)
    assert result.reachable is False
    assert result.safe_url is None
    assert result.error is not None
