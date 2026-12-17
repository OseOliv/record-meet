"""Startup environment preflight checks for Record Meet."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from config import Settings
from runtime import verify_cuda_libraries


class PreflightStatus(StrEnum):
    """Severity level for an individual preflight check."""

    OK = "ok"
    WARN = "warn"
    ERROR = "error"


@dataclass(frozen=True)
class PreflightCheck:
    """Single preflight check outcome."""

    name: str
    status: PreflightStatus
    message: str
    hint: str | None = None


@dataclass(frozen=True)
class PreflightReport:
    """Aggregated result of all preflight checks."""

    checks: tuple[PreflightCheck, ...]

    @property
    def has_errors(self) -> bool:
        return any(check.status == PreflightStatus.ERROR for check in self.checks)

    @property
    def has_warnings(self) -> bool:
        return any(check.status == PreflightStatus.WARN for check in self.checks)

    @property
    def ok(self) -> bool:
        return not self.has_errors


@dataclass(frozen=True)
class CudaProbeResult:
    """Low-level probe results for CUDA runtime availability."""

    torch_available: bool
    torch_device_name: str | None
    ct2_device_count: int
    ct2_compute_types: frozenset[str]
    lib_errors: tuple[str, ...] = ()
    error: str | None = None


def probe_cuda_runtime() -> CudaProbeResult:
    """Inspect real CUDA/cuBLAS/cuDNN availability across torch, ctranslate2 and shared libs."""
    try:
        import ctranslate2
        import torch
    except Exception as exc:  # pragma: no cover - defensive import guard
        return CudaProbeResult(
            torch_available=False,
            torch_device_name=None,
            ct2_device_count=0,
            ct2_compute_types=frozenset(),
            error=f"Failed to import CUDA runtime packages: {exc}",
        )

    try:
        torch_available = bool(torch.cuda.is_available())
    except Exception as exc:
        return CudaProbeResult(
            torch_available=False,
            torch_device_name=None,
            ct2_device_count=0,
            ct2_compute_types=frozenset(),
            error=f"torch CUDA query failed: {exc}",
        )
    torch_device_name: str | None = None
    if torch_available:
        try:
            torch_device_name = torch.cuda.get_device_name(0)
        except Exception:
            torch_device_name = "unknown CUDA device"

    try:
        ct2_device_count = int(ctranslate2.get_cuda_device_count())
    except Exception as exc:
        return CudaProbeResult(
            torch_available=torch_available,
            torch_device_name=torch_device_name,
            ct2_device_count=0,
            ct2_compute_types=frozenset(),
            error=f"ctranslate2 CUDA query failed: {exc}",
        )

    ct2_compute_types: frozenset[str] = frozenset()
    if ct2_device_count > 0:
        try:
            ct2_compute_types = frozenset(ctranslate2.get_supported_compute_types("cuda"))
        except Exception as exc:
            return CudaProbeResult(
                torch_available=torch_available,
                torch_device_name=torch_device_name,
                ct2_device_count=ct2_device_count,
                ct2_compute_types=frozenset(),
                error=f"ctranslate2 compute type query failed: {exc}",
            )

    lib_errors = tuple(verify_cuda_libraries())
    return CudaProbeResult(
        torch_available=torch_available,
        torch_device_name=torch_device_name,
        ct2_device_count=ct2_device_count,
        ct2_compute_types=ct2_compute_types,
        lib_errors=lib_errors,
    )


def _check_pw_record(which: Callable[[str], str | None]) -> PreflightCheck:
    binary = which("pw-record")
    if binary:
        return PreflightCheck(
            name="pw-record",
            status=PreflightStatus.OK,
            message=f"Found pw-record at {binary}",
        )
    return PreflightCheck(
        name="pw-record",
        status=PreflightStatus.WARN,
        message="pw-record not found in PATH; PipeWire audio capture will be unavailable.",
        hint="Install pipewire-utils (or pipewire) so pw-record is available in PATH.",
    )


def _check_device(
    settings: Settings,
    cuda_probe: Callable[[], CudaProbeResult],
) -> PreflightCheck:
    if settings.device == "cpu":
        return PreflightCheck(
            name="device",
            status=PreflightStatus.OK,
            message=(
                f"CPU mode active (model={settings.effective_whisper_model}, "
                f"compute_type={settings.effective_whisper_compute_type}); CUDA not required."
            ),
        )

    result = cuda_probe()
    fallback_hint = "Run with --device cpu to use CPU mode (small/int8)."

    if result.error:
        return PreflightCheck(
            name="device",
            status=PreflightStatus.ERROR,
            message=f"CUDA validation failed: {result.error}",
            hint=fallback_hint,
        )

    issues: list[str] = []
    if not result.torch_available:
        issues.append("torch.cuda.is_available() returned False")
    if result.ct2_device_count <= 0:
        issues.append("ctranslate2 detected 0 CUDA devices")
    if result.lib_errors:
        issues.append(f"CUDA shared library load error ({'; '.join(result.lib_errors)})")

    compute_type = settings.effective_whisper_compute_type
    valid_compute_types = (
        result.ct2_compute_types | {"auto", "default"}
        if result.ct2_compute_types
        else result.ct2_compute_types
    )
    if result.ct2_device_count > 0 and compute_type not in valid_compute_types:
        supported = ", ".join(sorted(result.ct2_compute_types)) or "none"
        issues.append(
            f"compute_type '{compute_type}' not supported by ctranslate2 CUDA "
            f"(supported: {supported})"
        )

    if issues:
        return PreflightCheck(
            name="device",
            status=PreflightStatus.ERROR,
            message=f"CUDA unavailable or misconfigured: {'; '.join(issues)}.",
            hint=fallback_hint,
        )

    gpu_label = result.torch_device_name or "CUDA GPU"
    return PreflightCheck(
        name="device",
        status=PreflightStatus.OK,
        message=(
            f"CUDA ready on {gpu_label} (torch + ctranslate2 + cuBLAS/cuDNN, "
            f"compute_type={compute_type})."
        ),
    )


def _check_hf_token(settings: Settings) -> PreflightCheck:
    if settings.has_hf_token:
        return PreflightCheck(
            name="hf_token",
            status=PreflightStatus.OK,
            message="HF_TOKEN is configured.",
        )
    return PreflightCheck(
        name="hf_token",
        status=PreflightStatus.WARN,
        message="HF_TOKEN is not set; speaker diarization with pyannote.audio will not work.",
        hint=(
            "Set HF_TOKEN in .env (see .env.example) after accepting the license for "
            "pyannote/speaker-diarization-3.1 and pyannote/segmentation-3.0 on Hugging Face."
        ),
    )


def _check_database_url(settings: Settings) -> PreflightCheck:
    if settings.has_database_url:
        return PreflightCheck(
            name="database_url",
            status=PreflightStatus.OK,
            message="DATABASE_URL is configured.",
        )
    return PreflightCheck(
        name="database_url",
        status=PreflightStatus.WARN,
        message="DATABASE_URL is not set; PostgreSQL persistence will remain disabled.",
        hint="Set DATABASE_URL in .env (see .env.example) when enabling storage.",
    )


def run_preflight(
    settings: Settings,
    *,
    which: Callable[[str], str | None] = shutil.which,
    cuda_probe: Callable[[], CudaProbeResult] = probe_cuda_runtime,
) -> PreflightReport:
    """Execute all startup preflight checks and return a structured report."""
    checks = (
        _check_pw_record(which),
        _check_device(settings, cuda_probe),
        _check_hf_token(settings),
        _check_database_url(settings),
    )
    return PreflightReport(checks=checks)
