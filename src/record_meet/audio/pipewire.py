"""PipeWire default sink resolution, command building and metadata monitoring."""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import json
import re
import shutil
from collections.abc import Awaitable, Callable
from typing import Any

from record_meet.audio.models import (
    AudioCaptureConfig,
    AudioSinkInfo,
    DefaultSinkNotFoundError,
    PipeWireError,
    PipeWireUnavailableError,
)

SubprocessFactory = Callable[..., Awaitable[asyncio.subprocess.Process]]
SinkResolver = Callable[[], Awaitable[AudioSinkInfo]]
SinkChangeHandler = Callable[[AudioSinkInfo], Awaitable[None] | None]

_WPCTL_ID_RE = re.compile(r"^\s*id\s+(\d+)\s*,")
_WPCTL_PROP_RE = re.compile(r'^\s*\*?\s*([A-Za-z0-9_.-]+)\s*=\s*"(.*)"\s*$')
_WPCTL_UNQUOTED_PROP_RE = re.compile(r"^\s*\*?\s*([A-Za-z0-9_.-]+)\s*=\s*(.+?)\s*$")
_MAX_METADATA_BUFFER_CHARS = 512 * 1024


def parse_wpctl_inspect(output: str) -> AudioSinkInfo:
    """Parse `wpctl inspect @DEFAULT_AUDIO_SINK@` output into an AudioSinkInfo."""
    if not output or not output.strip():
        raise DefaultSinkNotFoundError("wpctl inspect returned empty output.")

    node_id: int | None = None
    props: dict[str, str] = {}

    for line in output.splitlines():
        if node_id is None:
            id_match = _WPCTL_ID_RE.match(line)
            if id_match:
                node_id = int(id_match.group(1))
                continue

        prop_match = _WPCTL_PROP_RE.match(line)
        if prop_match:
            props[prop_match.group(1)] = prop_match.group(2)
            continue

        unquoted_match = _WPCTL_UNQUOTED_PROP_RE.match(line)
        if unquoted_match:
            props[unquoted_match.group(1)] = unquoted_match.group(2)

    media_class = props.get("media.class", "").strip()
    if media_class != "Audio/Sink":
        raise DefaultSinkNotFoundError(
            f"Resolved PipeWire node is not an Audio/Sink (media.class={media_class!r})."
        )

    node_name = props.get("node.name", "").strip()
    if not node_name:
        raise DefaultSinkNotFoundError("wpctl inspect output did not include node.name.")

    description = (
        props.get("node.description", "").strip()
        or props.get("node.nick", "").strip()
        or node_name
    )
    serial = props.get("object.serial", "").strip() or None

    return AudioSinkInfo(
        node_id=node_id,
        serial=serial,
        node_name=node_name,
        description=description,
        media_class="Audio/Sink",
    )


def _extract_sink_name_value(value: Any) -> str | None:
    if isinstance(value, dict):
        name = value.get("name")
        return name.strip() if isinstance(name, str) and name.strip() else None
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        if raw.startswith("{"):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                return None
            if isinstance(parsed, dict):
                name = parsed.get("name")
                return name.strip() if isinstance(name, str) and name.strip() else None
            return None
        return raw
    return None


def extract_default_sink_name_from_metadata_events(
    objects: list[dict[str, Any]],
) -> str | None:
    """Extract the default audio sink name from pw-dump metadata objects."""
    active_sink: str | None = None
    configured_sink: str | None = None

    for obj in objects:
        if not isinstance(obj, dict):
            continue
        if obj.get("type") != "PipeWire:Interface:Metadata":
            continue
        props = obj.get("props")
        if isinstance(props, dict):
            metadata_name = props.get("metadata.name")
            if metadata_name is not None and metadata_name != "default":
                continue

        entries = obj.get("metadata")
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            key = entry.get("key")
            if key == "default.audio.sink":
                extracted = _extract_sink_name_value(entry.get("value"))
                if extracted:
                    active_sink = extracted
            elif key == "default.configured.audio.sink":
                extracted = _extract_sink_name_value(entry.get("value"))
                if extracted:
                    configured_sink = extracted

    return active_sink or configured_sink


def parse_pw_dump_default_sink(raw_json: str) -> AudioSinkInfo:
    """Parse full `pw-dump` JSON output and resolve the active default Audio/Sink."""
    try:
        objects = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise PipeWireError(f"Failed to parse pw-dump JSON output: {exc}") from exc

    if not isinstance(objects, list):
        raise PipeWireError("Unexpected pw-dump JSON structure: expected a JSON array.")

    default_sink_name = extract_default_sink_name_from_metadata_events(objects)
    if not default_sink_name:
        raise DefaultSinkNotFoundError(
            "No default.audio.sink entry found in PipeWire metadata."
        )

    matched_non_sink_class: str | None = None
    for obj in objects:
        if not isinstance(obj, dict) or obj.get("type") != "PipeWire:Interface:Node":
            continue
        info = obj.get("info")
        props = (info.get("props") if isinstance(info, dict) else None) or obj.get("props")
        if not isinstance(props, dict):
            continue

        node_name = str(props.get("node.name", "")).strip()
        if node_name != default_sink_name:
            continue

        media_class = str(props.get("media.class", "")).strip()
        if media_class != "Audio/Sink":
            matched_non_sink_class = media_class
            continue

        raw_id = obj.get("id")
        node_id = int(raw_id) if isinstance(raw_id, int) else None
        raw_serial = props.get("object.serial")
        serial = str(raw_serial).strip() if raw_serial is not None else None
        serial = serial or None
        description = (
            str(props.get("node.description", "")).strip()
            or str(props.get("node.nick", "")).strip()
            or node_name
        )
        return AudioSinkInfo(
            node_id=node_id,
            serial=serial,
            node_name=node_name,
            description=description,
            media_class="Audio/Sink",
        )

    if matched_non_sink_class is not None:
        raise DefaultSinkNotFoundError(
            f"Default target '{default_sink_name}' is not an Audio/Sink "
            f"(media.class={matched_non_sink_class!r})."
        )
    raise DefaultSinkNotFoundError(
        f"Default PipeWire Audio/Sink '{default_sink_name}' was not found among active nodes."
    )


def build_pw_record_command(sink: AudioSinkInfo, config: AudioCaptureConfig) -> list[str]:
    """Build the pw-record CLI invocation for raw s16le stdout capture of a sink monitor."""
    if sink.media_class != "Audio/Sink":
        raise DefaultSinkNotFoundError(
            f"Refusing to capture non-Audio/Sink PipeWire node (media.class={sink.media_class!r})."
        )
    target = sink.target_spec.strip()
    if not target:
        raise ValueError("AudioSinkInfo.target_spec must be a non-empty string.")

    return [
        config.pw_record_bin,
        "--target",
        target,
        "-P",
        '{"stream.capture.sink": true}',
        "--rate",
        str(config.sample_rate),
        "--channels",
        str(config.channels),
        "--format",
        "s16",
        "--latency",
        f"{config.latency_ms}ms",
        "-",
    ]


async def terminate_process(
    process: asyncio.subprocess.Process | None,
    *,
    timeout_s: float = 2.0,
) -> None:
    """Gracefully terminate a subprocess (SIGTERM -> timeout -> SIGKILL -> wait)."""
    if process is None or process.returncode is not None:
        return

    with contextlib.suppress(ProcessLookupError):
        process.terminate()

    try:
        await asyncio.wait_for(process.wait(), timeout=timeout_s)
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
        await process.wait()
    except asyncio.CancelledError:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
        with contextlib.suppress(Exception):
            await asyncio.shield(process.wait())
        raise


async def _run_command_capture(
    cmd: list[str],
    *,
    timeout_s: float,
    create_subprocess_exec: SubprocessFactory,
) -> tuple[int, str, str]:
    try:
        process = await create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise PipeWireUnavailableError(f"Required PipeWire binary not found: {cmd[0]}") from exc
    except OSError as exc:
        raise PipeWireUnavailableError(f"Failed to launch '{cmd[0]}': {exc}") from exc

    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            process.communicate(),
            timeout=timeout_s,
        )
    except TimeoutError as exc:
        await terminate_process(process, timeout_s=1.0)
        raise PipeWireUnavailableError(
            f"Command '{' '.join(cmd)}' timed out after {timeout_s:.1f}s."
        ) from exc
    except asyncio.CancelledError:
        await terminate_process(process, timeout_s=1.0)
        raise

    returncode = process.returncode if process.returncode is not None else -1
    return (
        returncode,
        stdout_bytes.decode("utf-8", errors="replace"),
        stderr_bytes.decode("utf-8", errors="replace").strip(),
    )


async def resolve_default_sink(
    *,
    wpctl_bin: str = "wpctl",
    pw_dump_bin: str = "pw-dump",
    timeout_s: float = 3.0,
    which: Callable[[str], str | None] = shutil.which,
    create_subprocess_exec: SubprocessFactory = asyncio.create_subprocess_exec,
) -> AudioSinkInfo:
    """Resolve the active PipeWire default Audio/Sink via wpctl with pw-dump fallback."""
    wpctl_resolved = which(wpctl_bin)
    pw_dump_resolved = which(pw_dump_bin)

    if wpctl_resolved is None and pw_dump_resolved is None:
        raise PipeWireUnavailableError(
            f"Neither '{wpctl_bin}' nor '{pw_dump_bin}' was found in PATH. "
            "Install WirePlumber/PipeWire utilities to enable system audio capture."
        )

    wpctl_error: Exception | None = None
    if wpctl_resolved is not None:
        try:
            returncode, stdout, stderr = await _run_command_capture(
                [wpctl_bin, "inspect", "@DEFAULT_AUDIO_SINK@"],
                timeout_s=timeout_s,
                create_subprocess_exec=create_subprocess_exec,
            )
            if returncode == 0:
                return parse_wpctl_inspect(stdout)
            wpctl_error = PipeWireUnavailableError(
                f"wpctl inspect failed (exit {returncode}): {stderr or 'no stderr output'}"
            )
        except DefaultSinkNotFoundError as exc:
            wpctl_error = exc
        except PipeWireUnavailableError as exc:
            wpctl_error = exc

    if pw_dump_resolved is not None:
        returncode, stdout, stderr = await _run_command_capture(
            [pw_dump_bin],
            timeout_s=timeout_s,
            create_subprocess_exec=create_subprocess_exec,
        )
        if returncode != 0:
            raise PipeWireUnavailableError(
                f"PipeWire daemon appears unavailable; pw-dump exited with {returncode}: "
                f"{stderr or 'no stderr output'}"
            )
        return parse_pw_dump_default_sink(stdout)

    if isinstance(wpctl_error, PipeWireError):
        raise wpctl_error
    raise PipeWireUnavailableError("Unable to resolve default PipeWire Audio/Sink.")


def _sink_changed(current: AudioSinkInfo, candidate: AudioSinkInfo) -> bool:
    return (
        candidate.node_name != current.node_name
        or candidate.target_spec != current.target_spec
    )


class DefaultSinkMonitor:
    """Monitor PipeWire default Audio/Sink changes via pw-dump metadata + periodic polling."""

    def __init__(
        self,
        *,
        sink_resolver: SinkResolver,
        pw_dump_bin: str = "pw-dump",
        poll_interval_s: float = 1.0,
        stop_timeout_s: float = 2.0,
        which: Callable[[str], str | None] = shutil.which,
        create_subprocess_exec: SubprocessFactory = asyncio.create_subprocess_exec,
    ) -> None:
        self._sink_resolver = sink_resolver
        self._pw_dump_bin = pw_dump_bin
        self._poll_interval_s = poll_interval_s
        self._stop_timeout_s = stop_timeout_s
        self._which = which
        self._create_subprocess_exec = create_subprocess_exec

        self._current_sink: AudioSinkInfo | None = None
        self._on_change: SinkChangeHandler | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._tasks: list[asyncio.Task[None]] = []
        self._stop_event = asyncio.Event()
        self._notify_lock = asyncio.Lock()

    async def start(
        self,
        initial_sink: AudioSinkInfo,
        on_change: SinkChangeHandler,
    ) -> None:
        """Start background monitoring tasks for default sink changes."""
        if self._tasks:
            return
        self._current_sink = initial_sink
        self._on_change = on_change
        self._stop_event.clear()

        if self._which(self._pw_dump_bin) is not None:
            self._tasks.append(
                asyncio.create_task(
                    self._monitor_pw_dump_metadata(),
                    name="pipewire-metadata-monitor",
                )
            )
        self._tasks.append(
            asyncio.create_task(
                self._poll_default_sink(),
                name="pipewire-sink-poller",
            )
        )

    async def stop(self) -> None:
        """Stop monitoring tasks and terminate any pw-dump subprocess cleanly."""
        self._stop_event.set()
        process = self._process
        self._process = None
        await terminate_process(process, timeout_s=self._stop_timeout_s)

        tasks = list(self._tasks)
        self._tasks.clear()
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _notify_if_changed(self, candidate: AudioSinkInfo) -> None:
        async with self._notify_lock:
            if self._stop_event.is_set() or self._current_sink is None:
                return
            if not _sink_changed(self._current_sink, candidate):
                return
            self._current_sink = candidate
            handler = self._on_change

        if handler is not None:
            result = handler(candidate)
            if asyncio.iscoroutine(result) or isinstance(result, Awaitable):
                await result

    async def _handle_metadata_sink_name(self, sink_name: str) -> None:
        current = self._current_sink
        if current is None or sink_name == current.node_name:
            return
        try:
            resolved = await self._sink_resolver()
        except PipeWireError:
            return
        await self._notify_if_changed(resolved)

    async def _monitor_pw_dump_metadata(self) -> None:
        try:
            process = await self._create_subprocess_exec(
                self._pw_dump_bin,
                "-m",
                "-N",
                "Metadata",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except (FileNotFoundError, OSError):
            return

        self._process = process
        decoder = json.JSONDecoder()
        utf8_decoder = codecs.getincrementaldecoder("utf-8")("replace")
        buffer = ""

        try:
            stdout = process.stdout
            if stdout is None:
                return
            while not self._stop_event.is_set():
                chunk = await stdout.read(4096)
                if not chunk:
                    break
                buffer += utf8_decoder.decode(chunk, final=False)
                if len(buffer) > _MAX_METADATA_BUFFER_CHARS:
                    buffer = buffer[-_MAX_METADATA_BUFFER_CHARS:]

                while True:
                    stripped = buffer.lstrip()
                    if not stripped:
                        buffer = ""
                        break
                    if stripped[0] not in "[{":
                        # Resynchronize on the next JSON array after truncation or stray output.
                        next_array = stripped.find("[")
                        if next_array == -1:
                            buffer = ""
                            break
                        stripped = stripped[next_array:]
                    try:
                        decoded, end_index = decoder.raw_decode(stripped)
                    except json.JSONDecodeError:
                        # Incomplete JSON object/array; wait for more stdout bytes.
                        buffer = stripped
                        break

                    buffer = stripped[end_index:]
                    if isinstance(decoded, list):
                        sink_name = extract_default_sink_name_from_metadata_events(decoded)
                        if sink_name:
                            await self._handle_metadata_sink_name(sink_name)
        except asyncio.CancelledError:
            raise
        finally:
            if self._process is process:
                self._process = None
            await terminate_process(process, timeout_s=self._stop_timeout_s)

    async def _poll_default_sink(self) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    await asyncio.wait_for(
                        self._stop_event.wait(),
                        timeout=self._poll_interval_s,
                    )
                    break
                except TimeoutError:
                    pass

                if self._stop_event.is_set():
                    break
                try:
                    resolved = await self._sink_resolver()
                except PipeWireError:
                    continue
                await self._notify_if_changed(resolved)
        except asyncio.CancelledError:
            raise
