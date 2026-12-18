"""Continuous asynchronous PipeWire audio capture with device-switch resilience."""

from __future__ import annotations

import asyncio
import contextlib
import shutil
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from types import TracebackType
from typing import Literal

from audio.models import (
    AudioCaptureConfig,
    AudioChunk,
    AudioNodeInfo,
    AudioSinkInfo,
    AudioSourceInfo,
    PipeWireError,
    PipeWireUnavailableError,
)
from audio.pipewire import (
    DefaultSinkMonitor,
    DefaultSourceMonitor,
    SinkResolver,
    SourceResolver,
    SubprocessFactory,
    _DefaultNodeMonitor,
    build_pw_record_command,
    build_pw_record_source_command,
    resolve_default_sink,
    resolve_default_source,
    terminate_process,
)
from audio.wav_writer import WavStreamWriter

SinkSwitchCallback = Callable[[AudioSinkInfo, AudioSinkInfo], Awaitable[None] | None]
SourceSwitchCallback = Callable[[AudioSourceInfo, AudioSourceInfo], Awaitable[None] | None]
MonitorFactory = Callable[[SinkResolver], DefaultSinkMonitor]
SourceMonitorFactory = Callable[[SourceResolver], DefaultSourceMonitor]

_MAX_STDERR_BYTES = 16 * 1024
_STARTUP_PROBE_DELAY_S = 0.05


class _BasePipeWireCapture[NodeT: AudioNodeInfo]:
    """Shared continuous PipeWire raw PCM capture loop with hot-swap and restart support."""

    _source_kind: Literal["sink", "source"]
    _node_label: str

    def __init__(
        self,
        config: AudioCaptureConfig | None = None,
        *,
        on_node_change: Callable[[NodeT, NodeT], Awaitable[None] | None] | None = None,
        create_subprocess_exec: SubprocessFactory = asyncio.create_subprocess_exec,
        which: Callable[[str], str | None] = shutil.which,
        max_restart_attempts: int = 3,
        restart_backoff_s: float = 0.25,
        session_start_monotonic: float | None = None,
    ) -> None:
        if max_restart_attempts < 0:
            raise ValueError(f"max_restart_attempts must be >= 0, got {max_restart_attempts}")
        if restart_backoff_s < 0:
            raise ValueError(f"restart_backoff_s must be >= 0, got {restart_backoff_s}")

        self._config = config or AudioCaptureConfig()
        self._on_node_change = on_node_change
        self._create_subprocess_exec = create_subprocess_exec
        self._which = which
        self._max_restart_attempts = max_restart_attempts
        self._restart_backoff_s = restart_backoff_s
        self._session_start_monotonic = session_start_monotonic

        self._running = False
        self._stop_event = asyncio.Event()
        self._stop_lock = asyncio.Lock()
        self._switch_event = asyncio.Event()
        self._pending_node: NodeT | None = None
        self._current_node: NodeT | None = None

        self._process: asyncio.subprocess.Process | None = None
        self._stderr_buffer = bytearray()
        self._stderr_task: asyncio.Task[None] | None = None
        self._monitor: _DefaultNodeMonitor[NodeT] | None = None
        self._wav_writer: WavStreamWriter | None = None

        self._pcm_buffer = bytearray()
        self._sequence = 0
        self._total_frames_emitted = 0
        self._stream_base_timestamp_s = 0.0
        self._stream_frames_since_anchor = 0
        self._last_emitted_end_s = 0.0
        self._needs_clock_anchor = True

    @property
    def config(self) -> AudioCaptureConfig:
        """Return the active capture configuration."""
        return self._config

    @property
    def is_running(self) -> bool:
        """Return True while capture is active."""
        return self._running

    @property
    def wav_writer(self) -> WavStreamWriter | None:
        """Return the active WavStreamWriter when WAV recording is enabled."""
        return self._wav_writer

    def set_session_start_monotonic(self, value: float | None) -> None:
        """Anchor chunk timestamps to a shared session monotonic clock (or None for frame clock)."""
        self._session_start_monotonic = value
        self._needs_clock_anchor = True

    async def _resolve_node(self) -> NodeT:
        raise NotImplementedError

    def _build_command(self, node: NodeT) -> list[str]:
        raise NotImplementedError

    def _build_monitor(self) -> _DefaultNodeMonitor[NodeT]:
        raise NotImplementedError

    async def _start_monitor(
        self,
        monitor: _DefaultNodeMonitor[NodeT],
        initial_node: NodeT,
    ) -> None:
        raise NotImplementedError

    async def _drain_stderr(
        self,
        process: asyncio.subprocess.Process,
        target_buffer: bytearray,
    ) -> None:
        stderr = process.stderr
        if stderr is None:
            return
        try:
            while True:
                data = await stderr.read(1024)
                if not data:
                    break
                target_buffer.extend(data)
                if len(target_buffer) > _MAX_STDERR_BYTES:
                    del target_buffer[: len(target_buffer) - _MAX_STDERR_BYTES]
        except asyncio.CancelledError:
            raise

    async def _spawn_pw_record(self, node: NodeT) -> asyncio.subprocess.Process:
        cmd = self._build_command(node)
        try:
            process = await self._create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise PipeWireUnavailableError(
                f"pw-record binary not found: '{self._config.pw_record_bin}'."
            ) from exc
        except OSError as exc:
            raise PipeWireUnavailableError(
                f"Failed to launch pw-record ('{self._config.pw_record_bin}'): {exc}"
            ) from exc

        stderr_buffer = bytearray()
        stderr_task = asyncio.create_task(
            self._drain_stderr(process, stderr_buffer),
            name=f"pw-record-{self._source_kind}-stderr-drain",
        )

        # Brief probe to catch immediate startup errors (e.g. PipeWire down or invalid target).
        probe_delay = min(_STARTUP_PROBE_DELAY_S, self._config.startup_timeout_s)
        try:
            try:
                await asyncio.wait_for(process.wait(), timeout=probe_delay)
            except TimeoutError:
                self._process = process
                self._stderr_buffer = stderr_buffer
                self._stderr_task = stderr_task
                return process

            stderr_text = await self._collect_stderr(stderr_task, stderr_buffer)
            returncode = process.returncode
            raise PipeWireError(
                f"pw-record failed to start on {self._node_label} '{node.node_name}' "
                f"(exit {returncode}): {stderr_text or 'no stderr output'}"
            )
        except BaseException:
            await terminate_process(process, timeout_s=self._config.stop_timeout_s)
            if not stderr_task.done():
                stderr_task.cancel()
            with contextlib.suppress(BaseException):
                await stderr_task
            raise

    async def _collect_stderr(
        self,
        stderr_task: asyncio.Task[None] | None,
        stderr_buffer: bytearray,
    ) -> str:
        if stderr_task is not None:
            if not stderr_task.done():
                try:
                    await asyncio.wait_for(stderr_task, timeout=0.5)
                except TimeoutError:
                    stderr_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await stderr_task
                except asyncio.CancelledError:
                    raise
            else:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    stderr_task.result()
        return stderr_buffer.decode("utf-8", errors="replace").strip()

    async def _stop_current_process(self) -> str:
        process = self._process
        stderr_task = self._stderr_task
        stderr_buffer = self._stderr_buffer
        self._process = None
        self._stderr_task = None

        await terminate_process(process, timeout_s=self._config.stop_timeout_s)
        return await self._collect_stderr(stderr_task, stderr_buffer)

    async def _handle_node_change(self, new_node: NodeT) -> None:
        if self._stop_event.is_set() or not self._running:
            return
        current = self._current_node
        if (
            current is not None
            and new_node.node_name == current.node_name
            and new_node.target_spec == current.target_spec
        ):
            return
        self._pending_node = new_node
        self._switch_event.set()
        # Terminate current pw-record so an idle/suspended node unblocks stdout.read().
        await terminate_process(self._process, timeout_s=self._config.stop_timeout_s)

    async def _notify_node_switch(
        self,
        old_node: NodeT | None,
        new_node: NodeT,
    ) -> None:
        if self._on_node_change is None or old_node is None:
            return
        result = self._on_node_change(old_node, new_node)
        if asyncio.iscoroutine(result) or isinstance(result, Awaitable):
            await result

    def _discard_unaligned_tail(self) -> None:
        remainder = len(self._pcm_buffer) % self._config.frame_size
        if remainder:
            del self._pcm_buffer[-remainder:]

    async def _flush_pending_wav_frames(self) -> None:
        if self._wav_writer is None or self._wav_writer.is_closed:
            self._pcm_buffer.clear()
            return
        self._discard_unaligned_tail()
        if not self._pcm_buffer:
            return
        pending = bytes(self._pcm_buffer)
        self._pcm_buffer.clear()
        await asyncio.to_thread(self._wav_writer.write, pending)

    def _next_chunk_timestamp_s(self, frames_per_chunk: int, chunk_duration_s: float) -> float:
        if self._session_start_monotonic is None:
            return self._total_frames_emitted / self._config.sample_rate

        if self._needs_clock_anchor:
            elapsed_s = max(0.0, time.monotonic() - self._session_start_monotonic)
            self._stream_base_timestamp_s = max(self._last_emitted_end_s, elapsed_s)
            self._stream_frames_since_anchor = 0
            self._needs_clock_anchor = False

        timestamp_s = self._stream_base_timestamp_s + (
            self._stream_frames_since_anchor / self._config.sample_rate
        )
        self._stream_frames_since_anchor += frames_per_chunk
        self._last_emitted_end_s = timestamp_s + chunk_duration_s
        return timestamp_s

    async def start(self) -> None:
        """Resolve the default PipeWire node, start pw-record, WAV writer and monitor."""
        if self._running:
            return

        if self._which(self._config.pw_record_bin) is None:
            raise PipeWireUnavailableError(
                f"pw-record binary not found in PATH: '{self._config.pw_record_bin}'."
            )

        self._stop_event.clear()
        self._switch_event.clear()
        self._pending_node = None
        self._pcm_buffer.clear()
        self._sequence = 0
        self._total_frames_emitted = 0
        self._stream_base_timestamp_s = 0.0
        self._stream_frames_since_anchor = 0
        self._last_emitted_end_s = 0.0
        self._needs_clock_anchor = True

        try:
            node = await self._resolve_node()
            self._current_node = node

            if self._config.wav_path is not None:
                self._wav_writer = WavStreamWriter(
                    self._config.wav_path,
                    sample_rate=self._config.sample_rate,
                    channels=self._config.channels,
                    sample_width=self._config.sample_width,
                )

            await self._spawn_pw_record(node)
            self._running = True

            self._monitor = self._build_monitor()
            await self._start_monitor(self._monitor, node)
        except BaseException:
            await self.stop()
            raise

    async def stop(self) -> None:
        """Stop capture, terminate subprocesses and finalize WAV output (idempotent)."""
        self._stop_event.set()
        self._running = False

        async with self._stop_lock:
            try:
                monitor = self._monitor
                self._monitor = None
                if monitor is not None:
                    await monitor.stop()
            finally:
                try:
                    await self._stop_current_process()
                finally:
                    try:
                        await self._flush_pending_wav_frames()
                    finally:
                        writer = self._wav_writer
                        if writer is not None and not writer.is_closed:
                            writer.close()

    async def _switch_to_node(self, new_node: NodeT) -> None:
        old_node = self._current_node
        await self._stop_current_process()
        self._discard_unaligned_tail()
        await self._spawn_pw_record(new_node)
        self._current_node = new_node
        self._needs_clock_anchor = True
        await self._notify_node_switch(old_node, new_node)

    async def _wait_backoff(self) -> bool:
        """Sleep for restart_backoff_s; return False if stop() was requested."""
        if self._restart_backoff_s <= 0:
            return not self._stop_event.is_set()
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=self._restart_backoff_s)
            return False
        except TimeoutError:
            return True

    async def chunks(self) -> AsyncIterator[AudioChunk]:
        """Yield fixed-duration, frame-aligned AudioChunk instances continuously."""
        started_here = False
        if not self._running:
            await self.start()
            started_here = True

        chunk_bytes_size = self._config.bytes_per_chunk
        frames_per_chunk = self._config.frames_per_chunk
        chunk_duration_s = frames_per_chunk / self._config.sample_rate
        restart_attempts = 0

        try:
            while not self._stop_event.is_set():
                if self._switch_event.is_set() or self._pending_node is not None:
                    self._switch_event.clear()
                    new_node = self._pending_node
                    self._pending_node = None
                    if new_node is not None:
                        await self._switch_to_node(new_node)
                        restart_attempts = 0
                        continue

                process = self._process
                if process is None or process.stdout is None:
                    break

                data = await process.stdout.read(chunk_bytes_size)
                if data:
                    restart_attempts = 0
                    self._pcm_buffer.extend(data)
                    while len(self._pcm_buffer) >= chunk_bytes_size:
                        chunk_payload = bytes(self._pcm_buffer[:chunk_bytes_size])
                        del self._pcm_buffer[:chunk_bytes_size]

                        if self._wav_writer is not None and not self._wav_writer.is_closed:
                            await asyncio.to_thread(self._wav_writer.write, chunk_payload)

                        timestamp_s = self._next_chunk_timestamp_s(
                            frames_per_chunk,
                            chunk_duration_s,
                        )
                        node_name = (
                            self._current_node.node_name if self._current_node else "unknown"
                        )
                        chunk = AudioChunk(
                            pcm_s16le=chunk_payload,
                            sample_rate=self._config.sample_rate,
                            channels=self._config.channels,
                            sample_width=self._config.sample_width,
                            sequence=self._sequence,
                            timestamp_s=timestamp_s,
                            duration_s=chunk_duration_s,
                            sink_name=node_name,
                            source_kind=self._source_kind,
                        )
                        self._sequence += 1
                        self._total_frames_emitted += frames_per_chunk
                        yield chunk
                    continue

                if self._stop_event.is_set():
                    break

                if self._switch_event.is_set() or self._pending_node is not None:
                    continue

                await process.wait()
                returncode = process.returncode
                stderr_text = await self._stop_current_process()
                if self._stop_event.is_set():
                    break

                restart_attempts += 1
                if restart_attempts > self._max_restart_attempts:
                    raise PipeWireError(
                        f"pw-record exited unexpectedly (exit {returncode}) after "
                        f"{self._max_restart_attempts} restart attempts: "
                        f"{stderr_text or 'no stderr output'}"
                    )

                if not await self._wait_backoff():
                    break

                old_node = self._current_node
                self._discard_unaligned_tail()
                new_node = await self._resolve_node()
                await self._spawn_pw_record(new_node)
                self._current_node = new_node
                self._needs_clock_anchor = True
                if old_node is not None and new_node.node_name != old_node.node_name:
                    await self._notify_node_switch(old_node, new_node)
        finally:
            if started_here:
                await self.stop()

    def __aiter__(self) -> AsyncIterator[AudioChunk]:
        return self.chunks()


class PipeWireAudioCapture(_BasePipeWireCapture[AudioSinkInfo]):
    """Capture continuous raw PCM audio from the PipeWire default Audio/Sink monitor."""

    _source_kind: Literal["sink", "source"] = "sink"
    _node_label = "sink"

    def __init__(
        self,
        config: AudioCaptureConfig | None = None,
        *,
        on_sink_change: SinkSwitchCallback | None = None,
        sink_resolver: SinkResolver | None = None,
        create_subprocess_exec: SubprocessFactory = asyncio.create_subprocess_exec,
        which: Callable[[str], str | None] = shutil.which,
        monitor_factory: MonitorFactory | None = None,
        max_restart_attempts: int = 3,
        restart_backoff_s: float = 0.25,
        session_start_monotonic: float | None = None,
    ) -> None:
        super().__init__(
            config,
            on_node_change=on_sink_change,
            create_subprocess_exec=create_subprocess_exec,
            which=which,
            max_restart_attempts=max_restart_attempts,
            restart_backoff_s=restart_backoff_s,
            session_start_monotonic=session_start_monotonic,
        )
        self._sink_resolver = sink_resolver
        self._monitor_factory = monitor_factory

    @property
    def current_sink(self) -> AudioSinkInfo | None:
        """Return the currently captured PipeWire Audio/Sink, if started."""
        return self._current_node

    async def _resolve_node(self) -> AudioSinkInfo:
        if self._sink_resolver is not None:
            return await self._sink_resolver()
        return await resolve_default_sink(
            wpctl_bin=self._config.wpctl_bin,
            pw_dump_bin=self._config.pw_dump_bin,
            timeout_s=self._config.startup_timeout_s,
            which=self._which,
            create_subprocess_exec=self._create_subprocess_exec,
        )

    def _build_command(self, node: AudioSinkInfo) -> list[str]:
        return build_pw_record_command(node, self._config)

    def _build_monitor(self) -> DefaultSinkMonitor:
        if self._monitor_factory is not None:
            return self._monitor_factory(self._resolve_node)
        return DefaultSinkMonitor(
            sink_resolver=self._resolve_node,
            pw_dump_bin=self._config.pw_dump_bin,
            poll_interval_s=self._config.sink_poll_interval_s,
            stop_timeout_s=self._config.stop_timeout_s,
            which=self._which,
            create_subprocess_exec=self._create_subprocess_exec,
        )

    async def _start_monitor(
        self,
        monitor: _DefaultNodeMonitor[AudioSinkInfo],
        initial_node: AudioSinkInfo,
    ) -> None:
        assert isinstance(monitor, DefaultSinkMonitor)
        await monitor.start(initial_node, self._handle_node_change)

    async def __aenter__(self) -> PipeWireAudioCapture:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.stop()


class PipeWireSourceCapture(_BasePipeWireCapture[AudioSourceInfo]):
    """Capture continuous raw PCM audio from the PipeWire default Audio/Source (microphone)."""

    _source_kind: Literal["sink", "source"] = "source"
    _node_label = "source"

    def __init__(
        self,
        config: AudioCaptureConfig | None = None,
        *,
        on_source_change: SourceSwitchCallback | None = None,
        source_resolver: SourceResolver | None = None,
        create_subprocess_exec: SubprocessFactory = asyncio.create_subprocess_exec,
        which: Callable[[str], str | None] = shutil.which,
        source_monitor_factory: SourceMonitorFactory | None = None,
        max_restart_attempts: int = 3,
        restart_backoff_s: float = 0.25,
        session_start_monotonic: float | None = None,
    ) -> None:
        super().__init__(
            config,
            on_node_change=on_source_change,
            create_subprocess_exec=create_subprocess_exec,
            which=which,
            max_restart_attempts=max_restart_attempts,
            restart_backoff_s=restart_backoff_s,
            session_start_monotonic=session_start_monotonic,
        )
        self._source_resolver = source_resolver
        self._source_monitor_factory = source_monitor_factory

    @property
    def current_source(self) -> AudioSourceInfo | None:
        """Return the currently captured PipeWire Audio/Source, if started."""
        return self._current_node

    async def _resolve_node(self) -> AudioSourceInfo:
        if self._source_resolver is not None:
            return await self._source_resolver()
        return await resolve_default_source(
            wpctl_bin=self._config.wpctl_bin,
            pw_dump_bin=self._config.pw_dump_bin,
            timeout_s=self._config.startup_timeout_s,
            which=self._which,
            create_subprocess_exec=self._create_subprocess_exec,
        )

    def _build_command(self, node: AudioSourceInfo) -> list[str]:
        return build_pw_record_source_command(node, self._config)

    def _build_monitor(self) -> DefaultSourceMonitor:
        if self._source_monitor_factory is not None:
            return self._source_monitor_factory(self._resolve_node)
        return DefaultSourceMonitor(
            source_resolver=self._resolve_node,
            pw_dump_bin=self._config.pw_dump_bin,
            poll_interval_s=self._config.sink_poll_interval_s,
            stop_timeout_s=self._config.stop_timeout_s,
            which=self._which,
            create_subprocess_exec=self._create_subprocess_exec,
        )

    async def _start_monitor(
        self,
        monitor: _DefaultNodeMonitor[AudioSourceInfo],
        initial_node: AudioSourceInfo,
    ) -> None:
        assert isinstance(monitor, DefaultSourceMonitor)
        await monitor.start(initial_node, self._handle_node_change)

    async def __aenter__(self) -> PipeWireSourceCapture:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.stop()
