"""Unit and real PipeWire integration tests for PipeWireAudioCapture."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from audio.capture import PipeWireAudioCapture, PipeWireSourceCapture
from audio.models import (
    AudioCaptureConfig,
    AudioChunk,
    AudioSinkInfo,
    AudioSourceInfo,
    PipeWireError,
    PipeWireUnavailableError,
)
from audio.pipewire import DefaultSinkMonitor, DefaultSourceMonitor, resolve_default_sink


class _FakePipeStream:
    def __init__(
        self,
        chunks: list[bytes] | None = None,
        *,
        close_when_empty: bool = False,
    ) -> None:
        self._queue: asyncio.Queue[bytes] = asyncio.Queue()
        for chunk in chunks or []:
            self._queue.put_nowait(chunk)
        if close_when_empty:
            self._queue.put_nowait(b"")

    def feed(self, data: bytes) -> None:
        self._queue.put_nowait(data)

    def close(self) -> None:
        self._queue.put_nowait(b"")

    async def read(self, _n: int = -1) -> bytes:
        return await self._queue.get()


class _FakePwRecordProcess:
    def __init__(
        self,
        cmd: tuple[str, ...],
        *,
        stdout_chunks: list[bytes] | None = None,
        stderr_chunks: list[bytes] | None = None,
        immediate_exit_code: int | None = None,
        close_stdout_when_empty: bool = False,
    ) -> None:
        self.cmd = cmd
        self.returncode: int | None = immediate_exit_code
        self.terminated = False
        self.killed = False
        self._wait_event = asyncio.Event()
        if immediate_exit_code is not None:
            self._wait_event.set()
        self.stdout = _FakePipeStream(
            stdout_chunks,
            close_when_empty=close_stdout_when_empty or immediate_exit_code is not None,
        )
        self.stderr = _FakePipeStream(
            stderr_chunks,
            close_when_empty=immediate_exit_code is not None,
        )

    def crash(self, exit_code: int = 1, stderr_msg: bytes = b"stream broken") -> None:
        self.stderr.feed(stderr_msg)
        self.stderr.close()
        self.returncode = exit_code
        self.stdout.close()
        self._wait_event.set()

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15
        self.stdout.close()
        self.stderr.close()
        self._wait_event.set()

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9
        self.stdout.close()
        self.stderr.close()
        self._wait_event.set()

    async def wait(self) -> int:
        await self._wait_event.wait()
        return self.returncode if self.returncode is not None else 0


class _ManualSinkMonitor(DefaultSinkMonitor):
    """Test double that lets tests trigger sink change callbacks deterministically."""

    def __init__(self, sink_resolver: Any) -> None:
        super().__init__(sink_resolver=sink_resolver, which=lambda _name: None)
        self.stopped = False
        self._handler: Any = None

    async def start(self, initial_sink: AudioSinkInfo, on_change: Any) -> None:
        self._current_sink = initial_sink
        self._handler = on_change

    async def stop(self) -> None:
        self.stopped = True

    async def trigger_change(self, new_sink: AudioSinkInfo) -> None:
        if self._handler is not None:
            result = self._handler(new_sink)
            if asyncio.iscoroutine(result):
                await result


def _make_pcm_frame_pattern(num_frames: int, *, fill_byte: int) -> bytes:
    return bytes([fill_byte, 0, fill_byte, 0]) * num_frames


def test_capture_slices_fragmented_reads_and_writes_valid_wav(tmp_path: Path) -> None:
    wav_path = tmp_path / "capture.wav"
    config = AudioCaptureConfig(chunk_duration_ms=200, wav_path=wav_path)
    sink = AudioSinkInfo(node_id=10, serial="10", node_name="sink.main", description="Main")

    async def run() -> None:
        total_frames = config.frames_per_chunk * 2 + 100
        raw_pcm = _make_pcm_frame_pattern(total_frames, fill_byte=0x11)
        # Deliberately feed irregular read sizes that don't align with chunk boundaries.
        fragments = [raw_pcm[:10001], raw_pcm[10001:50003], raw_pcm[50003:]]
        proc = _FakePwRecordProcess(
            ("pw-record",),
            stdout_chunks=fragments,
            close_stdout_when_empty=False,
        )

        async def fake_exec(*cmd: str, **_kwargs: Any) -> _FakePwRecordProcess:
            proc.cmd = cmd
            return proc

        async def resolver() -> AudioSinkInfo:
            return sink

        capture = PipeWireAudioCapture(
            config,
            sink_resolver=resolver,
            create_subprocess_exec=fake_exec,  # type: ignore[arg-type]
            which=lambda _name: "/usr/bin/pw-record",
            monitor_factory=_ManualSinkMonitor,
        )

        emitted: list[AudioChunk] = []
        async with capture:
            async for chunk in capture:
                emitted.append(chunk)
                if len(emitted) == 2:
                    break

        assert len(emitted) == 2
        assert emitted[0].sequence == 0
        assert emitted[0].timestamp_s == pytest.approx(0.0)
        assert emitted[0].duration_s == pytest.approx(0.2)
        assert len(emitted[0].pcm_s16le) == config.bytes_per_chunk
        assert emitted[1].sequence == 1
        assert emitted[1].timestamp_s == pytest.approx(0.2)
        assert emitted[1].sink_name == "sink.main"
        assert proc.terminated

        # WAV should contain both full chunks plus the remaining 100 aligned frames flushed on stop.
        with wave.open(str(wav_path), "rb") as reader:
            assert reader.getnchannels() == 2
            assert reader.getsampwidth() == 2
            assert reader.getframerate() == 48000
            assert reader.getnframes() == total_frames

    asyncio.run(run())


def test_capture_handles_mid_stream_sink_switch_transparently(tmp_path: Path) -> None:
    wav_path = tmp_path / "switched.wav"
    config = AudioCaptureConfig(chunk_duration_ms=200, wav_path=wav_path)
    sink_a = AudioSinkInfo(node_id=1, serial="101", node_name="sink.speakers", description="Spk")
    sink_b = AudioSinkInfo(node_id=2, serial="202", node_name="sink.headset", description="BT")

    async def run() -> None:
        chunk_a = _make_pcm_frame_pattern(config.frames_per_chunk, fill_byte=0x22)
        # Append 3 stray unaligned bytes to simulate abrupt truncation when switching sinks.
        proc_a = _FakePwRecordProcess(("pw-record",), stdout_chunks=[chunk_a + b"\xAA\xBB\xCC"])
        chunk_b = _make_pcm_frame_pattern(config.frames_per_chunk, fill_byte=0x33)
        proc_b = _FakePwRecordProcess(("pw-record",), stdout_chunks=[chunk_b])
        spawned: list[_FakePwRecordProcess] = []
        monitor_holder: list[_ManualSinkMonitor] = []
        switch_events: list[tuple[str, str]] = []

        async def fake_exec(*cmd: str, **_kwargs: Any) -> _FakePwRecordProcess:
            proc = proc_a if not spawned else proc_b
            proc.cmd = cmd
            spawned.append(proc)
            return proc

        def make_monitor(resolver: Any) -> _ManualSinkMonitor:
            mon = _ManualSinkMonitor(resolver)
            monitor_holder.append(mon)
            return mon

        async def resolver() -> AudioSinkInfo:
            return sink_a

        capture = PipeWireAudioCapture(
            config,
            on_sink_change=lambda old, new: switch_events.append((old.node_name, new.node_name)),
            sink_resolver=resolver,
            create_subprocess_exec=fake_exec,  # type: ignore[arg-type]
            which=lambda _name: "/usr/bin/pw-record",
            monitor_factory=make_monitor,
        )

        emitted: list[AudioChunk] = []
        async with capture:
            async for chunk in capture:
                emitted.append(chunk)
                if len(emitted) == 1:
                    await monitor_holder[0].trigger_change(sink_b)
                elif len(emitted) == 2:
                    break

        assert len(spawned) == 2
        assert "--target" in spawned[0].cmd and "101" in spawned[0].cmd
        assert "--target" in spawned[1].cmd and "202" in spawned[1].cmd
        assert proc_a.terminated
        assert proc_b.terminated
        assert switch_events == [("sink.speakers", "sink.headset")]
        assert emitted[0].sink_name == "sink.speakers"
        assert emitted[1].sink_name == "sink.headset"
        assert emitted[0].pcm_s16le == chunk_a
        assert emitted[1].pcm_s16le == chunk_b

        with wave.open(str(wav_path), "rb") as reader:
            assert reader.getnframes() == config.frames_per_chunk * 2
            assert reader.readframes(config.frames_per_chunk * 2) == chunk_a + chunk_b

    asyncio.run(run())


def test_capture_recovers_from_unexpected_pw_record_crash_and_fails_after_max_retries() -> None:
    config = AudioCaptureConfig(chunk_duration_ms=200)
    sink_a = AudioSinkInfo(node_id=1, serial="101", node_name="sink.bt", description="BT")
    sink_b = AudioSinkInfo(node_id=2, serial="202", node_name="sink.fallback", description="Spk")

    async def run_recovery() -> None:
        chunk_data = _make_pcm_frame_pattern(config.frames_per_chunk, fill_byte=0x44)
        proc_1 = _FakePwRecordProcess(("pw-record",), stdout_chunks=[chunk_data])
        proc_2 = _FakePwRecordProcess(("pw-record",), stdout_chunks=[chunk_data])
        procs = [proc_1, proc_2]
        resolve_calls = 0

        async def fake_exec(*cmd: str, **_kwargs: Any) -> _FakePwRecordProcess:
            proc = procs.pop(0)
            proc.cmd = cmd
            return proc

        async def resolver() -> AudioSinkInfo:
            nonlocal resolve_calls
            resolve_calls += 1
            return sink_a if resolve_calls == 1 else sink_b

        capture = PipeWireAudioCapture(
            config,
            sink_resolver=resolver,
            create_subprocess_exec=fake_exec,  # type: ignore[arg-type]
            which=lambda _name: "/usr/bin/pw-record",
            monitor_factory=_ManualSinkMonitor,
            max_restart_attempts=2,
            restart_backoff_s=0.01,
        )

        emitted: list[AudioChunk] = []
        async with capture:
            async for chunk in capture:
                emitted.append(chunk)
                if len(emitted) == 1:
                    proc_1.crash(exit_code=1, stderr_msg=b"Bluetooth sink disappeared")
                elif len(emitted) == 2:
                    break

        assert len(emitted) == 2
        assert emitted[0].sink_name == "sink.bt"
        assert emitted[1].sink_name == "sink.fallback"

    asyncio.run(run_recovery())

    async def run_exhausted() -> None:
        proc = _FakePwRecordProcess(("pw-record",))

        async def fake_exec(*cmd: str, **_kwargs: Any) -> _FakePwRecordProcess:
            proc.cmd = cmd
            return proc

        async def resolver() -> AudioSinkInfo:
            return sink_a

        capture = PipeWireAudioCapture(
            config,
            sink_resolver=resolver,
            create_subprocess_exec=fake_exec,  # type: ignore[arg-type]
            which=lambda _name: "/usr/bin/pw-record",
            monitor_factory=_ManualSinkMonitor,
            max_restart_attempts=0,
            restart_backoff_s=0.0,
        )

        async with capture:
            proc.crash(exit_code=2, stderr_msg=b"PipeWire socket closed")
            with pytest.raises(PipeWireError, match="PipeWire socket closed"):
                async for _chunk in capture:
                    pass

    asyncio.run(run_exhausted())


def test_capture_startup_errors_and_idempotent_stop(tmp_path: Path) -> None:
    wav_path = tmp_path / "failed.wav"
    config = AudioCaptureConfig(wav_path=wav_path)
    sink = AudioSinkInfo(node_id=1, serial="1", node_name="sink.a", description="A")

    async def run_missing_binary() -> None:
        capture = PipeWireAudioCapture(config, which=lambda _name: None)
        with pytest.raises(PipeWireUnavailableError, match="pw-record"):
            await capture.start()

    asyncio.run(run_missing_binary())

    async def run_immediate_exit() -> None:
        failing_proc = _FakePwRecordProcess(
            ("pw-record",),
            stderr_chunks=[b"failed to connect to PipeWire"],
            immediate_exit_code=1,
        )

        async def fake_exec(*cmd: str, **_kwargs: Any) -> _FakePwRecordProcess:
            failing_proc.cmd = cmd
            return failing_proc

        async def resolver() -> AudioSinkInfo:
            return sink

        capture = PipeWireAudioCapture(
            config,
            sink_resolver=resolver,
            create_subprocess_exec=fake_exec,  # type: ignore[arg-type]
            which=lambda _name: "/usr/bin/pw-record",
            monitor_factory=_ManualSinkMonitor,
        )
        with pytest.raises(PipeWireError, match="failed to connect to PipeWire"):
            await capture.start()

        # WAV writer created before spawn must be cleanly closed on startup failure.
        assert capture.wav_writer is not None
        assert capture.wav_writer.is_closed
        await capture.stop()
        await capture.stop()  # idempotent

    asyncio.run(run_immediate_exit())


def test_capture_closes_wav_and_terminates_process_on_task_cancellation(tmp_path: Path) -> None:
    wav_path = tmp_path / "cancelled.wav"
    config = AudioCaptureConfig(chunk_duration_ms=200, wav_path=wav_path)
    sink = AudioSinkInfo(node_id=1, serial="1", node_name="sink.a", description="A")

    async def run() -> None:
        chunk_data = _make_pcm_frame_pattern(config.frames_per_chunk, fill_byte=0x55)
        proc = _FakePwRecordProcess(("pw-record",), stdout_chunks=[chunk_data])
        first_chunk_received = asyncio.Event()

        async def fake_exec(*cmd: str, **_kwargs: Any) -> _FakePwRecordProcess:
            proc.cmd = cmd
            return proc

        async def resolver() -> AudioSinkInfo:
            return sink

        capture = PipeWireAudioCapture(
            config,
            sink_resolver=resolver,
            create_subprocess_exec=fake_exec,  # type: ignore[arg-type]
            which=lambda _name: "/usr/bin/pw-record",
            monitor_factory=_ManualSinkMonitor,
        )

        async def consumer() -> None:
            async with capture:
                async for _chunk in capture:
                    first_chunk_received.set()

        task = asyncio.create_task(consumer())
        await asyncio.wait_for(first_chunk_received.wait(), timeout=1.0)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

        assert proc.terminated
        assert capture.wav_writer is not None and capture.wav_writer.is_closed

        with wave.open(str(wav_path), "rb") as reader:
            assert reader.getnframes() == config.frames_per_chunk

    asyncio.run(run())


def test_capture_cancellation_during_start_cleans_up_process_and_wav(tmp_path: Path) -> None:
    wav_path = tmp_path / "cancelled_start.wav"
    config = AudioCaptureConfig(wav_path=wav_path)
    sink = AudioSinkInfo(node_id=1, serial="1", node_name="sink.a", description="A")

    async def run() -> None:
        proc = _FakePwRecordProcess(("pw-record",))
        spawned = asyncio.Event()

        async def fake_exec(*cmd: str, **_kwargs: Any) -> _FakePwRecordProcess:
            proc.cmd = cmd
            spawned.set()
            return proc

        async def resolver() -> AudioSinkInfo:
            return sink

        capture = PipeWireAudioCapture(
            config,
            sink_resolver=resolver,
            create_subprocess_exec=fake_exec,  # type: ignore[arg-type]
            which=lambda _name: "/usr/bin/pw-record",
            monitor_factory=_ManualSinkMonitor,
        )

        start_task = asyncio.create_task(capture.start())
        await asyncio.wait_for(spawned.wait(), timeout=1.0)
        # Cancel while _spawn_pw_record is inside its 50 ms startup probe.
        start_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await start_task

        assert proc.terminated
        assert not capture.is_running
        assert capture.wav_writer is not None and capture.wav_writer.is_closed
        with wave.open(str(wav_path), "rb") as reader:
            assert reader.getnframes() == 0

    asyncio.run(run())


def test_capture_handles_concurrent_sink_switch_during_probe() -> None:
    config = AudioCaptureConfig(chunk_duration_ms=200)
    sink_a = AudioSinkInfo(node_id=1, serial="101", node_name="sink.a", description="A")
    sink_b = AudioSinkInfo(node_id=2, serial="202", node_name="sink.b", description="B")
    sink_c = AudioSinkInfo(node_id=3, serial="303", node_name="sink.c", description="C")

    async def run() -> None:
        chunk_a = _make_pcm_frame_pattern(config.frames_per_chunk, fill_byte=0x11)
        chunk_b = _make_pcm_frame_pattern(config.frames_per_chunk, fill_byte=0x22)
        chunk_c = _make_pcm_frame_pattern(config.frames_per_chunk, fill_byte=0x33)
        proc_a = _FakePwRecordProcess(("pw-record",), stdout_chunks=[chunk_a])
        proc_b = _FakePwRecordProcess(("pw-record",), stdout_chunks=[chunk_b])
        proc_c = _FakePwRecordProcess(("pw-record",), stdout_chunks=[chunk_c])
        spawned: list[_FakePwRecordProcess] = []
        monitor_holder: list[_ManualSinkMonitor] = []
        switch_events: list[tuple[str, str]] = []

        async def fake_exec(*cmd: str, **_kwargs: Any) -> _FakePwRecordProcess:
            proc = [proc_a, proc_b, proc_c][len(spawned)]
            proc.cmd = cmd
            spawned.append(proc)
            if len(spawned) == 2:
                # Trigger a third sink switch concurrently while sink_b is in its startup probe.
                asyncio.create_task(monitor_holder[0].trigger_change(sink_c))
            return proc

        def make_monitor(resolver: Any) -> _ManualSinkMonitor:
            mon = _ManualSinkMonitor(resolver)
            monitor_holder.append(mon)
            return mon

        async def resolver() -> AudioSinkInfo:
            return sink_a

        capture = PipeWireAudioCapture(
            config,
            on_sink_change=lambda old, new: switch_events.append((old.node_name, new.node_name)),
            sink_resolver=resolver,
            create_subprocess_exec=fake_exec,  # type: ignore[arg-type]
            which=lambda _name: "/usr/bin/pw-record",
            monitor_factory=make_monitor,
        )

        emitted: list[AudioChunk] = []
        async with capture:
            async for chunk in capture:
                emitted.append(chunk)
                if len(emitted) == 1:
                    await monitor_holder[0].trigger_change(sink_b)
                elif len(emitted) == 2:
                    break

        assert len(spawned) == 3
        assert emitted[0].sink_name == "sink.a"
        assert emitted[1].sink_name == "sink.c"
        assert switch_events == [("sink.a", "sink.b"), ("sink.b", "sink.c")]
        assert proc_a.terminated and proc_b.terminated and proc_c.terminated

    asyncio.run(run())


def test_capture_concurrent_stop_calls_are_serialized_safely(tmp_path: Path) -> None:
    wav_path = tmp_path / "concurrent_stop.wav"
    config = AudioCaptureConfig(chunk_duration_ms=200, wav_path=wav_path)
    sink = AudioSinkInfo(node_id=1, serial="1", node_name="sink.a", description="A")

    async def run() -> None:
        chunk_data = _make_pcm_frame_pattern(config.frames_per_chunk, fill_byte=0x66)
        partial_tail = _make_pcm_frame_pattern(50, fill_byte=0x77)
        proc = _FakePwRecordProcess(("pw-record",), stdout_chunks=[chunk_data + partial_tail])

        async def fake_exec(*cmd: str, **_kwargs: Any) -> _FakePwRecordProcess:
            proc.cmd = cmd
            return proc

        async def resolver() -> AudioSinkInfo:
            return sink

        capture = PipeWireAudioCapture(
            config,
            sink_resolver=resolver,
            create_subprocess_exec=fake_exec,  # type: ignore[arg-type]
            which=lambda _name: "/usr/bin/pw-record",
            monitor_factory=_ManualSinkMonitor,
        )

        await capture.start()
        async for _chunk in capture:
            break

        # Two concurrent stop() calls must not race on flushing/closing WavStreamWriter.
        await asyncio.gather(capture.stop(), capture.stop())
        assert capture.wav_writer is not None and capture.wav_writer.is_closed
        with wave.open(str(wav_path), "rb") as reader:
            assert reader.getnframes() == config.frames_per_chunk + 50

    asyncio.run(run())


def test_capture_ignores_redundant_sink_change_notification_after_recovery() -> None:
    config = AudioCaptureConfig(chunk_duration_ms=200)
    sink_a = AudioSinkInfo(node_id=1, serial="101", node_name="sink.bt", description="BT")
    sink_b = AudioSinkInfo(node_id=2, serial="202", node_name="sink.fallback", description="Spk")

    async def run() -> None:
        chunk_data = _make_pcm_frame_pattern(config.frames_per_chunk, fill_byte=0x44)
        proc_1 = _FakePwRecordProcess(("pw-record",), stdout_chunks=[chunk_data])
        proc_2 = _FakePwRecordProcess(("pw-record",), stdout_chunks=[chunk_data, chunk_data])
        procs = [proc_1, proc_2]
        spawn_count = 0
        resolve_calls = 0
        monitor_holder: list[_ManualSinkMonitor] = []
        switch_events: list[tuple[str, str]] = []

        async def fake_exec(*cmd: str, **_kwargs: Any) -> _FakePwRecordProcess:
            nonlocal spawn_count
            spawn_count += 1
            proc = procs.pop(0)
            proc.cmd = cmd
            return proc

        def make_monitor(resolver: Any) -> _ManualSinkMonitor:
            mon = _ManualSinkMonitor(resolver)
            monitor_holder.append(mon)
            return mon

        async def resolver() -> AudioSinkInfo:
            nonlocal resolve_calls
            resolve_calls += 1
            return sink_a if resolve_calls == 1 else sink_b

        capture = PipeWireAudioCapture(
            config,
            on_sink_change=lambda old, new: switch_events.append((old.node_name, new.node_name)),
            sink_resolver=resolver,
            create_subprocess_exec=fake_exec,  # type: ignore[arg-type]
            which=lambda _name: "/usr/bin/pw-record",
            monitor_factory=make_monitor,
            max_restart_attempts=2,
            restart_backoff_s=0.01,
        )

        emitted: list[AudioChunk] = []
        async with capture:
            async for chunk in capture:
                emitted.append(chunk)
                if len(emitted) == 1:
                    proc_1.crash(exit_code=1, stderr_msg=b"Bluetooth sink disappeared")
                elif len(emitted) == 2:
                    # Simulate stale monitor polling notifying the sink already active post-crash.
                    await monitor_holder[0].trigger_change(sink_b)
                elif len(emitted) == 3:
                    break

        assert spawn_count == 2
        assert switch_events == [("sink.bt", "sink.fallback")]

    asyncio.run(run())


def _list_child_pw_processes(parent_pid: int) -> list[str]:
    result = subprocess.run(
        ["ps", "--ppid", str(parent_pid), "-o", "pid=,comm="],
        check=False,
        capture_output=True,
        text=True,
    )
    children: list[str] = []
    for line in result.stdout.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[1] in {"pw-record", "pw-dump", "pw-cat"}:
            children.append(line.strip())
    return children


def _assert_pw_record_linked_to_sink_monitor(sink_node_name: str) -> None:
    if shutil.which("pw-link") is None:
        return
    result = subprocess.run(
        ["pw-link", "-l"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return

    current_source: str | None = None
    linked_sources: list[str] = []
    for line in result.stdout.splitlines():
        if not line.startswith(" "):
            current_source = line.strip()
        elif "|->" in line and ("pw-record:" in line or "pw-cat:" in line):
            if current_source is not None:
                linked_sources.append(current_source)

    assert linked_sources, "Expected active PipeWire links feeding pw-record"
    assert all(
        source.startswith(f"{sink_node_name}:monitor_") for source in linked_sources
    ), f"Expected pw-record to link only to {sink_node_name}:monitor_*, got {linked_sources}"


def test_real_pipewire_capture_end_to_end(tmp_path: Path) -> None:
    if shutil.which("pw-record") is None or (
        shutil.which("wpctl") is None and shutil.which("pw-dump") is None
    ):
        pytest.skip("PipeWire CLI tools are not installed in this environment.")

    wav_path = tmp_path / "real_pipewire.wav"
    config = AudioCaptureConfig(
        sample_rate=48000,
        channels=2,
        chunk_duration_ms=200,
        latency_ms=100,
        wav_path=wav_path,
    )

    async def run() -> list[AudioChunk]:
        try:
            default_sink = await resolve_default_sink(timeout_s=2.0)
        except Exception as exc:
            pytest.skip(f"PipeWire daemon or default Audio/Sink unavailable: {exc}")
        if default_sink.media_class != "Audio/Sink":
            pytest.skip(f"Default PipeWire target is not an Audio/Sink: {default_sink.media_class}")

        received: list[AudioChunk] = []
        capture = PipeWireAudioCapture(config)
        async with capture:
            assert capture.current_sink is not None
            assert capture.current_sink.media_class == "Audio/Sink"
            async for chunk in capture:
                received.append(chunk)
                if len(received) == 1:
                    _assert_pw_record_linked_to_sink_monitor(capture.current_sink.node_name)
                if len(received) >= 4:
                    break
        return received

    chunks = asyncio.run(asyncio.wait_for(run(), timeout=5.0))
    assert len(chunks) == 4

    for idx, chunk in enumerate(chunks):
        assert chunk.sequence == idx
        assert len(chunk.pcm_s16le) == config.bytes_per_chunk
        assert chunk.duration_s == pytest.approx(0.2)
        mono_16k = chunk.to_mono_16k()
        assert mono_16k.dtype == np.float32
        assert mono_16k.shape == (3200,)
        assert float(np.min(mono_16k)) >= -1.0
        assert float(np.max(mono_16k)) <= 1.0

    with wave.open(str(wav_path), "rb") as reader:
        assert reader.getnchannels() == 2
        assert reader.getsampwidth() == 2
        assert reader.getframerate() == 48000
        assert reader.getnframes() >= config.frames_per_chunk * 4

    # Ensure no orphaned pw-record / pw-dump child processes remain after stop().
    assert _list_child_pw_processes(os.getpid()) == []


class _ManualSourceMonitor(DefaultSourceMonitor):
    def __init__(self, source_resolver: Any) -> None:
        super().__init__(source_resolver=source_resolver, which=lambda _name: None)
        self.stopped = False
        self._handler: Any = None

    async def start(self, initial_source: AudioSourceInfo, on_change: Any) -> None:
        self._current_node = initial_source
        self._handler = on_change

    async def stop(self) -> None:
        self.stopped = True

    async def trigger_change(self, new_source: AudioSourceInfo) -> None:
        if self._handler is not None:
            result = self._handler(new_source)
            if asyncio.iscoroutine(result):
                await result


def test_source_capture_emits_source_chunks_switches_mic_and_aligns_clock() -> None:
    config = AudioCaptureConfig(chunk_duration_ms=200)
    mic_a = AudioSourceInfo(node_id=11, serial="111", node_name="mic.usb", description="USB Mic")
    mic_b = AudioSourceInfo(node_id=12, serial="222", node_name="mic.bt", description="BT Mic")

    async def run() -> None:
        chunk_a = _make_pcm_frame_pattern(config.frames_per_chunk, fill_byte=0x21)
        chunk_b = _make_pcm_frame_pattern(config.frames_per_chunk, fill_byte=0x32)
        proc_a = _FakePwRecordProcess(("pw-record",), stdout_chunks=[chunk_a])
        proc_b = _FakePwRecordProcess(("pw-record",), stdout_chunks=[chunk_b])
        spawned: list[_FakePwRecordProcess] = []
        monitor_holder: list[_ManualSourceMonitor] = []
        switch_events: list[tuple[str, str]] = []

        async def fake_exec(*cmd: str, **_kwargs: Any) -> _FakePwRecordProcess:
            proc = [proc_a, proc_b][len(spawned)]
            proc.cmd = cmd
            spawned.append(proc)
            return proc

        def make_monitor(resolver: Any) -> _ManualSourceMonitor:
            mon = _ManualSourceMonitor(resolver)
            monitor_holder.append(mon)
            return mon

        async def resolver() -> AudioSourceInfo:
            return mic_a

        import time

        session_start = time.monotonic() - 1.0
        capture = PipeWireSourceCapture(
            config,
            on_source_change=lambda old, new: switch_events.append((old.node_name, new.node_name)),
            source_resolver=resolver,
            create_subprocess_exec=fake_exec,  # type: ignore[arg-type]
            which=lambda _name: "/usr/bin/pw-record",
            source_monitor_factory=make_monitor,
            session_start_monotonic=session_start,
        )

        emitted: list[AudioChunk] = []
        async with capture:
            assert capture.current_source == mic_a
            async for chunk in capture:
                emitted.append(chunk)
                if len(emitted) == 1:
                    await monitor_holder[0].trigger_change(mic_b)
                elif len(emitted) == 2:
                    break

        assert len(spawned) == 2
        assert "-P" not in spawned[0].cmd
        assert "--target" in spawned[0].cmd and "111" in spawned[0].cmd
        assert "--target" in spawned[1].cmd and "222" in spawned[1].cmd
        assert proc_a.terminated and proc_b.terminated
        assert monitor_holder[0].stopped

        assert emitted[0].source_kind == "source"
        assert emitted[0].sink_name == "mic.usb"
        assert emitted[1].source_kind == "source"
        assert emitted[1].sink_name == "mic.bt"
        assert emitted[0].timestamp_s >= 0.9
        assert emitted[1].timestamp_s >= emitted[0].timestamp_s + emitted[0].duration_s
        assert switch_events == [("mic.usb", "mic.bt")]

    asyncio.run(run())


def test_source_capture_restarts_after_unexpected_exit() -> None:
    config = AudioCaptureConfig(chunk_duration_ms=200)
    mic = AudioSourceInfo(node_id=11, serial="111", node_name="mic.usb", description="USB Mic")

    async def run() -> None:
        chunk_data = _make_pcm_frame_pattern(config.frames_per_chunk, fill_byte=0x41)
        proc_1 = _FakePwRecordProcess(("pw-record",), stdout_chunks=[chunk_data])
        proc_2 = _FakePwRecordProcess(("pw-record",), stdout_chunks=[chunk_data])
        procs = [proc_1, proc_2]
        spawned: list[_FakePwRecordProcess] = []

        async def fake_exec(*cmd: str, **_kwargs: Any) -> _FakePwRecordProcess:
            proc = procs.pop(0)
            proc.cmd = cmd
            spawned.append(proc)
            return proc

        async def resolver() -> AudioSourceInfo:
            return mic

        capture = PipeWireSourceCapture(
            config,
            source_resolver=resolver,
            create_subprocess_exec=fake_exec,  # type: ignore[arg-type]
            which=lambda _name: "/usr/bin/pw-record",
            source_monitor_factory=_ManualSourceMonitor,
            max_restart_attempts=2,
            restart_backoff_s=0.01,
        )

        emitted: list[AudioChunk] = []
        async with capture:
            async for chunk in capture:
                emitted.append(chunk)
                if len(emitted) == 1:
                    proc_1.crash(exit_code=1, stderr_msg=b"mic unplugged")
                elif len(emitted) == 2:
                    break

        assert len(spawned) == 2
        assert len(emitted) == 2
        assert all(c.source_kind == "source" for c in emitted)
        assert proc_2.terminated

    asyncio.run(run())
