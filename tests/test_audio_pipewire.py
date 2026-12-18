"""Tests for PipeWire sink resolution, parsers, command builder and monitor."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from audio.models import (
    AudioCaptureConfig,
    AudioSinkInfo,
    AudioSourceInfo,
    DefaultSinkNotFoundError,
    DefaultSourceNotFoundError,
    PipeWireError,
    PipeWireUnavailableError,
)
from audio.pipewire import (
    DefaultSinkMonitor,
    DefaultSourceMonitor,
    build_pw_record_command,
    build_pw_record_source_command,
    extract_default_sink_name_from_metadata_events,
    extract_default_source_name_from_metadata_events,
    parse_pw_dump_default_sink,
    parse_pw_dump_default_source,
    parse_wpctl_inspect,
    parse_wpctl_inspect_source,
    resolve_default_sink,
    resolve_default_source,
)

SAMPLE_WPCTL_SINK = """\
id 48, type PipeWire:Interface:Node
    alsa.card = "0"
  * media.class = "Audio/Sink"
  * node.description = "Built-in Audio Analog Stereo"
  * node.name = "alsa_output.pci-0000_00_1f.3.analog-stereo"
  * node.nick = "ALC1220 Analog"
  * object.serial = "48"
"""

SAMPLE_WPCTL_MICROPHONE = """\
id 49, type PipeWire:Interface:Node
  * media.class = "Audio/Source"
  * node.description = "USB Condenser Microphone"
  * node.name = "alsa_input.usb-mic.mono-fallback"
  * object.serial = "49"
"""

SAMPLE_PW_DUMP_OBJECTS: list[dict[str, Any]] = [
    {
        "id": 31,
        "type": "PipeWire:Interface:Metadata",
        "props": {"metadata.name": "settings"},
        "metadata": [{"subject": 0, "key": "clock.rate", "value": 48000}],
    },
    {
        "id": 36,
        "type": "PipeWire:Interface:Metadata",
        "props": {"metadata.name": "default"},
        "metadata": [
            {
                "subject": 0,
                "key": "default.audio.sink",
                "type": "Spa:String:JSON",
                "value": {"name": "bluez_output.AA_BB_CC.a2dp-sink"},
            },
            {
                "subject": 0,
                "key": "default.audio.source",
                "type": "Spa:String:JSON",
                "value": {"name": "alsa_input.usb-mic"},
            },
        ],
    },
    {
        "id": 62,
        "type": "PipeWire:Interface:Node",
        "info": {
            "props": {
                "media.class": "Audio/Sink",
                "node.name": "bluez_output.AA_BB_CC.a2dp-sink",
                "node.description": "WH-1000XM5",
                "object.serial": 105,
            }
        },
    },
    {
        "id": 63,
        "type": "PipeWire:Interface:Node",
        "info": {
            "props": {
                "media.class": "Audio/Source",
                "node.name": "alsa_input.usb-mic",
                "node.description": "USB Mic",
                "object.serial": 106,
            }
        },
    },
]


class _FakeSubprocess:
    def __init__(
        self,
        *,
        stdout_chunks: list[bytes] | None = None,
        stderr: bytes = b"",
        returncode: int = 0,
        stream_mode: bool = False,
    ) -> None:
        self._stdout_chunks = list(stdout_chunks or [])
        self._stderr_bytes = stderr
        self._final_returncode = returncode
        self.returncode: int | None = None if stream_mode else returncode
        self.terminated = False
        self.killed = False
        self._wait_event = asyncio.Event()
        if not stream_mode:
            self._wait_event.set()
        self.stdout = _FakeStreamReader(self._stdout_chunks, stream_mode=stream_mode)
        self.stderr = _FakeStreamReader([stderr] if stderr else [], stream_mode=False)

    async def communicate(self) -> tuple[bytes, bytes]:
        self.returncode = self._final_returncode
        self._wait_event.set()
        return b"".join(self._stdout_chunks), self._stderr_bytes

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15
        self.stdout.feed_eof()
        self._wait_event.set()

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9
        self.stdout.feed_eof()
        self._wait_event.set()

    async def wait(self) -> int:
        await self._wait_event.wait()
        return self.returncode if self.returncode is not None else 0


class _FakeStreamReader:
    def __init__(self, initial_chunks: list[bytes], *, stream_mode: bool) -> None:
        self._queue: asyncio.Queue[bytes] = asyncio.Queue()
        for chunk in initial_chunks:
            self._queue.put_nowait(chunk)
        if not stream_mode:
            self._queue.put_nowait(b"")

    def feed_data(self, data: bytes) -> None:
        self._queue.put_nowait(data)

    def feed_eof(self) -> None:
        self._queue.put_nowait(b"")

    async def read(self, _n: int = -1) -> bytes:
        return await self._queue.get()


def test_parse_wpctl_inspect_valid_sink() -> None:
    sink = parse_wpctl_inspect(SAMPLE_WPCTL_SINK)
    assert sink.node_id == 48
    assert sink.serial == "48"
    assert sink.node_name == "alsa_output.pci-0000_00_1f.3.analog-stereo"
    assert sink.description == "Built-in Audio Analog Stereo"
    assert sink.media_class == "Audio/Sink"
    assert sink.target_spec == "48"


def test_parse_wpctl_inspect_rejects_microphone_source() -> None:
    with pytest.raises(DefaultSinkNotFoundError, match="Audio/Sink"):
        parse_wpctl_inspect(SAMPLE_WPCTL_MICROPHONE)


def test_parse_wpctl_inspect_rejects_empty_output() -> None:
    with pytest.raises(DefaultSinkNotFoundError):
        parse_wpctl_inspect("   \n")


def test_extract_default_sink_name_prefers_active_over_configured() -> None:
    events = [
        {
            "id": 36,
            "type": "PipeWire:Interface:Metadata",
            "props": {"metadata.name": "default"},
            "metadata": [
                {
                    "key": "default.configured.audio.sink",
                    "value": json.dumps({"name": "configured.sink"}),
                },
                {
                    "key": "default.audio.sink",
                    "value": {"name": "active.sink"},
                },
            ],
        }
    ]
    assert extract_default_sink_name_from_metadata_events(events) == "active.sink"


def test_parse_pw_dump_default_sink_valid_and_rejects_source() -> None:
    sink = parse_pw_dump_default_sink(json.dumps(SAMPLE_PW_DUMP_OBJECTS))
    assert sink.node_id == 62
    assert sink.serial == "105"
    assert sink.node_name == "bluez_output.AA_BB_CC.a2dp-sink"
    assert sink.description == "WH-1000XM5"
    assert sink.target_spec == "105"

    # Point default.audio.sink at an Audio/Source node -> must reject.
    bad_objects = json.loads(json.dumps(SAMPLE_PW_DUMP_OBJECTS))
    bad_objects[1]["metadata"][0]["value"] = {"name": "alsa_input.usb-mic"}
    with pytest.raises(DefaultSinkNotFoundError, match="Audio/Sink"):
        parse_pw_dump_default_sink(json.dumps(bad_objects))

    with pytest.raises(PipeWireError, match="parse pw-dump"):
        parse_pw_dump_default_sink("{not-json")


def test_build_pw_record_command_uses_sink_monitor_and_raw_s16() -> None:
    sink = AudioSinkInfo(
        node_id=48,
        serial="105",
        node_name="bluez_output.AA_BB_CC.a2dp-sink",
        description="WH-1000XM5",
    )
    config = AudioCaptureConfig(sample_rate=48000, channels=2, latency_ms=100)
    cmd = build_pw_record_command(sink, config)
    assert cmd == [
        "pw-record",
        "--target",
        "105",
        "-P",
        '{"stream.capture.sink": true}',
        "--rate",
        "48000",
        "--channels",
        "2",
        "--format",
        "s16",
        "--latency",
        "100ms",
        "-",
    ]


def test_build_pw_record_command_rejects_non_sink_and_empty_target() -> None:
    config = AudioCaptureConfig()
    mic_source = AudioSinkInfo(
        node_id=49,
        serial="49",
        node_name="alsa_input.usb-mic",
        description="USB Mic",
        media_class="Audio/Source",
    )
    with pytest.raises(DefaultSinkNotFoundError, match="Audio/Sink"):
        build_pw_record_command(mic_source, config)

    empty_target = AudioSinkInfo(
        node_id=50,
        serial="   ",
        node_name="   ",
        description="Broken",
        media_class="Audio/Sink",
    )
    with pytest.raises(ValueError, match="target_spec"):
        build_pw_record_command(empty_target, config)


def test_resolve_default_sink_falls_back_to_pw_dump() -> None:
    async def run() -> AudioSinkInfo:
        async def fake_exec(*cmd: str, **_kwargs: Any) -> _FakeSubprocess:
            if cmd[0] == "wpctl":
                return _FakeSubprocess(stderr=b"daemon unreachable", returncode=1)
            return _FakeSubprocess(
                stdout_chunks=[json.dumps(SAMPLE_PW_DUMP_OBJECTS).encode("utf-8")],
                returncode=0,
            )

        return await resolve_default_sink(
            which=lambda name: f"/usr/bin/{name}",
            create_subprocess_exec=fake_exec,  # type: ignore[arg-type]
        )

    sink = asyncio.run(run())
    assert sink.node_name == "bluez_output.AA_BB_CC.a2dp-sink"
    assert sink.serial == "105"


def test_resolve_default_sink_raises_unavailable_when_binaries_missing() -> None:
    async def run() -> None:
        await resolve_default_sink(which=lambda _name: None)

    with pytest.raises(PipeWireUnavailableError, match="wpctl"):
        asyncio.run(run())


def test_default_sink_monitor_detects_fragmented_pw_dump_metadata_change() -> None:
    sink_a = AudioSinkInfo(node_id=1, serial="10", node_name="sink.a", description="Sink A")
    sink_b = AudioSinkInfo(node_id=2, serial="20", node_name="sink.b", description="Sink B")

    async def run() -> None:
        metadata_proc = _FakeSubprocess(stream_mode=True)
        detected: list[AudioSinkInfo] = []
        changed_event = asyncio.Event()

        async def fake_exec(*_cmd: str, **_kwargs: Any) -> _FakeSubprocess:
            return metadata_proc

        async def resolver() -> AudioSinkInfo:
            return sink_b

        async def on_change(new_sink: AudioSinkInfo) -> None:
            detected.append(new_sink)
            changed_event.set()

        monitor = DefaultSinkMonitor(
            sink_resolver=resolver,
            poll_interval_s=30.0,
            which=lambda _name: "/usr/bin/pw-dump",
            create_subprocess_exec=fake_exec,  # type: ignore[arg-type]
        )
        await monitor.start(sink_a, on_change)
        try:
            payload = json.dumps(
                [
                    {
                        "id": 36,
                        "type": "PipeWire:Interface:Metadata",
                        "props": {"metadata.name": "default"},
                        "metadata": [
                            {
                                "key": "default.audio.sink",
                                "value": {"name": "sink.b"},
                            }
                        ],
                    }
                ]
            ).encode("utf-8")
            # Split JSON across two reads to verify incremental raw_decode parsing.
            midpoint = len(payload) // 2
            metadata_proc.stdout.feed_data(payload[:midpoint])
            await asyncio.sleep(0.02)
            metadata_proc.stdout.feed_data(payload[midpoint:] + b"\n")

            await asyncio.wait_for(changed_event.wait(), timeout=1.0)
            assert detected == [sink_b]
        finally:
            await monitor.stop()

        assert metadata_proc.terminated

    asyncio.run(run())


def test_default_sink_monitor_detects_change_via_polling_fallback() -> None:
    sink_a = AudioSinkInfo(node_id=1, serial="10", node_name="sink.a", description="Sink A")
    sink_b = AudioSinkInfo(node_id=2, serial="20", node_name="sink.b", description="Sink B")

    async def run() -> None:
        current = [sink_a]
        detected: list[AudioSinkInfo] = []
        changed_event = asyncio.Event()

        async def resolver() -> AudioSinkInfo:
            return current[0]

        def on_change(new_sink: AudioSinkInfo) -> None:
            detected.append(new_sink)
            changed_event.set()

        monitor = DefaultSinkMonitor(
            sink_resolver=resolver,
            poll_interval_s=0.03,
            which=lambda _name: None,  # Disable pw-dump to exercise polling path.
        )
        await monitor.start(sink_a, on_change)
        try:
            await asyncio.sleep(0.04)
            current[0] = sink_b
            await asyncio.wait_for(changed_event.wait(), timeout=1.0)
            assert detected == [sink_b]
        finally:
            await monitor.stop()

    asyncio.run(run())


def test_default_sink_monitor_resyncs_after_corrupt_prefix_and_split_utf8() -> None:
    sink_a = AudioSinkInfo(node_id=1, serial="10", node_name="sink.a", description="Sink A")
    sink_b = AudioSinkInfo(
        node_id=2,
        serial="20",
        node_name="sink.café",
        description="Headset Café",
    )

    async def run() -> None:
        metadata_proc = _FakeSubprocess(stream_mode=True)
        detected: list[AudioSinkInfo] = []
        changed_event = asyncio.Event()

        async def fake_exec(*_cmd: str, **_kwargs: Any) -> _FakeSubprocess:
            return metadata_proc

        async def resolver() -> AudioSinkInfo:
            return sink_b

        async def on_change(new_sink: AudioSinkInfo) -> None:
            detected.append(new_sink)
            changed_event.set()

        monitor = DefaultSinkMonitor(
            sink_resolver=resolver,
            poll_interval_s=30.0,
            which=lambda _name: "/usr/bin/pw-dump",
            create_subprocess_exec=fake_exec,  # type: ignore[arg-type]
        )
        await monitor.start(sink_a, on_change)
        try:
            # Feed truncated non-JSON garbage first, then a valid event split mid-UTF-8 char.
            metadata_proc.stdout.feed_data(b"truncated_tail_without_opening_bracket}\n")
            payload = json.dumps(
                [
                    {
                        "id": 36,
                        "type": "PipeWire:Interface:Metadata",
                        "props": {"metadata.name": "default"},
                        "metadata": [
                            {
                                "key": "default.audio.sink",
                                "value": {"name": "sink.café"},
                            }
                        ],
                    }
                ],
                ensure_ascii=False,
            ).encode("utf-8")
            # Split right in the middle of the 2-byte UTF-8 sequence for 'é' (0xC3 0xA9).
            split_idx = payload.index(b"\xc3\xa9") + 1
            metadata_proc.stdout.feed_data(payload[:split_idx])
            await asyncio.sleep(0.02)
            metadata_proc.stdout.feed_data(payload[split_idx:] + b"\n")

            await asyncio.wait_for(changed_event.wait(), timeout=1.0)
            assert detected == [sink_b]
        finally:
            await monitor.stop()

    asyncio.run(run())


def test_parse_wpctl_inspect_source_and_rejects_sink() -> None:
    source = parse_wpctl_inspect_source(SAMPLE_WPCTL_MICROPHONE)
    assert source == AudioSourceInfo(
        node_id=49,
        serial="49",
        node_name="alsa_input.usb-mic.mono-fallback",
        description="USB Condenser Microphone",
        media_class="Audio/Source",
    )
    assert source.target_spec == "49"

    with pytest.raises(DefaultSourceNotFoundError, match="Audio/Source"):
        parse_wpctl_inspect_source(SAMPLE_WPCTL_SINK)


def test_extract_and_parse_pw_dump_default_source() -> None:
    assert extract_default_source_name_from_metadata_events(SAMPLE_PW_DUMP_OBJECTS) == (
        "alsa_input.usb-mic"
    )

    configured_only = [
        {
            "id": 36,
            "type": "PipeWire:Interface:Metadata",
            "props": {"metadata.name": "default"},
            "metadata": [
                {
                    "key": "default.configured.audio.source",
                    "value": '{"name":"alsa_input.configured-mic"}',
                }
            ],
        }
    ]
    assert extract_default_source_name_from_metadata_events(configured_only) == (
        "alsa_input.configured-mic"
    )

    source = parse_pw_dump_default_source(json.dumps(SAMPLE_PW_DUMP_OBJECTS))
    assert source == AudioSourceInfo(
        node_id=63,
        serial="106",
        node_name="alsa_input.usb-mic",
        description="USB Mic",
        media_class="Audio/Source",
    )

    sink_as_source = [
        {
            "id": 36,
            "type": "PipeWire:Interface:Metadata",
            "props": {"metadata.name": "default"},
            "metadata": [
                {
                    "key": "default.audio.source",
                    "value": {"name": "bluez_output.AA_BB_CC.a2dp-sink"},
                }
            ],
        },
        SAMPLE_PW_DUMP_OBJECTS[2],
    ]
    with pytest.raises(DefaultSourceNotFoundError, match="Audio/Source"):
        parse_pw_dump_default_source(json.dumps(sink_as_source))


def test_build_pw_record_source_command_omits_capture_sink_property() -> None:
    config = AudioCaptureConfig(sample_rate=48000, channels=2, latency_ms=100)
    source = AudioSourceInfo(
        node_id=63,
        serial="106",
        node_name="alsa_input.usb-mic",
        description="USB Mic",
    )

    cmd = build_pw_record_source_command(source, config)
    assert cmd == [
        "pw-record",
        "--target",
        "106",
        "--rate",
        "48000",
        "--channels",
        "2",
        "--format",
        "s16",
        "--latency",
        "100ms",
        "-",
    ]
    assert "-P" not in cmd
    assert all("stream.capture.sink" not in arg for arg in cmd)

    wrong_class = AudioSourceInfo(
        node_id=1,
        serial="1",
        node_name="sink.a",
        description="Sink",
        media_class="Audio/Sink",
    )
    with pytest.raises(DefaultSourceNotFoundError):
        build_pw_record_source_command(wrong_class, config)

    empty_target = AudioSourceInfo(node_id=1, serial=None, node_name="  ", description="Empty")
    with pytest.raises(ValueError, match="target_spec"):
        build_pw_record_source_command(empty_target, config)


def test_resolve_default_source_wpctl_and_pw_dump_fallback() -> None:
    async def run() -> None:
        calls: list[tuple[str, ...]] = []

        async def fake_exec(*cmd: str, **_kwargs: Any) -> _FakeSubprocess:
            calls.append(cmd)
            if cmd[0] == "wpctl":
                return _FakeSubprocess(stdout_chunks=[SAMPLE_WPCTL_MICROPHONE.encode("utf-8")])
            return _FakeSubprocess(
                stdout_chunks=[json.dumps(SAMPLE_PW_DUMP_OBJECTS).encode("utf-8")]
            )

        resolved = await resolve_default_source(
            which=lambda name: f"/usr/bin/{name}",
            create_subprocess_exec=fake_exec,  # type: ignore[arg-type]
        )
        assert resolved.node_name == "alsa_input.usb-mic.mono-fallback"
        assert calls == [("wpctl", "inspect", "@DEFAULT_AUDIO_SOURCE@")]

        calls.clear()

        async def wpctl_fails_exec(*cmd: str, **_kwargs: Any) -> _FakeSubprocess:
            calls.append(cmd)
            if cmd[0] == "wpctl":
                return _FakeSubprocess(returncode=1, stderr=b"no default source")
            return _FakeSubprocess(
                stdout_chunks=[json.dumps(SAMPLE_PW_DUMP_OBJECTS).encode("utf-8")]
            )

        fallback = await resolve_default_source(
            which=lambda name: f"/usr/bin/{name}",
            create_subprocess_exec=wpctl_fails_exec,  # type: ignore[arg-type]
        )
        assert fallback.node_name == "alsa_input.usb-mic"
        assert calls == [("wpctl", "inspect", "@DEFAULT_AUDIO_SOURCE@"), ("pw-dump",)]

    asyncio.run(run())


def test_default_source_monitor_detects_metadata_and_polling_changes() -> None:
    source_a = AudioSourceInfo(node_id=1, serial="11", node_name="mic.a", description="Mic A")
    source_b = AudioSourceInfo(node_id=2, serial="22", node_name="mic.b", description="Mic B")

    async def run() -> None:
        metadata_proc = _FakeSubprocess(stream_mode=True)
        detected: list[AudioSourceInfo] = []
        changed_event = asyncio.Event()

        async def fake_exec(*_cmd: str, **_kwargs: Any) -> _FakeSubprocess:
            return metadata_proc

        async def resolver() -> AudioSourceInfo:
            return source_b

        async def on_change(new_source: AudioSourceInfo) -> None:
            detected.append(new_source)
            changed_event.set()

        monitor = DefaultSourceMonitor(
            source_resolver=resolver,
            poll_interval_s=30.0,
            which=lambda _name: "/usr/bin/pw-dump",
            create_subprocess_exec=fake_exec,  # type: ignore[arg-type]
        )
        await monitor.start(source_a, on_change)
        try:
            payload = json.dumps(
                [
                    {
                        "id": 36,
                        "type": "PipeWire:Interface:Metadata",
                        "props": {"metadata.name": "default"},
                        "metadata": [
                            {
                                "key": "default.audio.source",
                                "value": {"name": "mic.b"},
                            }
                        ],
                    }
                ]
            ).encode("utf-8")
            metadata_proc.stdout.feed_data(payload + b"\n")
            await asyncio.wait_for(changed_event.wait(), timeout=1.0)
            assert detected == [source_b]
        finally:
            await monitor.stop()

        assert metadata_proc.terminated

        current = [source_a]
        polled: list[AudioSourceInfo] = []
        polled_event = asyncio.Event()

        async def poll_resolver() -> AudioSourceInfo:
            return current[0]

        def on_poll_change(new_source: AudioSourceInfo) -> None:
            polled.append(new_source)
            polled_event.set()

        poll_monitor = DefaultSourceMonitor(
            source_resolver=poll_resolver,
            poll_interval_s=0.02,
            which=lambda _name: None,
        )
        await poll_monitor.start(source_a, on_poll_change)
        try:
            await asyncio.sleep(0.03)
            current[0] = source_b
            await asyncio.wait_for(polled_event.wait(), timeout=1.0)
            assert polled == [source_b]
        finally:
            await poll_monitor.stop()

    asyncio.run(run())
