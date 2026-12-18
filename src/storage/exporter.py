"""Transcript exporters for plain text (.txt) and Markdown (.md) formats."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal, Protocol

from storage.models import MeetingRecord, SegmentRecord
from transcription.models import format_timestamp_mmss

ExportFormat = Literal["txt", "md"]
SUPPORTED_EXPORT_FORMATS = frozenset({"txt", "md"})

_SLUG_UNSAFE_RE = re.compile(r"[^a-z0-9]+")
_MULTILINE_SPACE_RE = re.compile(r"[\r\n]+")


class ExportableSegment(Protocol):
    """Minimal segment protocol supported by transcript exporters."""

    @property
    def t_ini(self) -> float: ...

    @property
    def t_falante(self) -> str: ...

    @property
    def texto(self) -> str: ...


def _validate_format(fmt: str) -> ExportFormat:
    if not isinstance(fmt, str):
        raise ValueError(f"Export format must be 'txt' or 'md', got {type(fmt).__name__}")
    normalized = fmt.strip().lower()
    if normalized == "txt":
        return "txt"
    if normalized == "md":
        return "md"
    raise ValueError(f"Unsupported export format {fmt!r}. Expected 'txt' or 'md'.")


def _clean_single_line(text: str) -> str:
    return _MULTILINE_SPACE_RE.sub(" ", text).strip()


def _escape_markdown_inline(text: str) -> str:
    cleaned = _clean_single_line(text)
    return cleaned.replace("\\", "\\\\").replace("*", "\\*").replace("_", "\\_").replace("`", "\\`")


def _sort_segments(
    segments: Sequence[ExportableSegment],
) -> list[ExportableSegment]:
    indexed = list(enumerate(segments))

    def _sort_key(item: tuple[int, ExportableSegment]) -> tuple[float, int, int]:
        idx, seg = item
        seg_id = getattr(seg, "id", None)
        id_key = seg_id if isinstance(seg_id, int) and not isinstance(seg_id, bool) else idx
        return (float(seg.t_ini), id_key, idx)

    indexed.sort(key=_sort_key)
    return [seg for _, seg in indexed]


def _format_meeting_date(meeting_date: datetime) -> str:
    tz_label = meeting_date.strftime("%Z").strip()
    base = meeting_date.strftime("%Y-%m-%d %H:%M")
    return f"{base} {tz_label}" if tz_label else base


def render_txt(segments: Sequence[ExportableSegment]) -> str:
    """Render transcript segments as UTF-8 plain text (``[mm:ss] Nome: fala``)."""
    ordered = _sort_segments(segments)
    if not ordered:
        return ""

    lines: list[str] = []
    for seg in ordered:
        timestamp = format_timestamp_mmss(seg.t_ini)
        speaker = _clean_single_line(seg.t_falante)
        text = _clean_single_line(seg.texto)
        lines.append(f"[{timestamp}] {speaker}: {text}")

    return "\n".join(lines) + "\n"


def render_markdown(
    meeting: MeetingRecord,
    segments: Sequence[ExportableSegment] | None = None,
) -> str:
    """Render a meeting and its transcript segments as UTF-8 Markdown."""
    if not isinstance(meeting, MeetingRecord):
        raise TypeError(f"meeting must be a MeetingRecord, got {type(meeting).__name__}")

    effective_segments = meeting.segments if segments is None else segments
    ordered = _sort_segments(effective_segments)

    title = _clean_single_line(meeting.titulo)
    header_lines = [
        f"# {title}",
        "",
        f"- **Data:** {_format_meeting_date(meeting.data)}",
    ]
    if meeting.wav_path:
        safe_wav = _clean_single_line(meeting.wav_path).replace("`", "'")
        header_lines.append(f"- **Áudio:** `{safe_wav}`")

    header_lines.extend(["", "---"])

    if not ordered:
        body = "_Nenhum segmento transcrito._"
    else:
        blocks: list[str] = []
        for seg in ordered:
            timestamp = format_timestamp_mmss(seg.t_ini)
            speaker = _escape_markdown_inline(seg.t_falante)
            text = _clean_single_line(seg.texto)
            blocks.append(f"[{timestamp}] **{speaker}**: {text}")
        body = "\n\n".join(blocks)

    return "\n".join(header_lines) + "\n\n" + body + "\n"


def export_transcript(
    meeting: MeetingRecord,
    fmt: ExportFormat,
    *,
    segments: Sequence[ExportableSegment] | None = None,
) -> str:
    """Render a meeting transcript in the requested format (``'txt'`` or ``'md'``)."""
    if not isinstance(meeting, MeetingRecord):
        raise TypeError(f"meeting must be a MeetingRecord, got {type(meeting).__name__}")
    validated_fmt = _validate_format(fmt)
    effective_segments: Sequence[ExportableSegment] = (
        meeting.segments if segments is None else segments
    )
    if validated_fmt == "txt":
        return render_txt(effective_segments)
    return render_markdown(meeting, segments=effective_segments)


def build_export_filename(meeting: MeetingRecord, fmt: ExportFormat) -> str:
    """Build a safe, path-traversal-free filename for exporting a meeting transcript."""
    if not isinstance(meeting, MeetingRecord):
        raise TypeError(f"meeting must be a MeetingRecord, got {type(meeting).__name__}")
    validated_fmt = _validate_format(fmt)

    normalized = unicodedata.normalize("NFKD", meeting.titulo)
    ascii_title = normalized.encode("ascii", "ignore").decode("ascii").lower()
    slug = _SLUG_UNSAFE_RE.sub("-", ascii_title).strip("-")[:60].strip("-")
    if not slug:
        slug = f"meeting-{meeting.id}"

    date_prefix = meeting.data.strftime("%Y-%m-%d")
    return f"{date_prefix}_{meeting.id}_{slug}.{validated_fmt}"


def write_transcript_export(
    meeting: MeetingRecord,
    fmt: ExportFormat,
    output_path: str | Path,
    *,
    segments: Sequence[SegmentRecord | ExportableSegment] | None = None,
) -> Path:
    """Write an exported transcript to ``output_path`` in UTF-8 with LF newlines."""
    content = export_transcript(meeting, fmt, segments=segments)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
    return destination
