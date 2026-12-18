"""Unit tests for .txt and .md transcript exporters."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from storage.exporter import (
    build_export_filename,
    export_transcript,
    render_markdown,
    render_txt,
    write_transcript_export,
)
from storage.models import MeetingRecord, SegmentRecord


def _sample_meeting(*, wav_path: str | None = "data/reuniao.wav") -> MeetingRecord:
    segments = (
        SegmentRecord(
            id=2,
            meeting_id=7,
            t_ini=3665.2,
            t_falante="João",
            texto="Revisão final concluída com atenção aos detalhes.",
        ),
        SegmentRecord(
            id=1,
            meeting_id=7,
            t_ini=12.0,
            t_falante="Maria",
            texto="Olá pessoal,\nvamos iniciar a apresentação!",
        ),
    )
    return MeetingRecord(
        id=7,
        data=datetime(2026, 8, 20, 15, 0, tzinfo=UTC),
        titulo="Planejamento de Ação — Q3",
        wav_path=wav_path,
        segments=segments,
    )


def test_render_txt_orders_segments_handles_long_timestamps_and_utf8() -> None:
    meeting = _sample_meeting()
    txt = render_txt(meeting.segments)
    lines = txt.splitlines()

    assert txt.endswith("\n")
    assert lines == [
        "[00:12] Maria: Olá pessoal, vamos iniciar a apresentação!",
        "[61:05] João: Revisão final concluída com atenção aos detalhes.",
    ]


def test_render_txt_empty_segments_returns_empty_string() -> None:
    assert render_txt([]) == ""


def test_render_markdown_includes_metadata_and_formatted_segments() -> None:
    meeting = _sample_meeting()
    md = render_markdown(meeting)

    assert md.startswith("# Planejamento de Ação — Q3\n")
    assert "- **Data:** 2026-08-20 15:00 UTC" in md
    assert "- **Áudio:** `data/reuniao.wav`" in md
    assert "\n---\n\n" in md
    assert "[00:12] **Maria**: Olá pessoal, vamos iniciar a apresentação!\n\n" in md
    assert "[61:05] **João**: Revisão final concluída com atenção aos detalhes.\n" in md


def test_render_markdown_empty_meeting_and_no_wav() -> None:
    meeting = MeetingRecord(
        id=8,
        data=datetime(2026, 8, 20, 15, 0, tzinfo=UTC),
        titulo="Reunião\nVazia",
        wav_path=None,
        segments=(),
    )
    md = render_markdown(meeting)

    assert md.startswith("# Reunião Vazia\n")
    assert "**Áudio:**" not in md
    assert md.endswith("_Nenhum segmento transcrito._\n")


def test_export_transcript_rejects_unknown_format() -> None:
    meeting = _sample_meeting()
    with pytest.raises(ValueError, match="Unsupported export format"):
        export_transcript(meeting, "pdf")  # type: ignore[arg-type]


def test_build_export_filename_sanitizes_path_traversal_and_accents() -> None:
    meeting = MeetingRecord(
        id=42,
        data=datetime(2026, 8, 20, 15, 0, tzinfo=UTC),
        titulo="../../etc/passwd — Reunião São Paulo!",
    )
    filename = build_export_filename(meeting, "md")
    assert "/" not in filename
    assert "\\" not in filename
    assert ".." not in filename
    assert filename.startswith("2026-08-20_42_")
    assert filename.endswith(".md")
    assert "sao-paulo" in filename

    symbols_only = MeetingRecord(
        id=99,
        data=datetime(2026, 8, 20, 15, 0, tzinfo=UTC),
        titulo="!!!///???",
    )
    assert build_export_filename(symbols_only, "txt") == "2026-08-20_99_meeting-99.txt"


def test_write_transcript_export_creates_parents_and_writes_utf8_lf(tmp_path: Path) -> None:
    meeting = _sample_meeting()
    out_txt = tmp_path / "exports" / "nested" / build_export_filename(meeting, "txt")
    out_md = tmp_path / "exports" / "nested" / build_export_filename(meeting, "md")

    written_txt = write_transcript_export(meeting, "txt", out_txt)
    written_md = write_transcript_export(meeting, "md", out_md)

    assert written_txt == out_txt
    assert written_md == out_md
    raw_txt = out_txt.read_bytes()
    raw_md = out_md.read_bytes()
    assert b"\r\n" not in raw_txt
    assert b"\r\n" not in raw_md
    assert "apresentação" in raw_txt.decode("utf-8")
    assert "Revisão final concluída" in raw_md.decode("utf-8")
