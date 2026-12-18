"""Tests for local frontend static assets, HTML structure and integrated API flow."""

from __future__ import annotations

import re

from test_web_api import _build_test_client

from audio.models import AudioChunk


def test_frontend_static_assets_served_with_expected_content_types() -> None:
    client, _ = _build_test_client()
    expected_assets = [
        ("/", "text/html"),
        ("/static/index.html", "text/html"),
        ("/static/styles.css", "text/css"),
        ("/static/state.js", "javascript"),
        ("/static/api.js", "javascript"),
        ("/static/ws.js", "javascript"),
        ("/static/app.js", "javascript"),
    ]

    with client:
        for path, expected_ct in expected_assets:
            resp = client.get(path, headers={"Origin": "https://evil.example"})
            assert resp.status_code == 200, f"Expected 200 for {path}, got {resp.status_code}"
            assert expected_ct in resp.headers["content-type"].lower(), (
                f"Unexpected content-type for {path}: {resp.headers['content-type']}"
            )
            assert "access-control-allow-origin" not in resp.headers
            assert len(resp.text.strip()) > 0


def test_index_html_structure_accessibility_and_zero_external_cdns() -> None:
    client, _ = _build_test_client()
    with client:
        html = client.get("/").text

    assert "<title>" in html and "Record Meet" in html
    assert "data:image/svg+xml" in html
    assert '<link rel="stylesheet" href="/static/styles.css">' in html
    assert '<script type="module" src="/static/app.js"></script>' in html

    # Required accessible tab navigation
    assert 'role="tablist"' in html
    assert 'role="tab"' in html
    assert 'role="tabpanel"' in html
    for label in ("Ao vivo", "Reuniões", "Exportar"):
        assert label in html

    # Essential controls and containers
    required_ids = (
        "status-badge",
        "elapsed-time",
        "device-mode",
        "ws-badge",
        "banners-container",
        "notifications-container",
        "meeting-title-input",
        "save-wav-toggle",
        "capture-mic-toggle",
        "source-chip",
        "source-name",
        "btn-record",
        "btn-stop",
        "btn-new-transcription",
        "live-transcript-list",
        "btn-scroll-bottom",
        "voices-list",
        "meetings-list",
        "detail-transcript-list",
        "export-meeting-select",
        "btn-download-txt",
        "btn-download-md",
        "export-preview-content",
    )
    for elem_id in required_ids:
        assert f'id="{elem_id}"' in html, f"Missing element id={elem_id}"

    assert "Gravar" in html
    assert "Parar" in html
    assert "Nova transcrição" in html
    assert "Incluir microfone" in html
    assert "Microfone" in html

    # No external CDN scripts, stylesheets, or links
    external_refs = re.findall(r"""(?:src|href)\s*=\s*["']https?://""", html, flags=re.IGNORECASE)
    assert external_refs == [], f"Found external asset references: {external_refs}"


def test_frontend_js_avoids_inner_html_injection() -> None:
    client, _ = _build_test_client()
    js_paths = ("/static/state.js", "/static/api.js", "/static/ws.js", "/static/app.js")
    with client:
        for path in js_paths:
            source = client.get(path).text
            assert "innerHTML" not in source, f"Found forbidden innerHTML usage in {path}"


def test_frontend_and_api_integrated_flow_without_open_cors() -> None:
    chunk = AudioChunk(
        pcm_s16le=b"\x00\x00" * 1600,
        sample_rate=16000,
        channels=1,
        sample_width=2,
        sequence=0,
        timestamp_s=10.0,
        duration_s=1.0,
        sink_name="alsa_output.default",
    )
    client, _ = _build_test_client(chunks_to_emit=[chunk])
    evil_origin = {"Origin": "https://untrusted.example"}

    with client:
        root_resp = client.get("/", headers=evil_origin)
        assert root_resp.status_code == 200
        assert "access-control-allow-origin" not in root_resp.headers

        status_resp = client.get("/api/status", headers=evil_origin)
        assert status_resp.status_code == 200
        assert "access-control-allow-origin" not in status_resp.headers
        assert status_resp.json()["state"] == "idle"

        start_resp = client.post(
            "/api/recordings/start",
            json={"titulo": "Daily Frontend", "save_wav": False},
        )
        assert start_resp.status_code == 200
        meeting_id = start_resp.json()["meeting"]["id"]

        stop_resp = client.post("/api/recordings/stop")
        assert stop_resp.status_code == 200

        rename_resp = client.patch(
            f"/api/meetings/{meeting_id}/voices/Voz%201",
            json={"name": "Marina"},
        )
        assert rename_resp.status_code == 200
        assert rename_resp.json()["speaker_name"] == "Marina"

        detail_resp = client.get(f"/api/meetings/{meeting_id}")
        assert detail_resp.status_code == 200
        assert detail_resp.json()["segments"][0]["speaker_name"] == "Marina"

        txt_resp = client.get(f"/api/meetings/{meeting_id}/export?format=txt")
        assert txt_resp.status_code == 200
        assert "[00:10] Marina: Fala 0" in txt_resp.text

        md_resp = client.get(f"/api/meetings/{meeting_id}/export?format=md")
        assert md_resp.status_code == 200
        assert "[00:10] **Marina**: Fala 0" in md_resp.text
