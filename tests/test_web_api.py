"""Real loopback HTTP + WebSocket integration tests for HandSign Web Studio API."""

from __future__ import annotations

import base64
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import struct
from threading import Thread
import time
import urllib.error
import urllib.request

import av
import cv2
import numpy as np
import pytest
import uvicorn
from websockets.sync.client import connect as ws_connect

from api.app import create_app
from recognition.dynamic_jz import default_dynamic_model_path
from recognition.live_confidence import DEFAULT_NUMBERS_V1_MODEL
from recognition.word_body_model import default_body_word_model


HAS_DYNAMIC_MODEL = (default_dynamic_model_path() / "model.json").is_file()
HAS_NUMBERS_MODEL = (DEFAULT_NUMBERS_V1_MODEL / "model.json").is_file()
HAS_WORD_MODEL = (default_body_word_model() / "model.json").is_file()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextmanager
def _running_server(session_store: Path):
    port = _free_port()
    app = create_app(session_store_path=session_store)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1.0) as resp:
                if resp.status == 200:
                    break
        except (OSError, urllib.error.URLError):
            time.sleep(0.05)
    else:
        server.should_exit = True
        raise RuntimeError("Uvicorn test server failed to start.")
    try:
        yield f"http://127.0.0.1:{port}", f"ws://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def _http_json(url: str, *, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _multipart_upload(url: str, field_name: str, filename: str, content: bytes, extra_fields: dict[str, str]) -> tuple[int, dict]:
    boundary = "----HandSignBoundary7e2b91"
    chunks: list[bytes] = []
    for k, v in extra_fields.items():
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    chunks.append(
        (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field_name}\"; filename=\"{filename}\"\r\n"
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode("utf-8")
        + content
        + b"\r\n"
    )
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    payload = b"".join(chunks)
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_health_capabilities_and_sessions_crud(tmp_path: Path) -> None:
    store = tmp_path / "sessions.json"
    with _running_server(store) as (base_url, ws_base):
        code, health = _http_json(f"{base_url}/api/health")
        assert code == 200
        assert health["status"] == "ok"

        code, caps = _http_json(f"{base_url}/api/capabilities")
        assert code == 200
        assert len(caps["supported"]["letters"]) == 26
        dyn = [item for item in caps["supported"]["letters"] if item["dynamic"]]
        assert {item["letter"] for item in dyn} == {"J", "Z"}
        assert len(caps["supported"]["numbers"]) == 10
        assert caps["models"]["word"]["available"] is HAS_WORD_MODEL
        if HAS_WORD_MODEL:
            assert "HELLO" in caps["supported"]["words"]
            assert "THANK YOU" in caps["supported"]["words"]
        assert caps["confidence_states"] == ["CONFIRMED", "TENTATIVE", "UNCERTAIN", "UNKNOWN"]

        # History starts genuinely empty (no mock sessions).
        code, sess = _http_json(f"{base_url}/api/sessions")
        assert code == 200
        assert sess["sessions"] == []

        # Empty text rejected.
        code, err = _http_json(f"{base_url}/api/sessions", method="POST", body={"mode": "word", "text": "   "})
        assert code == 400
        assert "error" in err

        # Create, list, delete session.
        code, created = _http_json(
            f"{base_url}/api/sessions",
            method="POST",
            body={"mode": "word", "text": "HELLO THANK YOU", "avg_confidence": 91},
        )
        assert code == 201
        sid = created["session"]["id"]

        code, sess = _http_json(f"{base_url}/api/sessions")
        assert code == 200
        assert len(sess["sessions"]) == 1
        assert sess["sessions"][0]["text"] == "HELLO THANK YOU"

        code, _ = _http_json(f"{base_url}/api/sessions/{sid}", method="DELETE")
        assert code == 200

        code, sess = _http_json(f"{base_url}/api/sessions")
        assert code == 200
        assert sess["sessions"] == []


def test_live_websocket_alphabet_numbers_word_and_error_handling(tmp_path: Path) -> None:
    store = tmp_path / "ws_sessions.json"
    sample_img = Path("dataset/raw/alphabet-candidates/multimodal/v2/Dataset/English/RGB/C/10.jpg")
    if not sample_img.is_file():
        sample_img = Path("dataset/raw/alphabet-candidates/multimodal/v2/Dataset/English/RGB/C/1.jpg")
    with _running_server(store) as (_base_url, ws_base):
        with ws_connect(f"{ws_base}/ws/live?mode=alphabet&landmarks=true", open_timeout=10) as ws:
            ready = json.loads(ws.recv(timeout=10))
            assert ready["type"] == "ready"
            assert ready["models"]["alphabet_loaded"] is True
            assert ready["models"]["dynamic_jz_loaded"] is HAS_DYNAMIC_MODEL
            assert ready["models"]["numbers_loaded"] is HAS_NUMBERS_MODEL
            assert ready["models"]["word_loaded"] is HAS_WORD_MODEL

            # Blank frame -> safely reports NO_HAND.
            blank = np.zeros((240, 320, 3), dtype=np.uint8)
            ok, enc = cv2.imencode(".jpg", blank)
            assert ok
            b64_blank = "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("ascii")
            ws.send(json.dumps({"type": "frame", "image": b64_blank}))
            pred_blank = json.loads(ws.recv(timeout=10))
            assert pred_blank["type"] == "prediction"
            assert pred_blank["recognition_state"] == "NO_HAND"
            assert pred_blank["detected_hands"] == 0

            # Real sign hold via WebSocket: holding C stays live GREY CANDIDATE (TENTATIVE, no Sentence Builder emit);
            # lowering/leaving downward finalizes C ONCE as CONFIRMED without duplicates.
            if sample_img.is_file():
                raw_bgr = cv2.imread(str(sample_img))
                assert raw_bgr is not None
                hand_patch = cv2.resize(raw_bgr, (320, 320))
                raised_canvas = np.zeros((640, 480, 3), dtype=np.uint8)
                raised_canvas[30:350, 80:400] = hand_patch
                ok_up, enc_up = cv2.imencode(".jpg", raised_canvas)
                assert ok_up
                b64_up = "data:image/jpeg;base64," + base64.b64encode(enc_up.tobytes()).decode("ascii")

                lowered_canvas = np.zeros((640, 480, 3), dtype=np.uint8)
                lowered_canvas[300:620, 80:400] = hand_patch
                ok_low, enc_low = cv2.imencode(".jpg", lowered_canvas)
                assert ok_low
                b64_low = "data:image/jpeg;base64," + base64.b64encode(enc_low.tobytes()).decode("ascii")

                states: list[str] = []
                lifecycles: list[str] = []
                accepted_labels: list[str] = []
                for _ in range(7):
                    ws.send(json.dumps({"type": "frame", "image": b64_up}))
                    pred_c = json.loads(ws.recv(timeout=10))
                    assert pred_c["type"] == "prediction"
                    assert pred_c["candidate"] == "C"
                    assert pred_c["landmarks"] is not None
                    assert len(pred_c["landmarks"]["hands"]) >= 1
                    states.append(pred_c["recognition_state"])
                    lifecycles.append(str(pred_c.get("lifecycle_state")))
                    assert pred_c["label"] is None
                    if pred_c.get("accepted_event"):
                        accepted_labels.append(pred_c["accepted_event"]["label"])
                    time.sleep(0.055)
                assert all(s in ("TENTATIVE", "UNCERTAIN") for s in states)
                assert "CANDIDATE" in lifecycles
                assert accepted_labels == []

                # Now simulate hand lowered toward bottom & exiting cleanly -> finalizes C ONCE!
                for frame_b64 in (b64_low, b64_low, b64_low, b64_blank, b64_blank, b64_blank):
                    ws.send(json.dumps({"type": "frame", "image": frame_b64}))
                    pred_fin = json.loads(ws.recv(timeout=10))
                    if pred_fin.get("accepted_event"):
                        accepted_labels.append(pred_fin["accepted_event"]["label"])
                        states.append(pred_fin["recognition_state"])
                    time.sleep(0.055)
                assert accepted_labels == ["C"]
                assert "CONFIRMED" in states

            # Switch to Numbers mode and hide landmarks without disabling recognition.
            ws.send(json.dumps({"type": "config", "mode": "numbers", "show_landmarks": False}))
            ack = json.loads(ws.recv(timeout=5))
            assert ack["type"] == "config_ack"
            assert ack["mode"] == "numbers"

            ws.send(json.dumps({"type": "frame", "image": b64_blank}))
            pred_num = json.loads(ws.recv(timeout=10))
            assert pred_num["mode"] == "numbers"
            assert pred_num["landmarks"] is None

            # Switch to Word mode and verify body-aware tracker status.
            ws.send(json.dumps({"type": "config", "mode": "word", "show_landmarks": True}))
            ack_w = json.loads(ws.recv(timeout=5))
            assert ack_w["mode"] == "word"

            ws.send(json.dumps({"type": "frame", "image": b64_blank}))
            pred_word = json.loads(ws.recv(timeout=10))
            assert pred_word["mode"] == "word"
            assert pred_word["word_diagnostics"] is not None
            assert pred_word["word_diagnostics"]["body_aware_active"] is HAS_WORD_MODEL

            # Invalid host camera index must send an error cleanly instead of crashing.
            ws.send(json.dumps({"type": "config", "source": "host", "camera_index": 99}))
            msgs = [json.loads(ws.recv(timeout=5)) for _ in range(2)]
            assert any(m.get("type") == "error" for m in msgs)

        # Verify clean WebSocket reconnection works on the same server.
        with ws_connect(f"{ws_base}/ws/live?mode=alphabet", open_timeout=10) as ws2:
            ready2 = json.loads(ws2.recv(timeout=10))
            assert ready2["type"] == "ready"


def test_image_and_video_analysis_endpoints_and_tts(tmp_path: Path) -> None:
    store = tmp_path / "media_sessions.json"
    sample_img = Path("dataset/raw/alphabet-candidates/multimodal/v2/Dataset/English/RGB/C/1.jpg")
    with _running_server(store) as (base_url, ws_base):
        # Built SPA index & PWA manifest served cleanly when frontend/dist exists.
        dist_index = Path("frontend/dist/index.html")
        if dist_index.is_file():
            with urllib.request.urlopen(f"{base_url}/", timeout=5) as resp:
                html = resp.read().decode("utf-8")
                assert resp.status == 200
                assert "HandSign ISL Studio" in html
            with urllib.request.urlopen(f"{base_url}/manifest.webmanifest", timeout=5) as resp:
                manifest = json.loads(resp.read().decode("utf-8"))
                assert manifest["short_name"] == "HandSign"

        # Image upload with route='word' gives clear honest notice (422).
        blank = np.zeros((160, 160, 3), dtype=np.uint8)
        ok, enc = cv2.imencode(".jpg", blank)
        assert ok
        code, word_err = _multipart_upload(
            f"{base_url}/api/analyze/image",
            "file",
            "frame.jpg",
            enc.tobytes(),
            {"route": "word"},
        )
        assert code == 422
        assert word_err["ok"] is False

        if sample_img.is_file():
            code, img_res = _multipart_upload(
                f"{base_url}/api/analyze/image",
                "file",
                "C_sign.jpg",
                sample_img.read_bytes(),
                {"route": "alphabet", "overlay": "true"},
            )
            assert code == 200
            assert img_res["ok"] is True
            assert img_res["decision"]["state"] == "CONFIRMED"
            assert img_res["decision"]["label"] == "C"
            assert img_res["overlay_image"].startswith("data:image/jpeg;base64,")

        # Write a short real MP4 video clip and test background video analysis job polling.
        vid_path = tmp_path / "clip.mp4"
        frame_bgr = cv2.imread(str(sample_img)) if sample_img.is_file() else blank
        h, w = frame_bgr.shape[:2]
        with av.open(str(vid_path), "w") as container:
            stream = container.add_stream("mpeg4", rate=15)
            stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
            video_frame = av.VideoFrame.from_ndarray(frame_bgr, format="bgr24")
            for _ in range(10):
                container.mux(stream.encode(video_frame))
            container.mux(stream.encode())

        code, started = _multipart_upload(
            f"{base_url}/api/analyze/video",
            "file",
            "clip.mp4",
            vid_path.read_bytes(),
            {"route": "alphabet"},
        )
        assert code == 202
        job_id = started["job_id"]
        deadline = time.monotonic() + 25.0
        final_job = started
        while time.monotonic() < deadline:
            _, final_job = _http_json(f"{base_url}/api/analyze/video/{job_id}")
            if final_job["status"] in ("completed", "error", "cancelled"):
                break
            time.sleep(0.15)
        assert final_job["status"] == "completed"
        assert final_job["result"]["decoded_frames"] >= 1

        # TTS empty rejection & stop safety.
        code, tts_empty = _http_json(f"{base_url}/api/tts/speak", method="POST", body={"text": "   "})
        assert code == 400
        assert tts_empty["ok"] is False
        code, stop_res = _http_json(f"{base_url}/api/tts/stop", method="POST", body={})
        assert code == 200
        assert stop_res["ok"] is True

        # Binary HSF2 JPEG frames with seq + RTT timestamp & Word Mode temporal diagnostics.
        with ws_connect(f"{ws_base}/ws/live?mode=word", open_timeout=20) as sock:
            ready_word = json.loads(sock.recv(timeout=20))
            assert ready_word["type"] == "ready"
            assert ready_word["mode"] == "word"
            sock.send(json.dumps({"type": "config", "mode": "word", "target_fps": 30}))
            ack = json.loads(sock.recv(timeout=10))
            assert ack["type"] == "config_ack"

            sent_ms = 1_760_000_000_123.5
            header = struct.pack("<4sId", b"HSF2", 42, sent_ms)
            sock.send(header + enc.tobytes())
            pred = json.loads(sock.recv(timeout=20))
            assert pred["type"] == "prediction"
            assert pred["mode"] == "word"
            assert pred["frame_seq"] == 42
            assert pred["client_sent_ms"] == pytest.approx(sent_ms)
            assert pred["resolution"] == [160, 160]
            assert pred["avg_processing_ms"] >= 0.0
            assert "mediapipe_ms" in pred["stage_ms"]
            assert "inference_ms" in pred["stage_ms"]
            assert pred["temporal_status"]["continuous_active"] is True

            # Burst send 8 HSF2 frames back-to-back without awaiting -> server coalesces stale pending slots
            for seq_num in range(100, 108):
                hdr = struct.pack("<4sId", b"HSF2", seq_num, sent_ms + seq_num)
                sock.send(hdr + enc.tobytes())
            seen_seqs: list[int] = []
            max_dropped = 0
            while not seen_seqs or seen_seqs[-1] < 107:
                pkt = json.loads(sock.recv(timeout=10))
                if pkt.get("type") == "prediction" and pkt.get("frame_seq") is not None:
                    seen_seqs.append(int(pkt["frame_seq"]))
                    max_dropped = max(max_dropped, int(pkt.get("server_dropped_frames") or 0))
            assert seen_seqs[-1] == 107
            assert len(seen_seqs) <= 8
            assert max_dropped >= 1 or len(seen_seqs) < 8


def test_live_engine_emits_scoreless_dynamic_jz_event_without_typeerror() -> None:
    from unittest.mock import MagicMock
    from api.live_engine import LiveRecognitionSession, LoadedModelsCache
    from recognition.dynamic_jz import MotionDecision
    from recognition.sign_events import SignEvent

    cache = LoadedModelsCache()
    cache.ensure_loaded()
    session = LiveRecognitionSession(cache, mode="alphabet")
    fake_det = MagicMock()
    fake_det.detect.return_value = ()
    session._detector = fake_det
    session._configure_mode("alphabet")

    jz_event = SignEvent("J", 100, 620, 520, 14, 520, None, 1)
    session._dynamic = MagicMock()
    session._dynamic.model.max_distance = 0.5275
    session._dynamic.segmenter.in_progress = False
    session._dynamic.is_feedback_active.return_value = True
    session._dynamic.last_decision = MotionDecision("J", "J", 0.34, "Z", 0.92, "recognized")
    session._dynamic.note = "J/Z accepted J"
    session._dynamic.distance = 0.34
    session._dynamic.temporal_snapshot.return_value = None
    session._dynamic.update.return_value = (jz_event, (jz_event,))

    out = session.process_bgr_frame(np.zeros((120, 160, 3), dtype=np.uint8))
    assert out["accepted_event"] is not None
    assert out["accepted_event"]["label"] == "J"
    assert isinstance(out["accepted_event"]["score"], float)
    assert out["recognition_state"] == "CONFIRMED"
