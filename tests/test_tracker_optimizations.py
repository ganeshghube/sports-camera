"""Regression tests for single-frame detection, red/white color ID, motor fixes, and YouTube/video-test integration."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import cv2
import numpy as np

from ai import ball_tracker as bt
from hardware.stepper_gpio import GpioStepperPanTilt, ULN2003PanTilt


def test_select_best_ball_does_not_fallback_to_oversized_boxes():
    dets = [{"box": (0, 0, 500, 500), "confidence": 0.95}]
    assert bt.select_best_ball(dets, frame_w=1280, frame_h=720) is None


def test_classify_red_and_white_balls_and_reject_green_turf():
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    frame[:, :] = (40, 125, 40)  # green turf

    # Red ball at (40..70, 40..70)
    cv2.circle(frame, (55, 55), 14, (25, 25, 210), -1)
    c_red, ok_red, adj_red = bt.classify_ball_color(frame, (40, 40, 70, 70))
    assert c_red == "red" and ok_red is True and adj_red > 0

    # White ball at (120..150, 40..70)
    cv2.circle(frame, (135, 55), 14, (245, 245, 245), -1)
    c_wht, ok_wht, adj_wht = bt.classify_ball_color(frame, (120, 40, 150, 70))
    assert c_wht == "white" and ok_wht is True and adj_wht > 0

    # Pure green turf false positive
    _, ok_green, _ = bt.classify_ball_color(frame, (10, 150, 40, 180))
    assert ok_green is False


def test_static_false_positive_suppresses_stationary_shoe_over_moving_ball():
    sfp = bt.StaticFalsePositiveTracker(radius_px=8.0, trigger_count=5)
    # 5 stationary low-conf hits at (200, 300)
    for _ in range(5):
        pen = sfp.penalty(200, 300, 0.40)
    assert pen < 0
    dets = [
        {"box": (190, 290, 210, 310), "confidence": 0.45},  # static shoe
        {"box": (600, 200, 622, 222), "confidence": 0.42},  # moving ball
    ]
    best = bt.select_best_ball(dets, 1280, 720, static_fp=sfp)
    assert best is not None and abs(best["x"] - 611) < 5


def test_motor_directions_and_uln2003_import():
    pan_l, _ = bt.calculate_pan_tilt(100, 360, 1280, 720)
    pan_r, _ = bt.calculate_pan_tilt(1180, 360, 1280, 720)
    _, tilt_u = bt.calculate_pan_tilt(640, 80, 1280, 720)
    _, tilt_d = bt.calculate_pan_tilt(640, 640, 1280, 720)
    assert pan_l < 0 and pan_r > 0
    assert tilt_u != 0 and tilt_d == -tilt_u
    assert callable(GpioStepperPanTilt) and callable(ULN2003PanTilt)


def test_on_command_return_pitch_home_declares_nonlocal_follow_engaged():
    src = Path("ai/ball_tracker.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    main_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    on_cmd = next(n for n in main_fn.body if isinstance(n, ast.FunctionDef) and n.name == "on_command")
    nonlocals = {name for node in on_cmd.body if isinstance(node, ast.Nonlocal) for name in node.names}
    assert "follow_engaged" in nonlocals


def test_video_test_routes_and_youtube_training_routes_registered():
    from backend.server import app
    from backend.training_router import inspect_youtube_video

    paths = set()
    for r in app.routes:
        if getattr(r, "path", ""):
            paths.add(r.path)
        elif hasattr(r, "original_router"):
            for sub in r.original_router.routes:
                if getattr(sub, "path", ""):
                    paths.add(sub.path)
    assert "/api/camera/video-test/start" in paths
    assert "/api/camera/video-test/upload" in paths
    assert "/api/camera/video-test/stop" in paths
    assert "/api/training/youtube/check" in paths
    assert "/api/training/youtube/import" in paths

    bad = inspect_youtube_video("https://example.com/not-youtube")
    assert bad["ok"] is False

    tr_src = Path("backend/training_router.py").read_text(encoding="utf-8")
    assert "import os" in tr_src
    assert "_validate_candidate_model" in tr_src


def test_video_test_disables_motors_and_system_backup_creates_parents():
    bt_src = Path("ai/ball_tracker.py").read_text(encoding="utf-8")
    assert "if is_video_test:" in bt_src
    assert "DISABLED (VIDEO TEST)" in bt_src
    sys_src = Path("backend/system.py").read_text(encoding="utf-8")
    assert "(backup / rel).parent.mkdir(parents=True, exist_ok=True)" in sys_src


def test_live_preview_stability_against_transient_tracker_disconnects():
    bt_src = Path("ai/ball_tracker.py").read_text(encoding="utf-8")
    assert "ws.settimeout(2.0)" in bt_src
    assert "websocket.WebSocketTimeoutException" in bt_src
    srv_src = Path("backend/server.py").read_text(encoding="utf-8")
    assert "self.camera_requested = False" in srv_src
    assert '"camera_running": bool(tr.camera_requested)' in srv_src
    prev_src = Path("frontend/preview.html").read_text(encoding="utf-8")
    assert "transientAiDrop" in prev_src
    assert "disconnectGraceTimer" in prev_src


def test_roi_sizing_and_fast_jump_recovery():
    det = bt.Detector()
    det.predict_device = "cpu"
    det.dynamic_imgsz = True
    det.effective_imgsz = 416
    assert det.roi_imgsz(320) <= 320
    assert det.roi_imgsz(240) == 256

    trk = bt.BallTracker()
    t0 = 100.0
    trk.update({"x": 200, "y": 300, "confidence": 0.65, "box": (190, 290, 210, 310)}, now=t0 + 0.05, t_cap=t0)
    trk.update({"x": 250, "y": 300, "confidence": 0.65, "box": (240, 290, 260, 310)}, now=t0 + 0.15, t_cap=t0 + 0.10)
    g_short = trk.gate_px(t0 + 0.18, frame_w=1280)
    g_long = trk.gate_px(t0 + 0.45, frame_w=1280)
    assert g_long > g_short

    # Fast hit outside 3.2 * gate with solid confidence (0.38) must NOT be deleted
    dets = [{"box": (980, 180, 1002, 202), "confidence": 0.38}]
    picked = bt.select_best_ball(dets, frame_w=1280, frame_h=720, prev_x=250, prev_y=300, gate_px=60)
    assert picked is not None and abs(picked["x"] - 991) < 2

    # Ensure _inference_loop runs single-pass per cycle (no double YOLO call)
    bt_src = Path("ai/ball_tracker.py").read_text(encoding="utf-8")
    tree = ast.parse(bt_src)
    main_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    inf_fn = next(n for n in main_fn.body if isinstance(n, ast.FunctionDef) and n.name == "_inference_loop")
    inf_src = ast.get_source_segment(bt_src, inf_fn) or ""
    assert inf_src.count("_detect_roi(") == 1
    assert inf_src.count("detector.detect(") == 1


def test_upload_model_rejects_non_yolo_checkpoint_preserving_active_model():
    import tempfile
    import torch
    from backend import training_router as tr

    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        bad_pt = tmp_path / "weights.pt"
        torch.save({"model": {"layer": torch.zeros(200, 200)}, "args": {"dataset_file": "roboflow"}}, bad_pt)
        raised = False
        try:
            tr._validate_yolo_checkpoint(bad_pt)
        except TypeError as exc:
            raised = True
            assert "raw state_dict" in str(exc)
        assert raised
        tr_src = Path("backend/training_router.py").read_text(encoding="utf-8")
        assert "_validate_yolo_checkpoint(tmp_pt)" in tr_src


def test_prune_training_artifacts_removes_old_runs_and_duplicate_backups():
    import tempfile
    from backend import training_router as tr

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        runs_detect = tmp / "runs" / "detect"
        for idx, nm in enumerate(("run_old", "run_new")):
            w = runs_detect / nm / "weights"
            w.mkdir(parents=True)
            (w / "best.pt").write_bytes(b"BEST")
            (w / "last.pt").write_bytes(b"LAST")
            (w / "epoch0.pt").write_bytes(b"E0")
        bkp = tmp / "models" / "backup"
        for idx, nm in enumerate(("20261201_100000", "20261202_100000", "20261202_110000")):
            d = bkp / nm
            d.mkdir(parents=True)
            (d / "best.pt").write_bytes(b"SAME_BYTES" if idx < 2 else b"OTHER_BYTES")

        prev_root, prev_bkp = tr.ROOT, tr.BACKUP_DIR
        tr.ROOT = tmp
        tr.BACKUP_DIR = bkp
        try:
            tr._prune_training_artifacts(keep_backups=5, keep_runs=1)
            assert not (runs_detect / "run_old").exists()
            assert (runs_detect / "run_new" / "weights" / "best.pt").exists()
            assert not (runs_detect / "run_new" / "weights" / "epoch0.pt").exists()
            assert not (runs_detect / "run_new" / "weights" / "last.pt").exists()
            remaining = sorted(p.name for p in bkp.iterdir() if p.is_dir())
            assert len(remaining) == 2
        finally:
            tr.ROOT = prev_root
            tr.BACKUP_DIR = prev_bkp


def test_http_prefetch_absorbs_cdn_stall_and_prefers_smooth_h264_stream():
    import time
    from backend.training_router import _select_best_video_stream

    # 1. Verify 720p H.264 (avc1) is chosen ahead of heavy 1080p AV1 for CPU-smooth preview
    chosen = _select_best_video_stream({
        "formats": [
            {"url": "https://cdn/av1_1080.mp4", "ext": "mp4", "height": 1080, "vcodec": "av01.0.08M", "protocol": "https", "tbr": 4000},
            {"url": "https://cdn/h264_720.mp4", "ext": "mp4", "height": 720, "vcodec": "avc1.64001f", "protocol": "https", "tbr": 1800},
            {"url": "https://cdn/h264_360.mp4", "ext": "mp4", "height": 360, "vcodec": "avc1.42001e", "protocol": "https", "tbr": 600},
        ]
    })
    assert chosen == "https://cdn/h264_720.mp4"

    # 2. Verify _PrefetchVideoCapture buffers ahead across a simulated 0.35s HTTP chunk pause
    class _StallingCap:
        def __init__(self):
            self.i = 0
            self.opened = True

        def isOpened(self):
            return self.opened

        def read(self):
            self.i += 1
            if self.i == 12:
                time.sleep(0.35)
            return True, np.full((32, 32, 3), self.i % 255, dtype=np.uint8)

        def get(self, _):
            return 30.0

        def set(self, *_):
            return True

        def release(self):
            self.opened = False

    pf = bt._PrefetchVideoCapture(_StallingCap(), max_buffer=30)
    try:
        time.sleep(0.15)  # let first burst buffer before hitting stall at frame 12
        t0 = time.perf_counter()
        got = 0
        for _ in range(10):
            ok, frm = pf.read()
            if ok and frm is not None:
                got += 1
        elapsed = time.perf_counter() - t0
        assert got == 10
        assert elapsed < 0.25  # absorbed without waiting on network stall
    finally:
        pf.release()
