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
