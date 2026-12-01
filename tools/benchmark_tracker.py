#!/usr/bin/env python3
"""Repeatable performance, accuracy, false-positive, and motor-direction benchmark.

Measures:
  - Cold first-frame latency & warm single-frame inference time / FPS
  - End-to-end pipeline latency (detect -> select -> track -> motor command)
  - Real training_frames positive recall & negative false-positive rate
  - Synthetic fast-moving red & white ball accuracy, color ID, continuity, FP rate
  - Coordinate mapping & motor direction verification
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai import ball_tracker as bt  # noqa: E402


def _make_pitch_frame(w=1280, h=720, distractors=True, seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Green turf + central tan pitch strip
    img[:, :] = (46, 118, 42)
    cv2.rectangle(img, (w // 2 - 110, 80), (w // 2 + 110, h - 40), (150, 178, 200), -1)
    # Crease white lines
    cv2.line(img, (w // 2 - 130, 180), (w // 2 + 130, 180), (242, 242, 242), 3)
    cv2.line(img, (w // 2 - 130, h - 130), (w // 2 + 130, h - 130), (242, 242, 242), 3)
    if distractors:
        # White advertising boards & sightscreen
        cv2.rectangle(img, (40, 20), (360, 75), (245, 245, 245), -1)
        cv2.putText(img, "CRICKET LIVE", (55, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
        # White jersey / pad / shoe shapes near pitch
        cv2.rectangle(img, (w // 2 - 50, 220), (w // 2 - 10, 310), (245, 245, 245), -1)
        cv2.ellipse(img, (w // 2 - 30, 325), (14, 7), 0, 0, 360, (250, 250, 250), -1)
        # Subtle noise
        noise = rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def _draw_ball(img, cx, cy, radius=11, color="red", blur_dx=8):
    out = img.copy()
    bgr = (30, 30, 210) if color == "red" else (246, 246, 246)
    cv2.circle(out, (int(cx), int(cy)), radius, bgr, -1, cv2.LINE_AA)
    # Seam / shading for realism
    seam = (225, 225, 225) if color == "red" else (195, 195, 205)
    cv2.ellipse(out, (int(cx), int(cy)), (radius, max(2, radius // 3)), 20, 0, 180, seam, 1, cv2.LINE_AA)
    if blur_dx > 0:
        patch_r = radius + blur_dx + 2
        x1, y1 = max(0, int(cx) - patch_r), max(0, int(cy) - patch_r)
        x2, y2 = min(out.shape[1], int(cx) + patch_r), min(out.shape[0], int(cy) + patch_r)
        if x2 > x1 and y2 > y1:
            k = max(3, int(blur_dx) | 1)
            kernel = np.zeros((k, k), dtype=np.float32)
            kernel[k // 2, :] = 1.0 / k
            out[y1:y2, x1:x2] = cv2.filter2D(out[y1:y2, x1:x2], -1, kernel)
    return out


def _iou(box, gt_xyxy):
    ax1, ay1, ax2, ay2 = box
    bx1, by1, bx2, by2 = gt_xyxy
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def bench_real_frames(detector: bt.Detector, conf_gate: float):
    img_dir = ROOT / "data" / "training_frames" / "images"
    lbl_dir = ROOT / "data" / "training_frames" / "labels"
    if not img_dir.exists():
        return {"available": False}
    imgs = sorted(img_dir.glob("*.jpg"))
    if not imgs:
        return {"available": False}

    pos_total = pos_hit = pos_missed = 0
    neg_total = neg_fp = 0
    inf_ms_list = []
    e2e_ms_list = []
    tracker = bt.BallTracker()

    for img_p in imgs:
        frame = cv2.imread(str(img_p))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        tracker.reset()
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        gt_boxes = []
        if lbl_p.exists():
            txt = lbl_p.read_text(encoding="utf-8").strip()
            for line in txt.splitlines():
                parts = line.split()
                if len(parts) == 5:
                    _, cx, cy, bw, bh = [float(x) for x in parts]
                    gt_boxes.append((
                        (cx - bw / 2) * w, (cy - bh / 2) * h,
                        (cx + bw / 2) * w, (cy + bh / 2) * h,
                    ))

        t0 = time.perf_counter()
        dets = detector.detect(frame)
        t_inf = (time.perf_counter() - t0) * 1000.0
        ball = bt.select_best_ball(dets, w, h, tracker.filtered_x, tracker.filtered_y, frame=frame) if "frame" in bt.select_best_ball.__code__.co_varnames else bt.select_best_ball(dets, w, h, tracker.filtered_x, tracker.filtered_y)
        if ball is not None and ball.get("confidence", 0.0) < conf_gate:
            ball = None
        tracker.update(ball)
        if ball is not None:
            bt.calculate_pan_tilt(ball["x"], ball["y"], w, h)
        t_e2e = (time.perf_counter() - t0) * 1000.0

        inf_ms_list.append(t_inf)
        e2e_ms_list.append(t_e2e)

        if gt_boxes:
            pos_total += 1
            if ball is not None:
                # Hit if center lies inside or close to GT box (or IoU >= 0.1)
                bx, by = ball["x"], ball["y"]
                matched = any(
                    _iou(ball["box"], gt) >= 0.10 or (gt[0] - 25 <= bx <= gt[2] + 25 and gt[1] - 25 <= by <= gt[3] + 25)
                    for gt in gt_boxes
                )
                if matched:
                    pos_hit += 1
                else:
                    pos_missed += 1
            else:
                pos_missed += 1
        else:
            neg_total += 1
            if ball is not None:
                neg_fp += 1

    mean_inf = sum(inf_ms_list) / max(1, len(inf_ms_list))
    mean_e2e = sum(e2e_ms_list) / max(1, len(e2e_ms_list))
    return {
        "available": True,
        "frames_tested": len(inf_ms_list),
        "positive_total": pos_total,
        "positive_hits": pos_hit,
        "positive_recall": round(pos_hit / max(1, pos_total), 4),
        "missed_rate": round(pos_missed / max(1, pos_total), 4),
        "negative_total": neg_total,
        "negative_fp": neg_fp,
        "fp_rate": round(neg_fp / max(1, neg_total), 4) if neg_total else 0.0,
        "mean_inference_ms": round(mean_inf, 2),
        "mean_e2e_ms": round(mean_e2e, 2),
        "detection_fps": round(1000.0 / max(0.01, mean_inf), 2),
    }


def bench_synthetic_sequences(detector: bt.Detector, conf_gate: float):
    results = {}
    has_frame_arg = "frame" in bt.select_best_ball.__code__.co_varnames
    for color in ("red", "white"):
        tracker = bt.BallTracker()
        hits = 0
        color_ok = 0
        latencies = []
        max_streak = 0
        cur_streak = 0
        first_det_idx = None
        n_frames = 12
        for i in range(n_frames):
            base = _make_pitch_frame(1280, 720, distractors=True, seed=i)
            cx = 220 + i * 75
            cy = 240 + int(30 * np.sin(i * 0.5))
            frame = _draw_ball(base, cx, cy, radius=12, color=color, blur_dx=6)
            t0 = time.perf_counter()
            dets = detector.detect(frame)
            ball = bt.select_best_ball(dets, 1280, 720, tracker.filtered_x, tracker.filtered_y, frame=frame) if has_frame_arg else bt.select_best_ball(dets, 1280, 720, tracker.filtered_x, tracker.filtered_y)
            if ball is not None and ball.get("confidence", 0.0) < conf_gate:
                ball = None
            tracker.update(ball)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(dt_ms)
            if ball is not None and abs(ball["x"] - cx) <= 45 and abs(ball["y"] - cy) <= 45:
                hits += 1
                cur_streak += 1
                max_streak = max(max_streak, cur_streak)
                if first_det_idx is None:
                    first_det_idx = i
                if ball.get("ball_color") == color:
                    color_ok += 1
            else:
                cur_streak = 0
        results[color] = {
            "frames": n_frames,
            "hits": hits,
            "accuracy": round(hits / n_frames, 4),
            "missed_rate": round((n_frames - hits) / n_frames, 4),
            "continuity_max_streak": max_streak,
            "first_detection_frame": first_det_idx,
            "color_id_hits": color_ok,
            "mean_ms": round(sum(latencies) / len(latencies), 2),
        }

    # Pure negative sequence with white shoes/crease/banners
    neg_fp = 0
    neg_frames = 10
    tracker = bt.BallTracker()
    for i in range(neg_frames):
        frame = _make_pitch_frame(1280, 720, distractors=True, seed=100 + i)
        dets = detector.detect(frame)
        ball = bt.select_best_ball(dets, 1280, 720, tracker.filtered_x, tracker.filtered_y, frame=frame) if has_frame_arg else bt.select_best_ball(dets, 1280, 720, tracker.filtered_x, tracker.filtered_y)
        if ball is not None and ball.get("confidence", 0.0) < conf_gate:
            ball = None
        if ball is not None:
            neg_fp += 1
    results["synthetic_negative"] = {
        "frames": neg_frames,
        "false_positives": neg_fp,
        "fp_rate": round(neg_fp / neg_frames, 4),
    }
    return results


def bench_motor_and_camera():
    # Motor command latency & coordinate sign checks (no physical hardware needed)
    ctrl = bt.PanTiltController("COM5", 115200, enabled=False)
    t0 = time.perf_counter()
    for i in range(100):
        ctrl.last_command_time = 0  # bypass CONTROL_INTERVAL throttle for pure compute timing
        p, t = bt.calculate_pan_tilt(200 + i, 180 + i, 1280, 720)
        ctrl.send(p, t)
    cmd_us = (time.perf_counter() - t0) / 100 * 1e6

    # Directional mapping: left/right/up/down relative to center (640, 360)
    pan_left, _ = bt.calculate_pan_tilt(100, 360, 1280, 720)
    pan_right, _ = bt.calculate_pan_tilt(1180, 360, 1280, 720)
    _, tilt_up = bt.calculate_pan_tilt(640, 80, 1280, 720)
    _, tilt_down = bt.calculate_pan_tilt(640, 640, 1280, 720)
    pan_center, tilt_center = bt.calculate_pan_tilt(640, 360, 1280, 720)

    return {
        "motor_cmd_compute_us": round(cmd_us, 2),
        "pan_left": pan_left,
        "pan_right": pan_right,
        "tilt_up": tilt_up,
        "tilt_down": tilt_down,
        "center_deadzone": (pan_center, tilt_center),
        "pan_reverse": bt.PAN_REVERSE,
        "tilt_reverse": bt.TILT_REVERSE,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "best.pt"))
    ap.add_argument("--conf-gate", type=float, default=0.35)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    t_load0 = time.perf_counter()
    det = bt.Detector()
    loaded = det.load(args.model)
    load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)
    if not loaded:
        print(json.dumps({"error": det.error}))
        sys.exit(1)

    dummy = _make_pitch_frame(1280, 720)
    t_cold0 = time.perf_counter()
    det.detect(dummy)
    cold_ms = round((time.perf_counter() - t_cold0) * 1000.0, 2)

    warm_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        det.detect(dummy)
        warm_times.append((time.perf_counter() - t0) * 1000.0)
    warm_ms = round(sum(warm_times) / len(warm_times), 2)

    report = {
        "model": args.model,
        "device": det.device_used,
        "backend": getattr(det, "ov_version", "PyTorch"),
        "input_size": bt.INPUT_SIZE,
        "conf_threshold": bt.CONFIDENCE,
        "conf_gate": args.conf_gate,
        "model_load_ms": load_ms,
        "cold_first_frame_ms": cold_ms,
        "warm_single_frame_ms": warm_ms,
        "warm_detection_fps": round(1000.0 / max(0.01, warm_ms), 2),
        "real_training_frames": bench_real_frames(det, args.conf_gate),
        "synthetic_sequences": bench_synthetic_sequences(det, args.conf_gate),
        "motor_mapping": bench_motor_and_camera(),
    }
    txt = json.dumps(report, indent=2)
    print(txt)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
