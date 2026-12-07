"""
Cricket ball tracker: PHONE -> RTSP -> PC -> YOLO/OpenVINO -> (ESP32 pan/tilt)
                                                         and -> WebSocket -> web app

Detection / tracking / pan-tilt logic is carried over from the original script.
New: env configuration, AUTO/GPU/CPU device, independent detection/display
resolution, SHOW_DEBUG_WINDOW, camera auto-reconnect, and a failure-tolerant
WebSocket publisher (ball_detection / status) with remote commands.

Tracking improvements (this revision):
- Constant-velocity Kalman filter (time-based dt) with capture-timestamp alignment
  and innovation-adaptive maneuver response for bounces/bat impacts.
- Tracker is corrected ONLY when a NEW inference result arrives; between
    inferences it coasts.
- Motion-gated candidate selection evaluated at the exact capture timestamp.
- Colour/false-positive checks tuned for motion-blurred cricket balls.
- Reliable YouTube / HTTP video-test stream recovery and complete status payloads.

The tracker NEVER changes the official score; it only publishes detections.
"""

import json
import os
import queue
import select
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _env(name, default, cast=str):
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    if cast is bool:
        return v.strip().lower() in ("1", "true", "yes", "on")
    return cast(v)


RUNTIME_CONFIG = Path(os.environ.get("TRACKER_CONFIG_FILE", "data/tracker_config.json"))


def runtime_config():
    cfg = {}
    try:
        if RUNTIME_CONFIG.exists():
            cfg = json.loads(RUNTIME_CONFIG.read_text(encoding="utf-8"))
    except Exception:
        cfg = {}
    cfg.setdefault("camera_type", "network")
    cfg.setdefault("camera_device", 0)
    cfg.setdefault("camera_name", "")
    cfg.setdefault("rtsp_url", RTSP_URL)
    cfg.setdefault("resolution", "1920x1080")
    cfg.setdefault("fps", 60)
    cfg.setdefault("ai_device", DEVICE)
    cfg.setdefault("model_path", MODEL_PATH)
    cfg.setdefault("auto_camera_track", True)
    cfg.setdefault("min_track_confidence", 0.25)
    cfg.setdefault("ai_max_fps", AI_MAX_FPS)
    cfg.setdefault("input_size", INPUT_SIZE)
    cfg.setdefault("motor_driver", MOTOR_DRIVER)
    cfg.setdefault("pan_step_pin", PAN_STEP_PIN)
    cfg.setdefault("pan_dir_pin", PAN_DIR_PIN)
    cfg.setdefault("tilt_step_pin", TILT_STEP_PIN)
    cfg.setdefault("tilt_dir_pin", TILT_DIR_PIN)
    cfg.setdefault("video_source", "")
    cfg.setdefault("video_loop", True)
    return cfg


# ------------------------------------------------------------ CONFIGURATION
RTSP_URL = _env("RTSP_URL", "rtsp://192.168.1.219:8080/h264.sdp")
MODEL_PATH = _env("MODEL_PATH", "models/best.pt")
DEVICE = _env("DEVICE", "AUTO").upper()            # AUTO | GPU | CPU
CONFIDENCE = _env("CONFIDENCE", 0.18, float)
INPUT_SIZE = _env("INPUT_SIZE", 416, int)          # matches models/best.pt training imgsz (416)
AUTO_OPTIMIZE_IMGSZ = _env("AUTO_OPTIMIZE_IMGSZ", True, bool)
BALL_CLASS_ID = _env("BALL_CLASS_ID", 0, int)
INFERENCE_EVERY_N_FRAMES = _env("INFERENCE_EVERY_N_FRAMES", 1, int)
AI_MAX_FPS = _env("AI_MAX_FPS", 30, int)
MIN_TRACK_CONFIDENCE = _env("MIN_TRACK_CONFIDENCE", 0.30, float)
AUTO_CAMERA_TRACK = _env("AUTO_CAMERA_TRACK", True, bool)
DIGITAL_ZOOM = _env("DIGITAL_ZOOM", 1.0, float)    # 1.0 = no zoom, 2.0 = 2x zoom

SHOW_DEBUG_WINDOW = _env("SHOW_DEBUG_WINDOW", False, bool)   # local window on/off
SHOW_DEBUG_OVERLAY = _env("SHOW_DEBUG_OVERLAY", False, bool)  # extra graphics in window
DISPLAY_WIDTH = _env("DISPLAY_WIDTH", 0, int)      # 0 = native; display only
FULLSCREEN = _env("FULLSCREEN", True, bool)
WINDOW_NAME = "Cricket Phone Ball Tracker"

MAX_LOST_FRAMES = _env("MAX_LOST_FRAMES", 8, int)
TARGET_X = _env("TARGET_X", 0.50, float)
TARGET_Y = _env("TARGET_Y", 0.50, float)
DEAD_ZONE_X = _env("DEAD_ZONE_X", 0.08, float)
DEAD_ZONE_Y = _env("DEAD_ZONE_Y", 0.08, float)
MAX_PAN_SPEED = _env("MAX_PAN_SPEED", 100, int)
MAX_TILT_SPEED = _env("MAX_TILT_SPEED", 80, int)
PAN_GAIN = _env("PAN_GAIN", 140, int)
TILT_GAIN = _env("TILT_GAIN", 110, int)
MOTOR_DAMPING = _env("MOTOR_DAMPING", 0.012, float)
MOTOR_SLEW_STEP = _env("MOTOR_SLEW_STEP", 35, int)
CONTROL_INTERVAL = _env("CONTROL_INTERVAL", 0.03, float)
PAN_REVERSE = _env("PAN_REVERSE", False, bool)
TILT_REVERSE = _env("TILT_REVERSE", True, bool)
TRACK_SMOOTHING = _env("TRACK_SMOOTHING", 0.70, float)   # kept for compatibility
PREDICTION_SECONDS = _env("PREDICTION_SECONDS", 0.06, float)
MAX_PREDICTION_PX = _env("MAX_PREDICTION_PX", 220, float)

# Kalman / gating tuning
KALMAN_ACCEL_NOISE = _env("KALMAN_ACCEL_NOISE", 4000.0, float)  # px/s^2, high = trust measurements
KALMAN_MEAS_NOISE = _env("KALMAN_MEAS_NOISE", 3.0, float)       # px std-dev of detection centre
COAST_MAX_SEC = _env("COAST_MAX_SEC", 0.6, float)               # max time to coast without a detection
LATENCY_COMP = _env("LATENCY_COMP", 0.5, float)                 # residual latency compensation fraction
GATE_MIN_FRAC = _env("GATE_MIN_FRAC", 0.05, float)              # min gate radius as fraction of frame width

# Accuracy / display
ROI_SIZE = _env("ROI_SIZE", 320, int)                  # native-pixel crop around tracked ball (grows with ball speed)
TRACK_HYSTERESIS = _env("TRACK_HYSTERESIS", 0.6, float)  # active track accepts conf >= MIN_TRACK_CONFIDENCE * this, if inside gate
DEBUG_DETECTIONS = _env("DEBUG_DETECTIONS", False, bool)  # print raw model detections once per second
PREVIEW_DRAW_BOX = _env("PREVIEW_DRAW_BOX", True, bool)  # draw the green ball box into the web preview frames
BOX_MAX_COAST_SEC = _env("BOX_MAX_COAST_SEC", 0.25, float)  # hide predicted box if no detection completed within this window

SERIAL_PORT = _env("SERIAL_PORT", "COM5")
SERIAL_BAUDRATE = _env("SERIAL_BAUDRATE", 115200, int)
USE_SERIAL = _env("USE_SERIAL", False, bool)        # legacy ESP32 mode
MOTOR_DRIVER = _env("MOTOR_DRIVER", "none").lower()  # none | serial | gpio
PAN_STEP_PIN = _env("PAN_STEP_PIN", 17, int)
PAN_DIR_PIN = _env("PAN_DIR_PIN", 27, int)
TILT_STEP_PIN = _env("TILT_STEP_PIN", 22, int)
TILT_DIR_PIN = _env("TILT_DIR_PIN", 23, int)
GPIO_MAX_PAN_SPS = _env("GPIO_MAX_PAN_SPS", 700, int)
GPIO_MAX_TILT_SPS = _env("GPIO_MAX_TILT_SPS", 550, int)

BACKEND_WS_URL = _env("BACKEND_WS_URL", "ws://127.0.0.1:8000/ws/ball-tracking")
PUBLISH_INTERVAL = _env("PUBLISH_INTERVAL", 0.02, float)  # up to 50 ball_detection updates/sec

# Live preview frames for the web UI (reuses the already-decoded frame)
PREVIEW_STREAM = _env("PREVIEW_STREAM", True, bool)
PREVIEW_WIDTH = _env("PREVIEW_WIDTH", 1280, int)
PREVIEW_FPS = _env("PREVIEW_FPS", 20, int)
PREVIEW_QUALITY = _env("PREVIEW_QUALITY", 72, int)
RPI_CAMERA_BACKEND = _env("RPI_CAMERA_BACKEND", "auto").lower()  # auto | picamera2 | opencv


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------ SERIAL / ESP32
class PanTiltController:
    def __init__(self, port, baudrate, enabled=True):
        self.serial = None
        self.last_command_time = 0
        self.last_pan = 0
        self.last_tilt = 0
        self.pos_pan = 0.0
        self.pos_tilt = 0.0
        self.home_pan = 0.0
        self.home_tilt = 0.0
        self.at_home = True
        if not enabled:
            log("Serial control disabled")
            return
        try:
            import serial
            ports_to_try = [port]
            if os.name != "nt" or str(port).lower() in ("auto", "detect"):
                for p in ("/dev/ttyUSB0", "/dev/ttyACM0", "/dev/rfcomm0", "/dev/ttyUSB1", "/dev/ttyACM1"):
                    if p not in ports_to_try:
                        ports_to_try.append(p)
            self.attempted_ports = list(ports_to_try)
            for p in ports_to_try:
                try:
                    log(f"Connecting to ESP32 {p} @ {baudrate}")
                    self.serial = serial.Serial(p, baudrate, timeout=0.05)
                    time.sleep(1.5)
                    log(f"ESP32 connected on {p}")
                    return
                except Exception:
                    self.serial = None
            log(f"WARNING: ESP32 unavailable on ports {ports_to_try}; continuing without motors")
        except Exception as e:
            log(f"WARNING: pyserial unavailable ({e}); continuing without motors")
            self.serial = None

    def send(self, pan, tilt):
        now = time.perf_counter()
        dt = now - self.last_command_time if self.last_command_time else 0.0
        if 0 < dt < 1.0:
            self.pos_pan += self.last_pan * dt
            self.pos_tilt += self.last_tilt * dt
            if abs(self.pos_pan) > 2.0 or abs(self.pos_tilt) > 2.0:
                self.at_home = False

        if now - self.last_command_time < CONTROL_INTERVAL:
            return
        pan = int(max(-MAX_PAN_SPEED, min(MAX_PAN_SPEED, pan)))
        tilt = int(max(-MAX_TILT_SPEED, min(MAX_TILT_SPEED, tilt)))
        if pan == self.last_pan and tilt == self.last_tilt:
            return
        self.last_pan, self.last_tilt, self.last_command_time = pan, tilt, now
        if self.serial is not None:
            try:
                self.serial.write(f"PAN:{pan},TILT:{tilt}\n".encode("ascii"))
            except Exception as e:
                log(f"Serial error: {e}")

    def return_to_home(self):
        now = time.perf_counter()
        dt = now - self.last_command_time if self.last_command_time else 0.0
        if 0 < dt < 1.0:
            self.pos_pan += self.last_pan * dt
            self.pos_tilt += self.last_tilt * dt

        pan_err = self.pos_pan - self.home_pan
        tilt_err = self.pos_tilt - self.home_tilt
        if abs(pan_err) < 2.5 and abs(tilt_err) < 2.5:
            if not self.at_home:
                self.stop()
                self.pos_pan = self.home_pan
                self.pos_tilt = self.home_tilt
                self.at_home = True
            return True

        self.at_home = False
        ret_pan = -int(max(-MAX_PAN_SPEED, min(MAX_PAN_SPEED, pan_err * 2.5)))
        ret_tilt = -int(max(-MAX_TILT_SPEED, min(MAX_TILT_SPEED, tilt_err * 2.5)))
        self.send(ret_pan, ret_tilt)
        return False

    def set_home(self):
        self.pos_pan = 0.0
        self.pos_tilt = 0.0
        self.home_pan = 0.0
        self.home_tilt = 0.0
        self.at_home = True
        self.stop()
        if self.serial is not None:
            try:
                self.serial.write(b"HOME:SET\n")
            except Exception:
                pass

    def stop(self):
        self.send(0, 0)

    def close(self):
        try:
            self.stop()
            if self.serial is not None:
                self.serial.close()
        except Exception:
            pass


# ------------------------------------------------------------ MODEL
class Detector:
    """YOLO detector with Conv+BN fusion, warmup, and optional OpenVINO/CUDA FP16 acceleration."""

    def __init__(self):
        self.yolo_model = None
        self.device_used = None
        self.predict_device = "cpu"
        self.use_half = False
        self.effective_imgsz = INPUT_SIZE
        self.model_imgsz = None
        self.error = None
        self.ov_version = None
        self.class_filter = None      # list of class ids that are the ball (None = all)
        self.dynamic_imgsz = True     # False for fixed-shape OpenVINO exports

    @property
    def ready(self):
        return self.yolo_model is not None

    def load(self, model_path=None):
        self.yolo_model, self.error = None, None
        self.use_half = False
        model_path = model_path or MODEL_PATH

        if not os.path.exists(model_path):
            self.error = f"AI model missing: {model_path}"
            return False

        try:
            import torch
            has_cuda = torch.cuda.is_available()
            has_xpu = hasattr(torch, "xpu") and torch.xpu.is_available()

            self.predict_device = "cpu"
            self.device_used = "CPU (PyTorch)"

            if DEVICE in ("GPU", "AUTO"):
                if has_cuda:
                    self.predict_device = "0"
                    self.device_used = "GPU (CUDA)"
                    self.use_half = True
                elif has_xpu:
                    try:
                        from ultralytics.utils.torch_utils import select_device
                        select_device("xpu:0", verbose=False)
                        self.predict_device = "xpu:0"
                        self.device_used = "GPU (Intel XPU)"
                    except Exception:
                        self.predict_device = "cpu"
                        self.device_used = "CPU (PyTorch)"

            from ultralytics import YOLO

            # Optional OpenVINO IR acceleration on CPU when available
            ov_dir = Path(model_path).with_name(f"{Path(model_path).stem}_openvino_model")
            loaded_ov = False
            if self.predict_device == "cpu" and ov_dir.is_dir():
                try:
                    import openvino  # noqa: F401
                    log(f"Loading OpenVINO model: {ov_dir}...")
                    self.yolo_model = YOLO(str(ov_dir), task="detect")
                    self.device_used = "CPU (OpenVINO)"
                    self.ov_version = "OpenVINO"
                    loaded_ov = True
                except Exception as ov_exc:
                    log(f"OpenVINO unavailable ({ov_exc}); using PyTorch")

            if not loaded_ov:
                log(f"Loading native PyTorch/Ultralytics model: {model_path} on {self.device_used}...")
                if self.predict_device == "cpu":
                    try:
                        # On multi-core CPUs, 4-6 intra-op threads reduces conv overhead vs default thread contention
                        torch.set_num_threads(min(6, max(4, int(os.cpu_count() or 4))))
                    except Exception:
                        pass
                self.yolo_model = YOLO(model_path)
                self.ov_version = "PyTorch"
                try:
                    if hasattr(self.yolo_model, "model") and hasattr(self.yolo_model.model, "fuse"):
                        self.yolo_model.model.fuse(verbose=False)
                except Exception:
                    pass

            self.dynamic_imgsz = not loaded_ov
            self.class_filter = self._resolve_classes()

            n_params = 0
            try:
                if hasattr(self.yolo_model, "model") and hasattr(self.yolo_model.model, "parameters"):
                    n_params = sum(int(p.numel()) for p in self.yolo_model.model.parameters())
            except Exception:
                n_params = 0

            # Align CPU inference resolution with model size to avoid multi-hundred-ms CPU stalls
            try:
                m_args = getattr(getattr(self.yolo_model, "model", None), "args", None)
                if isinstance(m_args, dict) and m_args.get("imgsz"):
                    self.model_imgsz = int(m_args["imgsz"])
            except Exception:
                self.model_imgsz = None

            if self.predict_device == "cpu" and AUTO_OPTIMIZE_IMGSZ:
                target_sz = self.model_imgsz or 416
                cpu_cap = 416 if n_params > 15_000_000 else 480
                self.effective_imgsz = max(256, min(int(INPUT_SIZE), int(target_sz), cpu_cap))
            else:
                self.effective_imgsz = int(INPUT_SIZE)

            # Warm up inference graph twice during load so JIT/OpenVINO caches are hot
            try:
                warm = np.zeros((self.effective_imgsz, self.effective_imgsz, 3), dtype=np.uint8)
                warm_kw = dict(imgsz=self.effective_imgsz, conf=CONFIDENCE, verbose=False, device=self.predict_device)
                if self.use_half:
                    warm_kw["half"] = True
                self.yolo_model.predict(warm, **warm_kw)
                self.yolo_model.predict(warm, **warm_kw)
            except Exception:
                self.use_half = False

            log(f"Model loaded ({self.device_used}, imgsz={self.effective_imgsz})")
            return True
        except Exception as exc:
            err_txt = str(exc)
            if "outside the supported Ultralytics checkpoint format" in err_txt or isinstance(exc, TypeError):
                self.error = (
                    f"Unsupported model checkpoint format ({model_path}): {exc}. "
                    "Only Ultralytics YOLO detection .pt/.onnx models (not RF-DETR or raw state_dicts) are supported."
                )
            else:
                self.error = f"Model load failed: {exc}"
            log(f"❌ {self.error}")
            return False

    def _resolve_classes(self):
        """Pick which model classes count as the ball (multi-class models: player, bat, ball, ...)."""
        names = getattr(self.yolo_model, "names", None) or {}
        if isinstance(names, (list, tuple)):
            names = {i: n for i, n in enumerate(names)}
        try:
            names = {int(k): str(v) for k, v in dict(names).items()}
        except Exception:
            names = {}
        log(f"Model classes: {names}")
        raw = os.environ.get("BALL_CLASS_IDS") or os.environ.get("BALL_CLASS_ID")
        if raw:
            try:
                ids = [int(x) for x in raw.replace(" ", "").split(",") if x != ""]
                ids = [i for i in ids if i in names]
                if ids:
                    log(f"Ball class ids (from env): {ids}")
                    return ids
            except Exception:
                pass
        if len(names) <= 1:
            return None
        for key in ("cricket", "ball"):
            ids = [i for i, n in names.items() if key in n.lower()]
            if ids:
                log(f"Ball class ids (auto, '{key}'): {ids}")
                return ids
        return None

    def roi_imgsz(self, size):
        """Inference size for a native-resolution crop (compact 256-352px runs 2-3x faster on CPU with 1:1 ball pixels)."""
        if not self.dynamic_imgsz:
            return self.effective_imgsz
        s = int(np.ceil(float(size) / 32.0) * 32)
        roi_cap = self.effective_imgsz
        if self.predict_device == "cpu" and AUTO_OPTIMIZE_IMGSZ:
            roi_cap = min(self.effective_imgsz, 320 if size <= 352 else 384)
        return max(256, min(roi_cap, s))

    def _parse_results(self, results):
        dets = []
        if results and len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            for i in range(len(confs)):
                x1, y1, x2, y2 = int(xyxy[i, 0]), int(xyxy[i, 1]), int(xyxy[i, 2]), int(xyxy[i, 3])
                dets.append({"box": (x1, y1, x2, y2), "confidence": float(confs[i])})
        return dets

    def detect(self, frame, imgsz=None):
        if self.yolo_model is None:
            return []
        sz = int(imgsz or self.effective_imgsz)
        kw = dict(
            imgsz=sz,
            conf=CONFIDENCE,
            iou=0.45,
            max_det=8,
            agnostic_nms=True,
            verbose=False,
            device=self.predict_device,
        )
        if self.class_filter is not None:
            kw["classes"] = self.class_filter
        if self.use_half:
            kw["half"] = True
        try:
            return self._parse_results(self.yolo_model.predict(frame, **kw))
        except Exception as exc:
            if sz != self.effective_imgsz:
                kw["imgsz"] = self.effective_imgsz
                try:
                    return self._parse_results(self.yolo_model.predict(frame, **kw))
                except Exception:
                    pass
            if self.predict_device != "cpu":
                log(f"⚠️ Predict failed on {self.predict_device} ({exc}); falling back to CPU")
                self.predict_device = "cpu"
                self.device_used = "CPU (PyTorch)"
                self.use_half = False
                kw["device"] = "cpu"
                kw["imgsz"] = self.effective_imgsz
                kw.pop("half", None)
                try:
                    return self._parse_results(self.yolo_model.predict(frame, **kw))
                except Exception as exc2:
                    log(f"Predict error on CPU fallback: {exc2}")
                    return []
            log(f"Predict error: {exc}")
            return []


def _detect_roi(detector, frame, cx, cy, size):
    """Run the detector on a native-resolution crop around (cx, cy); boxes mapped back to full frame.
    A small cricket ball keeps far more pixels than when the whole 1080p frame is shrunk to 416."""
    h, w = frame.shape[:2]
    size = int(min(size, w, h))
    x0 = int(max(0, min(w - size, cx - size / 2)))
    y0 = int(max(0, min(h - size, cy - size / 2)))
    crop = frame[y0:y0 + size, x0:x0 + size]
    out = []
    for d in detector.detect(crop, imgsz=detector.roi_imgsz(size)):
        x1, y1, x2, y2 = d["box"]
        out.append({"box": (x1 + x0, y1 + y0, x2 + x0, y2 + y0), "confidence": d["confidence"]})
    return out


def classify_ball_color(frame, box):
    """Lightweight crop-only red/white ball identification & false-positive scoring.

    Runs only on candidate YOLO crops (< 0.1 ms total) so full-frame FPS is untouched.
    Returns (color_label, plausible, score_adjust).
    """
    if frame is None or box is None:
        return "unknown", True, 0.0
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(fw, x2), min(fh, y2)
    cw, ch = x2 - x1, y2 - y1
    if cw < 3 or ch < 3:
        return "unknown", False, -0.5

    crop = frame[y1:y2, x1:x2]
    # Focus on inner core (65%) so turf/pitch background corners don't dominate color
    mx, my = max(0, cw // 5), max(0, ch // 5)
    core = crop[my:max(my + 1, ch - my), mx:max(mx + 1, cw - mx)]
    if core.size == 0:
        core = crop

    b = core[:, :, 0].astype(np.float32)
    g = core[:, :, 1].astype(np.float32)
    r = core[:, :, 2].astype(np.float32)
    red_excess = float(np.mean(r - np.maximum(g, b)))
    mean_v = float(np.mean(np.maximum(np.maximum(r, g), b)))
    min_c = np.minimum(np.minimum(r, g), b)
    max_c = np.maximum(np.maximum(r, g), b)
    sat = float(np.mean((max_c - min_c) / np.maximum(1.0, max_c)))
    white_frac = float(np.mean((max_c >= 165.0) & ((max_c - min_c) <= 60.0)))
    green_frac = float(np.mean((g > r + 15.0) & (g > b + 15.0)))

    # Allow some green turf bleed from fast motion-blur streaks, reject pure flat grass
    if green_frac > 0.82:
        return "unknown", False, -0.35

    if red_excess >= 25.0:
        return "red", True, 0.08

    if white_frac >= 0.26 and sat <= 0.36 and mean_v >= 140.0:
        # Reject solid flat white banners/walls where even the outer crop corners have no contrast
        crop_f = crop.astype(np.float32)
        crop_max = np.max(crop_f, axis=2)
        crop_min = np.min(crop_f, axis=2)
        crop_white = float(np.mean((crop_max >= 165.0) & ((crop_max - crop_min) <= 60.0)))
        crop_std = float(np.std(crop_f))
        if crop_white > 0.94 and crop_std < 8.0 and min(cw, ch) > 16:
            return "white", True, -0.18
        return "white", True, 0.05

    return "unknown", True, 0.0


class StaticFalsePositiveTracker:
    """Suppress persistent stationary false detections (shoes, boundary boards, crease marks)."""

    def __init__(self, radius_px=8.0, trigger_count=24):
        self.radius_px = float(radius_px)
        self.trigger_count = int(trigger_count)
        self._spots = []  # list of [x, y, count, last_seen_ts]

    def reset(self):
        self._spots.clear()

    def penalty(self, cx, cy, conf):
        # High-confidence stationary balls (e.g. bowler before run-up) should not be penalized
        if conf >= 0.50:
            return 0.0
        now = time.monotonic()
        self._spots = [s for s in self._spots if now - s[3] < 4.0]
        for s in self._spots:
            if ((s[0] - cx) ** 2 + (s[1] - cy) ** 2) ** 0.5 <= self.radius_px:
                s[0] = 0.8 * s[0] + 0.2 * cx
                s[1] = 0.8 * s[1] + 0.2 * cy
                s[2] += 1
                s[3] = now
                if s[2] >= self.trigger_count:
                    return -0.25
                return 0.0
        self._spots.append([cx, cy, 1, now])
        if len(self._spots) > 24:
            self._spots.pop(0)
        return 0.0


def select_best_ball(detections, frame_w=None, frame_h=None, prev_x=None, prev_y=None, frame=None,
                     static_fp=None, gate_px=None):
    """Pick the most plausible ball among detections.

    prev_x/prev_y is the track position evaluated at the frame's capture timestamp;
    gate_px is the radius around it where a detection is consistent with the current track.
    """
    if not detections:
        return None
    candidates = detections
    if frame_w and frame_h:
        max_w = frame_w * 0.14
        max_h = frame_h * 0.16
        filtered = []
        for d in detections:
            x1, y1, x2, y2 = d["box"]
            bw, bh = abs(x2 - x1), abs(y2 - y1)
            if bw <= 2 or bh <= 2:
                continue
            ratio = bw / bh
            # Fast cricket balls streak under motion blur; allow elongated aspect ratios
            if bw <= max_w and bh <= max_h and 0.28 <= ratio <= 3.6:
                filtered.append(d)
        if not filtered:
            return None
        candidates = filtered

    have_track = prev_x is not None and prev_y is not None
    weak_far_floor = max(0.24, float(MIN_TRACK_CONFIDENCE) * 0.9)
    enriched = []
    for d in candidates:
        cx = (d["box"][0] + d["box"][2]) / 2.0
        cy = (d["box"][1] + d["box"][3]) / 2.0
        color, plausible, c_adj = classify_ball_color(frame, d["box"])
        if not plausible and d["confidence"] < 0.55:
            continue
        # Reject only weak distant clutter; allow genuine medium/high-conf balls after sharp bat hits or camera cuts
        if have_track and gate_px:
            dist0 = ((cx - prev_x) ** 2 + (cy - prev_y) ** 2) ** 0.5
            if dist0 > 3.2 * gate_px and d["confidence"] < weak_far_floor:
                continue
        fp_pen = static_fp.penalty(cx, cy, d["confidence"]) if static_fp is not None else 0.0
        enriched.append({**d, "_cx": cx, "_cy": cy, "ball_color": color, "_adj": c_adj + fp_pen})

    if not enriched:
        return None

    if have_track:
        def score(d):
            dist = ((d["_cx"] - prev_x) ** 2 + (d["_cy"] - prev_y) ** 2) ** 0.5
            dist_penalty = min(0.55, dist / max(frame_w or 640, 1))
            gate_pen = 0.0
            if gate_px:
                if dist <= gate_px:
                    gate_pen = -0.18 * (1.0 - 0.5 * (dist / max(1.0, gate_px)))
                else:
                    gate_pen = min(0.35, (dist - gate_px) / gate_px * 0.22)
            return d["confidence"] * 1.5 + d["_adj"] - dist_penalty * 0.45 - gate_pen
        best = max(enriched, key=score)
    else:
        best = max(enriched, key=lambda x: x["confidence"] + x["_adj"])

    return {
        "x": best["_cx"],
        "y": best["_cy"],
        "confidence": best["confidence"],
        "box": best["box"],
        "ball_color": best.get("ball_color", "unknown"),
    }


# ------------------------------------------------------------ TRACKER
class BallTracker:
    """Capture-timestamp-aligned, innovation-adaptive Kalman ball tracker (state: x, y, vx, vy)."""

    def __init__(self):
        self.latency = 0.0
        self.reset()

    def reset(self):
        self._drop()
        self.trail = []

    def _drop(self):
        self.initialized = False
        self.state = np.zeros(4, dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64) * 1e4
        self.t = None          # timestamp the state is valid for
        self.t_meas = None     # timestamp of last real measurement (capture time)
        self.t_inf_done = None  # wall perf_counter when last detection finished
        self.hits = 0
        self.last_seen = 0
        self.last_ball = None
        self.last_meas_xy = None
        self.previous_x = self.previous_y = self.previous_time = None
        self.velocity_x = self.velocity_y = 0.0
        self.filtered_x = self.filtered_y = None
        self._history = deque(maxlen=45)  # (t, state_copy, P_copy)

    def _record_history(self):
        if self.initialized and self.t is not None:
            self._history.append((self.t, self.state.copy(), self.P.copy()))

    def _sync_public(self):
        self.filtered_x = float(self.state[0])
        self.filtered_y = float(self.state[1])
        self.velocity_x = float(self.state[2])
        self.velocity_y = float(self.state[3])

    @staticmethod
    def _propagate(state, P, dt, accel_noise=None):
        if dt <= 0.0:
            return state, P
        dt = min(dt, 0.35)
        F = np.eye(4)
        F[0, 2] = dt
        F[1, 3] = dt
        q = (KALMAN_ACCEL_NOISE if accel_noise is None else accel_noise) ** 2
        dt2, dt3, dt4 = dt * dt, dt ** 3, dt ** 4
        Q = q * np.array([
            [dt4 / 4, 0, dt3 / 2, 0],
            [0, dt4 / 4, 0, dt3 / 2],
            [dt3 / 2, 0, dt2, 0],
            [0, dt3 / 2, 0, dt2],
        ])
        return F @ state, F @ P @ F.T + Q

    def _predict_to(self, now):
        if self.t is None:
            self.t = now
            return
        dt = now - self.t
        if dt <= 0:
            return
        self.state, self.P = self._propagate(self.state, self.P, dt)
        self.t = now
        self._sync_public()
        self._record_history()

    def _state_at(self, t_query):
        """Return (t_ref, state, P) propagated cleanly to `t_query` using history."""
        if not self.initialized or self.t is None:
            return None
        best = None
        for ts, st, cov in reversed(self._history):
            if ts <= t_query + 1e-4:
                best = (ts, st, cov)
                break
        if best is None and self._history:
            best = self._history[0]
        if best is None:
            ts, st, cov = self.t, self.state, self.P
        else:
            ts, st, cov = best
        dt = max(-0.25, min(0.35, t_query - ts))
        if dt >= 0.0:
            st_q, cov_q = self._propagate(st, cov, dt)
        else:
            st_q = st.copy()
            st_q[0] += st_q[2] * dt
            st_q[1] += st_q[3] * dt
            cov_q = cov.copy()
        return t_query, st_q, cov_q

    def update(self, ball, now=None, t_cap=None):
        now = time.perf_counter() if now is None else now
        t_obs = now if (t_cap is None or t_cap <= 0.0 or t_cap > now) else float(t_cap)

        if ball is None:
            self.last_seen += 1
            if self.initialized:
                self._predict_to(now)
                effective_max_lost = max(MAX_LOST_FRAMES, int(COAST_MAX_SEC * 18))
                if (self.last_seen > effective_max_lost or (now - (self.t_meas or now)) > COAST_MAX_SEC
                        or (self.hits < 3 and self.last_seen >= 2)):
                    self._drop()
            return None

        x, y = float(ball["x"]), float(ball["y"])
        conf = float(ball.get("confidence", 0.5))
        r_std = KALMAN_MEAS_NOISE * (1.6 - min(1.0, max(0.0, conf)))
        R = np.eye(2) * (r_std ** 2)

        if not self.initialized:
            self.state = np.array([x, y, 0.0, 0.0], dtype=np.float64)
            self.P = np.diag([r_std ** 2, r_std ** 2, 1e5, 1e5]).astype(np.float64)
            self.t = t_obs
            self.initialized = True
            self.hits = 1
            self._history.clear()
            self._record_history()
            if now > t_obs:
                self._predict_to(now)
        else:
            snap = self._state_at(t_obs)
            _, st_obs, cov_obs = snap

            H = np.zeros((2, 4))
            H[0, 0] = 1.0
            H[1, 1] = 1.0
            z = np.array([x, y])
            innov = z - H @ st_obs
            S = H @ cov_obs @ H.T + R

            # Innovation-adaptive maneuver boost for sudden bat hits / pitch bounces
            nis = float(innov.T @ np.linalg.inv(S) @ innov)
            if nis > 9.0 and self.hits >= 2:
                boost = min(16.0, nis / 4.5)
                cov_obs = cov_obs.copy()
                cov_obs[2, 2] *= boost
                cov_obs[3, 3] *= boost
                S = H @ cov_obs @ H.T + R

            K = cov_obs @ H.T @ np.linalg.inv(S)
            st_upd = st_obs + K @ innov
            cov_upd = (np.eye(4) - K @ H) @ cov_obs

            self._history.clear()
            self.state = st_upd
            self.P = cov_upd
            self.t = t_obs
            self._record_history()

            if now > t_obs:
                self.state, self.P = self._propagate(self.state, self.P, now - t_obs)
                self.t = now
                self._record_history()

            self.hits += 1

        self.t_meas = t_obs
        self.t_inf_done = now
        self.last_seen = 0
        self.previous_x, self.previous_y, self.previous_time = x, y, t_obs
        self.last_meas_xy = (float(self.state[0]), float(self.state[1]))
        self._sync_public()
        fx, fy = self.filtered_x, self.filtered_y
        self.trail.append([int(round(fx)), int(round(fy))])
        if len(self.trail) > 20:
            self.trail.pop(0)

        bx1, by1, bx2, by2 = ball["box"]
        dx_box, dy_box = fx - x, fy - y
        shifted_box = (
            int(round(bx1 + dx_box)),
            int(round(by1 + dy_box)),
            int(round(bx2 + dx_box)),
            int(round(by2 + dy_box)),
        )
        self.last_ball = {**ball, "box": shifted_box}
        return {
            **ball,
            "x": fx,
            "y": fy,
            "box": shifted_box,
            "vx": round(self.velocity_x, 1),
            "vy": round(self.velocity_y, 1),
            "predicted": False,
        }

    def coast(self, now=None):
        """Advance the track between inferences and return a predicted ball (or None)."""
        now = time.perf_counter() if now is None else now
        if not self.initialized or self.last_ball is None or self.t_meas is None:
            return None
        if (now - self.t_meas) > COAST_MAX_SEC:
            return None
        self._predict_to(now)
        fx, fy = self.filtered_x, self.filtered_y
        mx, my = self.last_meas_xy
        ox, oy = fx - mx, fy - my
        x1, y1, x2, y2 = self.last_ball["box"]
        return {**self.last_ball,
                "x": fx, "y": fy,
                "box": (int(x1 + ox), int(y1 + oy), int(x2 + ox), int(y2 + oy)),
                "vx": round(self.velocity_x, 1), "vy": round(self.velocity_y, 1),
                "predicted": True}

    def predict_at(self, t_query=None):
        """Position at `t_query` (past capture time or near-future) without mutating state."""
        if not self.initialized or self.t is None:
            return None
        t_query = time.perf_counter() if t_query is None else float(t_query)
        snap = self._state_at(t_query)
        if snap is None:
            dt = max(-0.25, min(0.3, t_query - self.t))
            return (float(self.state[0] + self.state[2] * dt), float(self.state[1] + self.state[3] * dt))
        _, st_q, _ = snap
        return (float(st_q[0]), float(st_q[1]))

    def gate_px(self, now=None, frame_w=640):
        """Radius around the predicted position scaled by actual inter-inference elapsed time."""
        if not self.initialized or self.hits < 1:
            return None
        speed = (self.velocity_x ** 2 + self.velocity_y ** 2) ** 0.5
        t_ref = time.perf_counter() if now is None else float(now)
        dt_meas = max(0.08, min(0.55, (t_ref - self.t_meas) if self.t_meas is not None else 0.12))
        base = max(44.0, GATE_MIN_FRAC * float(frame_w))
        return base + speed * min(0.38, dt_meas * 1.25) + self.last_seen * 0.035 * float(frame_w)

    def predict(self, t=None):
        if not self.initialized or self.t_meas is None:
            return None
        now = time.perf_counter()
        if (now - self.t_meas) > COAST_MAX_SEC:
            return None
        if t is None:
            horizon = PREDICTION_SECONDS + (LATENCY_COMP * 0.25) * min(0.15, max(0.0, self.latency))
        else:
            horizon = float(t)
        horizon += max(0.0, min(0.3, now - (self.t or now)))
        dx = max(-MAX_PREDICTION_PX, min(MAX_PREDICTION_PX, self.velocity_x * horizon))
        dy = max(-MAX_PREDICTION_PX, min(MAX_PREDICTION_PX, self.velocity_y * horizon))
        return (self.filtered_x + dx, self.filtered_y + dy)


def calculate_pan_tilt(bx, by, fw, fh, vx=0.0, vy=0.0, prev_pan=None, prev_tilt=None):
    ex = bx / fw - TARGET_X
    ey = by / fh - TARGET_Y
    dvx = (float(vx) / max(1.0, fw)) * MOTOR_DAMPING
    dvy = (float(vy) / max(1.0, fh)) * MOTOR_DAMPING
    fast_x = abs(float(vx)) > fw * 0.18
    fast_y = abs(float(vy)) > fh * 0.18
    pan = 0 if (abs(ex) < DEAD_ZONE_X and not fast_x) else int((ex + dvx) * PAN_GAIN)
    tilt = 0 if (abs(ey) < DEAD_ZONE_Y and not fast_y) else int((ey + dvy) * TILT_GAIN)
    pan = max(-MAX_PAN_SPEED, min(MAX_PAN_SPEED, pan))
    tilt = max(-MAX_TILT_SPEED, min(MAX_TILT_SPEED, tilt))
    if PAN_REVERSE:
        pan = -pan
    if TILT_REVERSE:
        tilt = -tilt
    if prev_pan is not None and MOTOR_SLEW_STEP > 0:
        pan = max(prev_pan - MOTOR_SLEW_STEP, min(prev_pan + MOTOR_SLEW_STEP, pan))
    if prev_tilt is not None and MOTOR_SLEW_STEP > 0:
        tilt = max(prev_tilt - MOTOR_SLEW_STEP, min(prev_tilt + MOTOR_SLEW_STEP, tilt))
    return int(pan), int(tilt)


def calculate_zoom(bx, by, fw, fh, center_weight=0.5, max_zoom=3.0, min_zoom=1.0):
    """
    Calculate digital zoom factor based on ball position.

    - Ball at center: min_zoom (no zoom)
    - Ball at edges: max_zoom (max zoom on the ball)
    - Configurable center_weight controls how quickly zoom increases near edges

    The zoom factor ranges from min_zoom to max_zoom.
    """
    dx = (bx / fw) - 0.5
    dy = (by / fh) - 0.5
    dist = (dx ** 2 + dy ** 2) ** 0.5
    weighted_dist = dist * center_weight
    zoom = min_zoom + (max_zoom - min_zoom) * min(weighted_dist / (0.5 * center_weight), 1.0)
    return round(zoom, 2)


# ------------------------------------------------------------ CAMERA
class _PrefetchVideoCapture:
    """Read-ahead buffer wrapper for HTTP/YouTube video_test streams so CDN stalls don't freeze preview."""

    def __init__(self, cap, max_buffer=60):
        self._cap = cap
        self._q = queue.Queue(maxsize=max_buffer)
        self._lock = threading.Lock()
        self._stop = False
        self._eof = False
        self._thread = threading.Thread(target=self._fill, daemon=True, name="http-video-prefetch")
        self._thread.start()

    def _clear_queue(self):
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def _fill(self):
        while not self._stop:
            if self._q.full():
                time.sleep(0.01)
                continue
            with self._lock:
                if self._stop or self._cap is None:
                    break
                ok, frame = self._cap.read()
            if not ok or frame is None:
                self._eof = True
                time.sleep(0.05)
                continue
            self._eof = False
            while not self._stop:
                try:
                    self._q.put(frame, timeout=0.05)
                    break
                except queue.Full:
                    continue

    def isOpened(self):
        return self._cap is not None and self._cap.isOpened()

    def read(self):
        if self._stop:
            return False, None
        try:
            frame = self._q.get(timeout=0.35 if self._eof else 2.5)
            return True, frame
        except queue.Empty:
            return False, None

    def get(self, prop_id):
        with self._lock:
            return self._cap.get(prop_id) if self._cap is not None else 0.0

    def set(self, prop_id, value):
        with self._lock:
            self._clear_queue()
            self._eof = False
            return self._cap.set(prop_id, value) if self._cap is not None else False

    def release(self):
        self._stop = True
        self._clear_queue()
        if self._thread.is_alive():
            self._thread.join(timeout=0.6)
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None


class CameraReader:
    """Latest-frame reader with automatic reconnect for network/USB/Pi/video-test sources."""

    def __init__(self, config):
        self.config = dict(config or {})
        self.cap = None
        self.frame = None
        self.frame_time = 0.0
        self.frame_mono = 0.0
        self.frame_id = 0
        self.lock = threading.Lock()
        self.running = False
        self.thread = None
        self.connected = False
        self.error = None
        self._restart = threading.Event()
        # Video-test inspection controls
        self.video_paused = False
        self.video_step = False
        self.video_seek_idx = None
        self.video_frame_idx = 0
        self.video_total_frames = 0
        self.video_fps = 25.0

    def update_config(self, config):
        new_config = dict(config or self.config)
        old = dict(self.config)
        self.config = new_config
        keys = ("camera_type", "camera_device", "camera_name", "rtsp_url", "resolution", "fps", "video_source", "video_loop")
        if self.running and any(old.get(k) != new_config.get(k) for k in keys):
            self._restart.set()

    def start(self):
        if self.running:
            return self
        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True, name="ai-camera-reader")
        self.thread.start()
        return self

    def restart(self):
        self._restart.set()

    @staticmethod
    def _parse_resolution(value, default=(1280, 720)):
        try:
            raw = str(value or "").lower().strip()
            w, h = [int(x) for x in raw.split("x", 1)]
            if w > 0 and h > 0:
                return w, h
        except Exception:
            pass
        return default

    @staticmethod
    def _release_capture(cap):
        if cap is None:
            return
        try:
            if hasattr(cap, "stop"):
                cap.stop()
            if hasattr(cap, "close"):
                cap.close()
            elif hasattr(cap, "release"):
                cap.release()
        except Exception:
            pass

    def _read_test_frames(self, cap, count=4, timeout=2.0):
        """Require several genuine frames before accepting a capture device."""
        good = 0
        deadline = time.monotonic() + timeout
        while good < count and time.monotonic() < deadline:
            try:
                ok, frame = cap.read()
            except Exception:
                ok, frame = False, None
            if ok and frame is not None and getattr(frame, "size", 0):
                if getattr(frame, "ndim", 0) >= 2 and frame.shape[0] > 0 and frame.shape[1] > 0:
                    good += 1
                    continue
            time.sleep(0.03)
        return good >= count

    def _open_windows_usb(self, target, cfg):
        preferred = target if isinstance(target, int) else 0
        indices = [preferred] + [i for i in range(6) if i != preferred]
        req_w, req_h = self._parse_resolution(cfg.get("resolution"), (1280, 720))
        req_fps = max(1, int(cfg.get("fps") or 30))
        modes = []
        for mode in ((req_w, req_h, req_fps),
                     (1920, 1080, 30),
                     (1280, 720, 30),
                     (1280, 720, 60),
                     (640, 480, 30)):
            if mode not in modes:
                modes.append(mode)
        backends = [
            ("DirectShow", getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY)),
            ("OpenCV default", cv2.CAP_ANY),
            ("Media Foundation", getattr(cv2, "CAP_MSMF", cv2.CAP_ANY)),
        ]

        for idx in indices:
            for backend_name, backend in backends:
                cap = None
                try:
                    cap = cv2.VideoCapture(idx, backend)
                    if not cap.isOpened():
                        self._release_capture(cap)
                        continue
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        if backend_name == "DirectShow":
                            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    except Exception:
                        pass
                    for w, h, fps in modes:
                        try:
                            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                            cap.set(cv2.CAP_PROP_FPS, fps)
                        except Exception:
                            pass
                        if self._read_test_frames(cap, count=3, timeout=1.5):
                            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                            actual_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                            log(f"USB camera selected: device {idx} via {backend_name} "
                                f"({actual_w}x{actual_h}@{actual_fps:.1f}fps)")
                            return cap
                    self._release_capture(cap)
                except Exception:
                    self._release_capture(cap)
        log("USB camera auto-detect failed: no Windows camera returned stable frames")
        return None

    def _open(self):
        cfg = self.config
        ctype = str(cfg.get("camera_type") or "network").lower()
        if ctype == "video_test":
            src = str(cfg.get("video_source") or "").strip()
            if not src:
                self.error = "No video test source configured"
                return None
            log(f"Opening video test source: {src[:120]}")
            is_http = src.startswith(("http://", "https://"))
            if is_http:
                # Allow FFmpeg to auto-reconnect fast on transient YouTube CDN hiccups
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                    "reconnect;1|reconnect_streamed;1|reconnect_on_network_error;1|"
                    "reconnect_on_http_error;4xx,5xx|reconnect_delay_max;1|rw_timeout;4000000"
                )
            cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG) if is_http else cv2.VideoCapture(src)
            if not cap.isOpened():
                self._release_capture(cap)
                cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                self.error = "Cannot decode video test source"
                return None
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 16 if is_http else 1)
                self.video_total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
                fps_v = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
                self.video_fps = fps_v if 5.0 <= fps_v <= 120.0 else 25.0
                self.video_frame_idx = 0
            except Exception:
                self.video_total_frames = 0
                self.video_fps = 25.0
            return _PrefetchVideoCapture(cap, max_buffer=60) if is_http else cap
        elif ctype in ("android", "phone"):
            if not os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS"):
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                    "fflags;nobuffer|flags;low_delay|rtsp_transport;tcp|stimeout;3000000|rw_timeout;3000000"
                )
            urls = []
            if cfg.get("rtsp_url"):
                urls.append(str(cfg.get("rtsp_url")).strip())
            urls += [
                "http://127.0.0.1:8080/video",
                "rtsp://127.0.0.1:8080/h264.sdp",
                "http://localhost:8080/video",
            ]
            for url in urls:
                try:
                    log(f"Opening Android camera stream: {url}")
                    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
                    if not cap.isOpened():
                        self._release_capture(cap)
                        cap = cv2.VideoCapture(url)
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass
                    if cap.isOpened() and self._read_test_frames(cap, count=2, timeout=2.5):
                        log(f"Android camera connected successfully via {url}")
                        return cap
                    self._release_capture(cap)
                except Exception:
                    pass
            import glob as _glob
            for dev in sorted(_glob.glob("/dev/video*")):
                try:
                    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass
                    if cap.isOpened() and self._read_test_frames(cap, count=2, timeout=1.5):
                        log(f"Android V4L2 camera connected via {dev}")
                        return cap
                    self._release_capture(cap)
                except Exception:
                    pass
            log("Android camera stream not reachable. Ensure IP Webcam or RTSP app is running on port 8080.")
            return None
        elif ctype in ("usb", "rpi", "raspberry_pi"):
            device = cfg.get("camera_device", 0)
            res = str(cfg.get("resolution") or "1280x720")
            w, h = self._parse_resolution(res)
            if ctype in ("rpi", "raspberry_pi") and os.name != "nt" and RPI_CAMERA_BACKEND in ("auto", "picamera2"):
                try:
                    from picamera2 import Picamera2
                    picam = Picamera2()
                    config = picam.create_video_configuration(
                        main={"size": (w, h), "format": "RGB888"},
                        controls={"FrameRate": int(cfg.get("fps") or 30)}
                    )
                    picam.configure(config)
                    picam.start()
                    time.sleep(0.25)
                    log(f"Opening Raspberry Pi camera with Picamera2: {w}x{h}")
                    return picam
                except Exception as exc:
                    if RPI_CAMERA_BACKEND == "picamera2":
                        log(f"Picamera2 failed: {exc}")
                        return None
                    log(f"Picamera2 unavailable; falling back to V4L2: {exc}")
            if ctype == "rpi" and isinstance(device, str) and str(device).startswith("/dev/video"):
                target = device
            elif ctype == "rpi" and os.name != "nt":
                target = f"/dev/video{int(device or 0)}"
            else:
                raw = str(device).strip() if device is not None else ""
                try:
                    target = int(raw) if raw.lower() not in ("", "auto", "detect", "automatic") else None
                except (ValueError, TypeError):
                    target = None

            if os.name == "nt" and ctype == "usb":
                opened_cap = self._open_windows_usb(target, cfg)
                if opened_cap is not None:
                    return opened_cap
                self.error = "No physical USB camera detected on Windows. Connect a webcam or switch Camera Type in Settings."
                return None

            backend = cv2.CAP_V4L2 if os.name != "nt" else cv2.CAP_DSHOW
            log(f"Opening {ctype} camera: {target if target is not None else 'auto'}")
            cap = cv2.VideoCapture(target if target is not None else 0, backend)
            if not cap.isOpened() and os.name == "nt" and isinstance(target, int):
                for fallback in (getattr(cv2, "CAP_MSMF", cv2.CAP_ANY), cv2.CAP_ANY):
                    self._release_capture(cap)
                    cap = cv2.VideoCapture(target, fallback)
                    if cap.isOpened():
                        break

        else:
            url = str(cfg.get("rtsp_url") or RTSP_URL).strip()
            log(f"Opening network camera: {url}")
            ffmpeg_opts = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS", "")
            wanted = "fflags;nobuffer|flags;low_delay|rtsp_transport;tcp|stimeout;5000000|rw_timeout;5000000"
            if "rtsp_transport;" not in ffmpeg_opts:
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = wanted
            params = []
            for name, value in (("CAP_PROP_OPEN_TIMEOUT_MSEC", 5000),
                                ("CAP_PROP_READ_TIMEOUT_MSEC", 5000)):
                prop = getattr(cv2, name, None)
                if prop is not None:
                    params.extend([prop, value])
            cap = None
            try:
                cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, params) if params else cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            except Exception as exc:
                log(f"RTSP FFmpeg open failed: {exc}")
            if (cap is None or not cap.isOpened()) and url:
                self._release_capture(cap)
                try:
                    cap = cv2.VideoCapture(url, cv2.CAP_ANY)
                except Exception as exc:
                    log(f"RTSP fallback open failed: {exc}")
                    cap = None

        if cap is None or hasattr(cap, "capture_array"):
            return cap
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if ctype != "network" and not isinstance(cap, _PrefetchVideoCapture):
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                cap.set(cv2.CAP_PROP_FPS, int(cfg.get("fps") or 30))
        except Exception:
            pass
        if not cap.isOpened():
            self._release_capture(cap)
            return None
        if ctype == "network" and not self._read_test_frames(cap, count=2, timeout=5.5):
            log("RTSP camera opened but produced no frames within 5.5s")
            self._release_capture(cap)
            return None
        return cap

    def _reader(self):
        fails = 0
        video_fails = 0
        while self.running:
            if self.cap is None or self._restart.is_set():
                self._restart.clear()
                if self.cap is not None:
                    self._release_capture(self.cap)
                self.cap = self._open()
                if self.cap is None:
                    self.connected = False
                    if not self.error:
                        self.error = "Camera connection failed"
                    time.sleep(1.5)
                    continue
                self.connected = False
                self.error = "Waiting for first camera frame"
                fails = 0
                video_fails = 0

            ctype = str(self.config.get("camera_type") or "network").lower()
            if ctype == "video_test":
                if self.video_seek_idx is not None and hasattr(self.cap, "set"):
                    try:
                        target_idx = max(0, int(self.video_seek_idx))
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                        self.video_frame_idx = target_idx
                    except Exception:
                        pass
                    self.video_seek_idx = None
                    self.video_step = True
                if self.video_paused and not self.video_step:
                    # Keep frame_time fresh while paused so stale-frame timeout never triggers
                    with self.lock:
                        if self.frame is not None:
                            self.frame_time = time.time()
                    time.sleep(0.03)
                    continue
                self.video_step = False

            t_read0 = time.perf_counter()
            try:
                if hasattr(self.cap, "capture_array"):
                    frame = self.cap.capture_array()
                    ok = frame is not None
                    if ok and frame.ndim == 3 and frame.shape[2] == 3:
                        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                else:
                    ok, frame = self.cap.read()
            except Exception as exc:
                ok, frame = False, None
                self.error = f"Camera read error: {exc}"
            if not ok or frame is None:
                if ctype == "video_test" and self.cap is not None:
                    video_fails += 1
                    if self.config.get("video_loop", True):
                        # Only attempt EOF rewind after consecutive misses (avoids blocking HTTP seeks on transient glitches)
                        if video_fails == 3:
                            try:
                                if self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
                                    self.video_frame_idx = 0
                                    continue
                            except Exception:
                                pass
                        # HTTP/YouTube streams often cannot seek via CAP_PROP_POS_FRAMES; reopen cleanly
                        if video_fails >= 5:
                            log("Reopening video test stream…")
                            self._release_capture(self.cap)
                            self.cap = None
                            video_fails = 0
                            time.sleep(0.2)
                            continue
                        time.sleep(0.03)
                        continue
                    else:
                        self.video_paused = True
                        time.sleep(0.05)
                        continue
                fails += 1
                if fails >= 30:
                    self.connected = False
                    self.error = "Camera disconnected"
                    self._release_capture(self.cap)
                    self.cap = None
                    fails = 0
                time.sleep(0.01)
                continue

            video_fails = 0
            if ctype == "video_test":
                self.video_frame_idx += 1
                pace = (1.0 / max(5.0, self.video_fps)) - (time.perf_counter() - t_read0)
                if pace > 0.002:
                    time.sleep(min(pace, 0.1))

            was_connected = self.connected
            fails = 0
            self.connected = True
            self.error = None
            if not was_connected:
                log("AI camera connected — receiving real frames")
            now_wall = time.time()
            now_mono = time.perf_counter()
            with self.lock:
                self.frame = frame
                self.frame_time = now_wall
                self.frame_mono = now_mono
                self.frame_id += 1

    def _stale_limit(self):
        ctype = str(self.config.get("camera_type") or "network").lower()
        return 6.0 if ctype == "video_test" else 2.0

    def read(self):
        limit = self._stale_limit()
        with self.lock:
            if self.frame is None or time.time() - self.frame_time > limit:
                return False, None, self.frame_id
            return True, self.frame.copy(), self.frame_id

    def read_if_new(self, last_frame_id):
        """Return a copied frame only when frame_id advanced, avoiding idle memcpy overhead."""
        limit = self._stale_limit()
        with self.lock:
            if self.frame is None or time.time() - self.frame_time > limit:
                return False, None, self.frame_id, self.frame_mono
            if self.frame_id == last_frame_id:
                return True, None, self.frame_id, self.frame_mono
            return True, self.frame.copy(), self.frame_id, self.frame_mono

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.5)
        self.thread = None
        self._release_capture(self.cap)
        self.cap = None
        self.connected = False
        self.frame = None
        self.frame_time = 0.0
        self.frame_mono = 0.0
        self.frame_id = 0


# ------------------------------------------------------------ PUBLISHER
class Publisher:
    """Reliable one-connection publisher. The backend never blocks AI inference."""
    def __init__(self, url, on_command):
        self.url = url
        self.on_command = on_command
        self.q = queue.Queue(maxsize=60)
        self.connected = False
        self.running = True
        self.ws = None
        threading.Thread(target=self._run, daemon=True, name="tracker-publisher").start()

    def publish(self, msg):
        # Keep only the newest preview frame; preserve status/command messages.
        if isinstance(msg, (bytes, bytearray)):
            try:
                with self.q.mutex:
                    items = self.q.queue
                    kept = [
                        item for item in items
                        if not isinstance(item, (bytes, bytearray))
                    ]
                    removed = len(items) - len(kept)
                    items.clear()
                    items.extend(kept)
                    self.q.unfinished_tasks = max(
                        0, self.q.unfinished_tasks - removed
                    )
                    self.q.not_full.notify_all()
            except Exception as exc:
                log(f"Preview queue cleanup failed: {exc}")

        try:
            self.q.put_nowait(msg)
        except queue.Full:
            try:
                self.q.get_nowait()
            except queue.Empty:
                pass
            try:
                self.q.put_nowait(msg)
            except queue.Full:
                pass

    def _run(self):
        try:
            import websocket
        except ImportError:
            log("websocket-client not installed; backend publishing disabled")
            return
        retry = 1.0
        while self.running:
            ws = None
            try:
                ws = websocket.create_connection(self.url, timeout=5, enable_multithread=True)
                # Use a generous socket timeout for large JPEG sends under heavy CPU load;
                # select.select() below prevents ws.recv() from blocking the loop.
                ws.settimeout(2.0)
                try:
                    import socket as _socket
                    if ws.sock:
                        ws.sock.setsockopt(_socket.IPPROTO_TCP, _socket.TCP_NODELAY, 1)
                except Exception:
                    pass
                self.ws = ws
                self.connected = True
                retry = 1.0
                log(f"Backend connected: {self.url}")
                while self.running:
                    sent_any = False
                    for _ in range(6):
                        try:
                            raw = self.q.get_nowait()
                        except queue.Empty:
                            break
                        sent_any = True
                        if isinstance(raw, (bytes, bytearray)):
                            ws.send_binary(raw)
                        else:
                            ws.send(json.dumps(raw, separators=(",", ":")))
                    readable, _, _ = select.select([ws.sock], [], [], 0.001 if sent_any else 0.005)
                    if readable:
                        try:
                            data = ws.recv()
                            if data == "":
                                raise RuntimeError("backend closed websocket")
                            if data:
                                self.on_command(json.loads(data))
                        except websocket.WebSocketTimeoutException:
                            pass
            except Exception as exc:
                if self.connected:
                    log(f"Backend disconnected: {exc}")
                self.connected = False
            finally:
                self.ws = None
                try:
                    if ws:
                        ws.close()
                except Exception:
                    pass
            if self.running:
                time.sleep(retry)
                retry = min(retry * 2, 5.0)

    def close(self):
        self.running = False
        self.connected = False
        try:
            if self.ws:
                self.ws.close()
        except Exception:
            pass


# ------------------------------------------------------------ DEBUG DRAWING
def draw_ball(frame, ball):
    """Draw ONLY a clean green box around the ball (no text, no extra graphics)."""
    if ball is None:
        return
    x1, y1, x2, y2 = [int(v) for v in ball["box"]]
    pad = 3
    th = max(2, frame.shape[1] // 450)
    cv2.rectangle(frame, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), (0, 255, 0), th, cv2.LINE_AA)


def draw_debug_overlay(frame, ball, w, h, tracking, fps, device):
    tx, ty = int(w * TARGET_X), int(h * TARGET_Y)
    dx, dy = int(w * DEAD_ZONE_X), int(h * DEAD_ZONE_Y)
    cv2.rectangle(frame, (tx - dx, ty - dy), (tx + dx, ty + dy), (255, 255, 0), 2)
    cv2.drawMarker(frame, (tx, ty), (255, 255, 0), cv2.MARKER_CROSS, 40, 2)
    if ball is not None:
        cx, cy = int(ball["x"]), int(ball["y"])
        cv2.circle(frame, (cx, cy), 8, (0, 0, 255), -1)
        cv2.line(frame, (tx, ty), (cx, cy), (0, 255, 255), 2)
    cv2.rectangle(frame, (15, 15), (560, 155), (0, 0, 0), -1)
    cv2.putText(frame, "CRICKET BALL AI TRACKER", (30, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"{device}", (30, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"Inference: {fps:.1f} FPS", (30, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(frame, "TRACKING: ON" if tracking else "TRACKING: OFF", (30, 135),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (0, 255, 0) if tracking else (0, 0, 255), 2)


# ------------------------------------------------------------ SYSTEM METRICS
def system_metrics():
    out = {"cpu_load_1m": None, "cpu_temp_c": None, "memory_percent": None}
    try:
        load = os.getloadavg()[0]
        out["cpu_load_1m"] = round(float(load), 2)
    except Exception:
        pass
    try:
        import psutil
        out["memory_percent"] = round(float(psutil.virtual_memory().percent), 1)
        temps = psutil.sensors_temperatures()
        vals = [x.current for group in temps.values() for x in group if getattr(x, "current", None) is not None]
        if vals:
            out["cpu_temp_c"] = round(float(max(vals)), 1)
    except Exception:
        pass
    if out["cpu_temp_c"] is None:
        try:
            raw = Path("/sys/class/thermal/thermal_zone0/temp").read_text().strip()
            out["cpu_temp_c"] = round(int(raw) / 1000.0, 1)
        except Exception:
            pass
    return out


# ------------------------------------------------------------ MAIN
def main():
    global DEVICE, AUTO_CAMERA_TRACK, MIN_TRACK_CONFIDENCE, AI_MAX_FPS
    log("Cricket ball tracker starting")
    cfg = runtime_config()
    DEVICE = str(cfg.get("ai_device") or DEVICE).upper()
    AUTO_CAMERA_TRACK = bool(cfg.get("auto_camera_track", AUTO_CAMERA_TRACK))
    MIN_TRACK_CONFIDENCE = float(cfg.get("min_track_confidence", MIN_TRACK_CONFIDENCE))
    AI_MAX_FPS = max(5, int(cfg.get("ai_max_fps", AI_MAX_FPS)))
    motor_driver = str(cfg.get("motor_driver") or MOTOR_DRIVER).lower()
    pan_step_pin = int(cfg.get("pan_step_pin", PAN_STEP_PIN))
    pan_dir_pin = int(cfg.get("pan_dir_pin", PAN_DIR_PIN))
    tilt_step_pin = int(cfg.get("tilt_step_pin", TILT_STEP_PIN))
    tilt_dir_pin = int(cfg.get("tilt_dir_pin", TILT_DIR_PIN))
    detector = Detector()
    detector.load(cfg.get("model_path") or MODEL_PATH)
    if not detector.ready:
        log(f"AI OFFLINE: {detector.error}  (will keep running; use reload_model)")

    if motor_driver in ("gpio", "uln2003"):
        try:
            if motor_driver == "uln2003":
                from hardware.stepper_gpio import ULN2003PanTilt
                controller = ULN2003PanTilt(pan_step_pin, pan_dir_pin, tilt_step_pin, tilt_dir_pin,
                                            max_pan_sps=250, log=log)
            else:
                from hardware.stepper_gpio import GpioStepperPanTilt
                controller = GpioStepperPanTilt(pan_step_pin, pan_dir_pin, tilt_step_pin, tilt_dir_pin,
                                                GPIO_MAX_PAN_SPS, GPIO_MAX_TILT_SPS, log)
        except Exception as exc:
            log(f"GPIO motor setup failed; motors disabled: {exc}")
            controller = PanTiltController(SERIAL_PORT, SERIAL_BAUDRATE, False)
    else:
        controller = PanTiltController(SERIAL_PORT, SERIAL_BAUDRATE,
                                       USE_SERIAL if motor_driver == "serial" else False)
    camera = None
    camera_lock = threading.RLock()
    tracker = BallTracker()
    static_fp = StaticFalsePositiveTracker()
    state = {"tracking": False, "camera": False, "reload": False, "auto_zoom": False}
    follow_engaged = False
    inference_fps = 0.0
    cam_fps = 0.0

    def ensure_camera():
        nonlocal camera
        with camera_lock:
            cur_cfg = runtime_config()
            if camera is None:
                camera = CameraReader(cur_cfg).start()
            else:
                camera.update_config(cur_cfg)
                if not camera.running:
                    camera.start()
            return camera

    def stop_camera():
        nonlocal camera
        with camera_lock:
            if camera is not None:
                camera.stop()
                camera = None

    def on_command(msg):
        global DEVICE
        nonlocal camera, cfg, follow_engaged
        cmd = msg.get("command") or msg.get("type")
        log(f"Command: {cmd}")
        if cmd == "start_camera":
            state["camera"] = True
            ensure_camera()
            pub.publish(status_msg(camera, detector, state, inference_fps, cam_fps, 0, pub))
        elif cmd == "stop_camera":
            state["tracking"] = False
            state["camera"] = False
            follow_engaged = False
            tracker.reset()
            static_fp.reset()
            controller.stop()
            stop_camera()
            pub.publish(status_msg(None, detector, state, 0, 0, 0, pub))
        elif cmd == "start_tracking":
            cfg = runtime_config()
            desired_device = str(cfg.get("ai_device") or DEVICE).upper()
            if desired_device != DEVICE or not detector.ready:
                DEVICE = desired_device
                detector.load(cfg.get("model_path") or MODEL_PATH)
            if not detector.ready:
                log(f"Cannot start tracking: {detector.error or 'AI model not ready'}")
                state["tracking"] = False
                err_status = status_msg(camera, detector, state, inference_fps, cam_fps, 0, pub)
                err_status["model_error"] = detector.error or "AI model not ready"
                pub.publish(err_status)
                return
            state["camera"] = True
            state["tracking"] = True
            follow_engaged = False
            ensure_camera()
            tracker.reset()
            static_fp.reset()
            log("🎯 Ball tracking started")
            pub.publish(status_msg(camera, detector, state, inference_fps, cam_fps, 0, pub))
        elif cmd == "stop_tracking":
            state["tracking"] = False
            follow_engaged = False
            tracker.reset()
            static_fp.reset()
            controller.stop()
            pub.publish(status_msg(camera, detector, state, inference_fps, cam_fps, 0, pub))
        elif cmd == "restart_camera":
            state["camera"] = True
            cam = ensure_camera()
            cam.restart()
            pub.publish(status_msg(cam, detector, state, inference_fps, cam_fps, 0, pub))
        elif cmd in ("reload_model", "reload_config"):
            state["reload"] = True
        elif cmd == "enable_auto_zoom":
            state["auto_zoom"] = True
            pub.publish(status_msg(camera, detector, state, inference_fps, cam_fps, 0, pub))
            log("Auto zoom enabled")
        elif cmd == "disable_auto_zoom":
            state["auto_zoom"] = False
            pub.publish(status_msg(camera, detector, state, inference_fps, cam_fps, 0, pub))
            log("Auto zoom disabled")
        elif cmd == "set_pitch_home":
            if hasattr(controller, "set_home"):
                controller.set_home()
            log("📍 Cricket pitch home position set and calibrated")
            st = status_msg(camera, detector, state, inference_fps, cam_fps, 0, pub)
            st["message"] = "📍 Pitch home position calibrated"
            pub.publish(st)
        elif cmd == "return_pitch_home":
            follow_engaged = False
            if hasattr(controller, "return_to_home"):
                controller.return_to_home()
            log("🏠 Returning camera rotation to fixed cricket pitch")
            st = status_msg(camera, detector, state, inference_fps, cam_fps, 0, pub)
            st["message"] = "🏠 Returning to cricket pitch"
            pub.publish(st)
        elif cmd == "video_pause":
            with camera_lock:
                if camera is not None:
                    camera.video_paused = True
        elif cmd == "video_resume":
            with camera_lock:
                if camera is not None:
                    camera.video_paused = False
        elif cmd == "video_step":
            with camera_lock:
                if camera is not None:
                    camera.video_paused = True
                    camera.video_step = True
        elif cmd == "video_seek":
            with camera_lock:
                if camera is not None and msg.get("frame") is not None:
                    camera.video_seek_idx = int(msg["frame"])

    pub = Publisher(BACKEND_WS_URL, on_command)

    if SHOW_DEBUG_WINDOW:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        if FULLSCREEN:
            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    frame_number = 0
    last_detections = []
    inference_times = []
    latencies = []
    fps_counter = 0
    last_print = last_status = last_pub = last_preview = time.perf_counter()
    last_detection_ts = None
    last_inference_at = 0.0
    ball = None
    last_cam_state = None
    last_processed_frame_id = -1
    camera_fps_ema = 0.0
    last_camera_frame_time = None
    out_of_pitch_since = 0.0
    stationary_since = 0.0
    last_pan_cmd = 0
    last_tilt_cmd = 0
    motor_latency_ms = 0.0
    last_zoom_sig = None
    inf_frame = None
    last_dbg = 0.0
    test_stats = {"frames": 0, "detected": 0, "missed": 0, "low_conf_rejected": 0, "red": 0, "white": 0}

    # Background inference worker keeps live camera preview & broadcast at full
    # camera FPS even when CPU YOLO inference takes 150-400ms.
    inf_lock = threading.Lock()
    inf_event = threading.Event()
    inf_pending = {"frame": None, "frame_time": 0.0, "capture_mono": 0.0, "hint": None}
    inf_result = {"detections": [], "elapsed": 0.0, "latency": 0.0, "capture_mono": 0.0, "seq": 0, "frame": None}
    inf_stop = False
    last_inf_seq = 0

    def _inference_loop():
        while not inf_stop:
            if not inf_event.wait(timeout=0.2):
                continue
            inf_event.clear()
            with inf_lock:
                f_copy = inf_pending["frame"]
                f_time = inf_pending["frame_time"]
                f_mono = inf_pending["capture_mono"]
                hint = inf_pending.get("hint")
                inf_pending["frame"] = None
            if f_copy is None:
                continue
            t0 = time.perf_counter()
            try:
                # Strictly single-pass per cycle: fast ROI when locked on active ball, else single full-frame search.
                if hint is not None:
                    dets = _detect_roi(detector, f_copy, hint[0], hint[1], hint[2])
                else:
                    dets = detector.detect(f_copy)
            except Exception as e:
                log(f"Inference error: {e}")
                dets = []
            el = time.perf_counter() - t0
            lat = max(0.0, time.perf_counter() - f_mono) if f_mono else (max(0.0, time.time() - f_time) if f_time else el)
            with inf_lock:
                inf_result["detections"] = dets
                inf_result["elapsed"] = el
                inf_result["latency"] = lat
                inf_result["capture_mono"] = f_mono
                inf_result["frame"] = f_copy
                inf_result["seq"] += 1

    inf_thread = threading.Thread(target=_inference_loop, daemon=True)
    inf_thread.start()

    # JPEG resize/encode runs in its own thread so it never delays detection or motor control.
    prev_lock = threading.Lock()
    prev_event = threading.Event()
    prev_slot = {"frame": None}

    def _preview_loop():
        while not inf_stop:
            if not prev_event.wait(timeout=0.2):
                continue
            prev_event.clear()
            with prev_lock:
                pf = prev_slot["frame"]
                prev_slot["frame"] = None
            if pf is None:
                continue
            try:
                ph, pw = pf.shape[:2]
                small = pf
                if PREVIEW_WIDTH and pw > PREVIEW_WIDTH:
                    small = cv2.resize(pf, (PREVIEW_WIDTH, int(ph * PREVIEW_WIDTH / pw)), interpolation=cv2.INTER_AREA)
                okj, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_QUALITY])
                if okj:
                    pub.publish(jpg.tobytes())
            except Exception:
                pass

    threading.Thread(target=_preview_loop, daemon=True, name="preview-encoder").start()

    log("System ready — AI process is idle until Start Tracking is pressed")
    try:
        while True:
            if state["reload"]:
                state["reload"] = False
                cfg = runtime_config()
                desired_device = str(cfg.get("ai_device") or DEVICE).upper()
                AUTO_CAMERA_TRACK = bool(cfg.get("auto_camera_track", AUTO_CAMERA_TRACK))
                MIN_TRACK_CONFIDENCE = float(cfg.get("min_track_confidence", MIN_TRACK_CONFIDENCE))
                AI_MAX_FPS = max(5, int(cfg.get("ai_max_fps", AI_MAX_FPS)))
                if desired_device != DEVICE:
                    DEVICE = desired_device
                detector.load(cfg.get("model_path") or MODEL_PATH)
                static_fp.reset()
                test_stats = {"frames": 0, "detected": 0, "missed": 0, "low_conf_rejected": 0, "red": 0, "white": 0}
                with camera_lock:
                    if camera is not None:
                        camera.update_config(cfg)
                log("Model reloaded" if detector.ready else f"AI OFFLINE: {detector.error}")

            if not state["camera"]:
                ball = None
                last_pan_cmd = last_tilt_cmd = 0
                controller.stop()
                now = time.perf_counter()
                if now - last_status >= 1.0:
                    last_status = now
                    pub.publish(status_msg(None, detector, state, 0, 0, 0, pub))
                time.sleep(0.08)
                continue

            cam = ensure_camera()
            ok, frame, frame_id, frame_mono = cam.read_if_new(last_processed_frame_id)
            if not ok:
                if last_cam_state is not False:
                    log(f"CAMERA OFFLINE: {cam.error or 'no frames'}")
                    last_cam_state = False
                ball = None
                tracker.update(None)
                last_pan_cmd = last_tilt_cmd = 0
                controller.stop()
                now = time.perf_counter()
                if now - last_status >= 1.0:
                    last_status = now
                    pub.publish(status_msg(cam, detector, state, 0, 0, 0, pub))
                time.sleep(0.03)
                continue

            if last_cam_state is not True:
                log("Camera online")
                last_cam_state = True

            if frame is None or frame_id == last_processed_frame_id:
                time.sleep(0.002)
                continue
            last_processed_frame_id = frame_id
            is_video_test = str(cam.config.get("camera_type") or "").lower() == "video_test"

            h, w = frame.shape[:2]
            frame_number += 1
            fps_counter += 1
            now = time.perf_counter()
            if last_camera_frame_time is not None:
                dt_frame = now - last_camera_frame_time
                if dt_frame > 0:
                    inst_fps = min(120.0, 1.0 / dt_frame)
                    camera_fps_ema = inst_fps if camera_fps_ema <= 0 else (0.85 * camera_fps_ema + 0.15 * inst_fps)
            last_camera_frame_time = now

            new_inf = False
            inf_cap_mono = 0.0
            if detector.ready and state["tracking"]:
                inference_due = (now - last_inference_at) >= (1.0 / max(1, AI_MAX_FPS))
                if inference_due and frame_number % max(1, INFERENCE_EVERY_N_FRAMES) == 0:
                    with inf_lock:
                        if inf_pending["frame"] is None:
                            inf_pending["frame"] = frame.copy()
                            inf_pending["frame_time"] = cam.frame_time
                            inf_pending["capture_mono"] = frame_mono or now
                            hint = None
                            if tracker.initialized and tracker.last_seen == 0:
                                hp = tracker.predict_at(frame_mono or now)
                                if hp is not None:
                                    spd = (tracker.velocity_x ** 2 + tracker.velocity_y ** 2) ** 0.5
                                    dt_pred = max(0.05, min(0.30, (frame_mono or now) - (tracker.t_meas or now)))
                                    roi_sz = int(min(min(w, h), max(256, min(448, ROI_SIZE + spd * dt_pred * 0.9))))
                                    hint = (hp[0], hp[1], roi_sz, 0)
                            inf_pending["hint"] = hint
                            last_inference_at = now
                            inf_event.set()
                with inf_lock:
                    if inf_result["seq"] != last_inf_seq:
                        last_inf_seq = inf_result["seq"]
                        last_detections = inf_result["detections"]
                        inf_frame = inf_result.get("frame")
                        inf_cap_mono = float(inf_result.get("capture_mono") or 0.0)
                        tracker.latency = float(inf_result["latency"])
                        new_inf = True
                        inference_times.append(inf_result["elapsed"])
                        latencies.append(inf_result["latency"])
                        del inference_times[:-100]
                        del latencies[:-100]
                detections = last_detections
            else:
                detections = []

            if new_inf:
                t_eval = inf_cap_mono if (inf_cap_mono > 0.0 and inf_cap_mono <= now) else now
                pred_xy = tracker.predict_at(t_eval)
                gate = tracker.gate_px(t_eval, w)
                raw_ball = select_best_ball(
                    detections, w, h,
                    pred_xy[0] if pred_xy else None, pred_xy[1] if pred_xy else None,
                    frame=inf_frame if inf_frame is not None else frame,
                    static_fp=static_fp, gate_px=gate,
                )
                if DEBUG_DETECTIONS and now - last_dbg >= 1.0:
                    last_dbg = now
                    log("RAW detections: " + (", ".join(f"{d['confidence']:.2f}@{d['box']}" for d in detections) or "none")
                        + f" | picked={'yes' if raw_ball else 'no'}")
                if raw_ball is not None and float(raw_ball.get("confidence", 0.0)) < MIN_TRACK_CONFIDENCE:
                    keep = False
                    if pred_xy is not None and gate and tracker.hits >= 1:
                        d_in = ((raw_ball["x"] - pred_xy[0]) ** 2 + (raw_ball["y"] - pred_xy[1]) ** 2) ** 0.5
                        if d_in <= gate and float(raw_ball["confidence"]) >= MIN_TRACK_CONFIDENCE * TRACK_HYSTERESIS:
                            keep = True
                    if not keep:
                        test_stats["low_conf_rejected"] += 1
                        raw_ball = None
                ball = tracker.update(raw_ball, now, t_cap=t_eval)
                if ball is not None:
                    last_detection_ts = time.time()
            elif state["tracking"] and detector.ready:
                ball = tracker.coast(now)
            else:
                ball = None

            if state["tracking"]:
                test_stats["frames"] += 1
                if ball is not None:
                    test_stats["detected"] += 1
                    c_lbl = ball.get("ball_color")
                    if c_lbl in ("red", "white"):
                        test_stats[c_lbl] += 1
                else:
                    test_stats["missed"] += 1

            predicted = tracker.predict()
            cx, cy = predicted if predicted is not None else ((ball["x"], ball["y"]) if ball is not None else (None, None))

            if is_video_test:
                follow_engaged = bool(ball is not None)
                last_pan_cmd = last_tilt_cmd = 0
                controller.stop()
                zoom = calculate_zoom(cx, cy, w, h) if cx is not None else 1.0
            elif (state["tracking"] and AUTO_CAMERA_TRACK and cx is not None
                  and tracker.last_seen <= max(MAX_LOST_FRAMES, int(COAST_MAX_SEC * 18))
                  and (ball is None or float(ball.get("confidence", 0)) >= MIN_TRACK_CONFIDENCE * min(1.0, TRACK_HYSTERESIS))):
                nx, ny = cx / max(1, w), cy / max(1, h)
                in_pitch_zone = abs(nx - 0.5) <= 0.20 and abs(ny - 0.5) <= 0.25
                ball_speed = (tracker.velocity_x ** 2 + tracker.velocity_y ** 2) ** 0.5

                if not follow_engaged:
                    if in_pitch_zone:
                        out_of_pitch_since = 0.0
                    else:
                        if out_of_pitch_since == 0.0:
                            out_of_pitch_since = now
                        if (now - out_of_pitch_since) >= 0.15 and ball_speed >= max(12.0, w * 0.010):
                            follow_engaged = True
                            stationary_since = 0.0
                else:
                    motors_active = abs(last_pan_cmd) > 5 or abs(last_tilt_cmd) > 5
                    settled_near_center = abs(nx - TARGET_X) <= DEAD_ZONE_X and abs(ny - TARGET_Y) <= DEAD_ZONE_Y
                    if ball_speed < max(10.0, w * 0.01) and (not motors_active or settled_near_center):
                        if stationary_since == 0.0:
                            stationary_since = now
                        elif (now - stationary_since) >= 1.2:
                            follow_engaged = False
                            out_of_pitch_since = 0.0
                            stationary_since = 0.0
                    else:
                        stationary_since = 0.0

                if follow_engaged:
                    t_m0 = time.perf_counter()
                    pan, tilt = calculate_pan_tilt(
                        cx, cy, w, h,
                        vx=tracker.velocity_x, vy=tracker.velocity_y,
                        prev_pan=last_pan_cmd, prev_tilt=last_tilt_cmd,
                    )
                    controller.send(pan, tilt)
                    motor_latency_ms = round((time.perf_counter() - t_m0) * 1000.0, 3)
                    last_pan_cmd, last_tilt_cmd = pan, tilt
                    zoom = calculate_zoom(cx, cy, w, h)
                else:
                    last_pan_cmd = last_tilt_cmd = 0
                    if hasattr(controller, "return_to_home"):
                        controller.return_to_home()
                    else:
                        controller.stop()
                    zoom = 1.0
            else:
                out_of_pitch_since = 0.0
                stationary_since = 0.0
                follow_engaged = False
                last_pan_cmd = last_tilt_cmd = 0
                if hasattr(controller, "return_to_home"):
                    controller.return_to_home()
                else:
                    controller.stop()
                zoom = 1.0

            zoom_sig = (follow_engaged, round(zoom, 2), cx is not None)
            if zoom_sig != last_zoom_sig:
                last_zoom_sig = zoom_sig
                pub.publish({
                    "type": "zoom",
                    "zoom_factor": zoom,
                    "ball_x": cx if follow_engaged else None,
                    "ball_y": cy if follow_engaged else None,
                })

            recent = inference_times[-30:]
            avg = sum(recent) / len(recent) if recent else 0
            inference_fps = 1.0 / avg if avg > 0 else 0

            if ball is not None and now - last_pub >= PUBLISH_INTERVAL:
                last_pub = now
                pub.publish({
                    "type": "ball_detection", "timestamp": time.time(),
                    "detected": True, "confidence": round(ball["confidence"], 3),
                    "x": int(ball["x"]), "y": int(ball["y"]), "box": list(ball["box"]),
                    "vx": ball.get("vx", 0.0), "vy": ball.get("vy", 0.0),
                    "ball_color": ball.get("ball_color", "unknown"),
                    "trail": list(tracker.trail),
                    "frame_width": w, "frame_height": h, "fps": round(inference_fps, 1),
                    "inference_ms": round(avg * 1000, 1),
                    "motor_target_x": round(w * TARGET_X, 1), "motor_target_y": round(h * TARGET_Y, 1),
                    "zoom_factor": zoom, "shot_active": follow_engaged,
                    "predicted": bool(ball.get("predicted", False)),
                    "preview_has_box": bool(PREVIEW_DRAW_BOX),
                })

            box_ball = None
            if ball is not None and tracker.last_seen == 0:
                age_done = (now - tracker.t_inf_done) if tracker.t_inf_done is not None else 999.0
                box_limit = min(0.45, max(BOX_MAX_COAST_SEC, tracker.latency * 1.35 + 0.06))
                if not ball.get("predicted", False) or age_done <= box_limit:
                    box_ball = ball
            if PREVIEW_DRAW_BOX or SHOW_DEBUG_WINDOW:
                draw_ball(frame, box_ball)

            if (PREVIEW_STREAM and pub.connected
                    and now - last_preview >= 1.0 / max(1, PREVIEW_FPS)):
                last_preview = now
                with prev_lock:
                    prev_slot["frame"] = frame if SHOW_DEBUG_WINDOW else frame.copy()
                prev_event.set()

            if now - last_status >= 1.0:
                cam_fps = camera_fps_ema if camera_fps_ema > 0 else (fps_counter / (now - last_print) if now > last_print else 0)
                last_status = now
                lat = (sum(latencies[-30:]) / len(latencies[-30:]) * 1000 if latencies else 0)
                pub.publish(status_msg(cam, detector, state, inference_fps, cam_fps, lat, pub,
                                       ball, last_detection_ts, w, h, avg * 1000,
                                       pan_cmd=last_pan_cmd, tilt_cmd=last_tilt_cmd,
                                       motor_latency_ms=motor_latency_ms, test_stats=test_stats))

            if SHOW_DEBUG_WINDOW:
                if SHOW_DEBUG_OVERLAY:
                    draw_debug_overlay(frame, ball, w, h, state["tracking"], inference_fps, detector.device_used or "NO AI")
                disp = frame
                if DISPLAY_WIDTH and DISPLAY_WIDTH != w:
                    disp = cv2.resize(frame, (DISPLAY_WIDTH, int(h * DISPLAY_WIDTH / w)))
                cv2.imshow(WINDOW_NAME, disp)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == 32:
                    on_command({"command": "stop_tracking"})

            if now - last_print >= 1.0:
                display_fps = camera_fps_ema if camera_fps_ema > 0 else (fps_counter / (now - last_print) if now > last_print else 0)
                print(f"\rCamera FPS: {display_fps:.1f} | Inference: {inference_fps:.1f} | Ball: {'YES' if ball else 'NO'}", end="", flush=True)
                fps_counter = 0
                last_print = now
    except KeyboardInterrupt:
        pass
    finally:
        inf_stop = True
        inf_event.set()
        prev_event.set()
        print()
        log("Stopping...")
        controller.close()
        stop_camera()
        pub.close()
        if SHOW_DEBUG_WINDOW:
            cv2.destroyAllWindows()
        log("Stopped")


def status_msg(camera, detector, state, fps, cam_fps, latency_ms, pub,
               ball=None, last_ts=None, w=0, h=0, inference_ms=0,
               pan_cmd=0, tilt_cmd=0, motor_latency_ms=0.0, test_stats=None):
    cam_connected = bool(camera and camera.connected)
    cam_running = bool(state.get("camera") or (camera and camera.running))
    cam_error = camera.error if camera else ("Tracking stopped" if not state["tracking"] else "Camera not started")
    ctype = str((camera.config or {}).get("camera_type") or "network").lower() if camera else "network"
    return {
        "type": "status", "timestamp": time.time(),
        "camera": "CONNECTED" if cam_connected else "OFFLINE",
        "camera_type": ctype,
        "camera_error": cam_error,
        "model": "READY" if detector.ready else "OFFLINE",
        "model_error": detector.error,
        "device": detector.device_used,
        "openvino": detector.ov_version,
        "tracking": bool(state["tracking"]),
        "camera_running": cam_running,
        "motor": "DISABLED (VIDEO TEST)" if ctype == "video_test" else ("FOLLOWING" if state["tracking"] and ball is not None else "STOPPED"),
        "pan_cmd": int(pan_cmd), "tilt_cmd": int(tilt_cmd),
        "motor_latency_ms": float(motor_latency_ms),
        "fps": round(fps, 1), "camera_fps": round(cam_fps, 1),
        "latency_ms": round(latency_ms, 1),
        "inference_ms": round(inference_ms, 1),
        "detected": ball is not None,
        "ball_color": ball.get("ball_color") if ball else None,
        "confidence": round(ball["confidence"], 3) if ball else None,
        "x": int(ball["x"]) if ball else None,
        "y": int(ball["y"]) if ball else None,
        "last_detection": last_ts,
        "frame_width": w, "frame_height": h,
        "auto_camera_track": bool(AUTO_CAMERA_TRACK),
        "auto_zoom": bool(state.get("auto_zoom", False)),
        "min_track_confidence": round(float(MIN_TRACK_CONFIDENCE), 3),
        "video_paused": bool(getattr(camera, "video_paused", False)) if ctype == "video_test" else False,
        "video_frame_idx": int(getattr(camera, "video_frame_idx", 0)) if ctype == "video_test" else 0,
        "video_total_frames": int(getattr(camera, "video_total_frames", 0)) if ctype == "video_test" else 0,
        "test_stats": dict(test_stats) if test_stats else None,
        "system": system_metrics(),
    }


if __name__ == "__main__":
    main()