"""
Training router — UI-driven and continuous ball-tracking model improvement.

Features:
- Frame capture, manual annotation, dataset building, YOLO fine-tuning & OpenVINO export
- Continuous active learning: automatically harvests diverse frames and auto-labels them
    during live camera usage (high-confidence ball frames + background negative frames)
- Cumulative training: preserves all historical training samples across matches so the
    model never forgets previous capabilities
- Safety & quality preservation: starts fine-tuning from models/best.pt with frozen
    backbone layers, archives timestamped backups, and hot-reloads the active AI tracker
    process via WebSocket with zero camera downtime.

Endpoints:
  POST /api/training/capture          upload or grab a live camera JPEG frame
  GET  /api/training/frames           list frames + label status
  GET  /api/training/frames/{n}/image serve frame image
  GET  /api/training/frames/{n}/label get YOLO boxes
  POST /api/training/frames/{n}/label save YOLO boxes
  DELETE /api/training/frames/{n}     delete frame
  POST /api/training/run              start manual fine-tune training
  GET  /api/training/status           training progress + log
  POST /api/training/deploy           export + deploy best model & hot-reload tracker
  POST /api/training/stop             stop running training
  GET  /api/training/auto/status      continuous auto-train state & harvest counters
  POST /api/training/auto/toggle      toggle auto-harvest and auto-train
  POST /api/training/auto/train-now   trigger immediate fine-tune & auto-deploy in background
  GET  /api/training/models/history   get model backup list and version history
  POST /api/training/models/rollback  rollback to a previous timestamped model backup
"""
from __future__ import annotations
import asyncio
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

ROOT        = Path(__file__).resolve().parent.parent
TRAIN_DIR   = ROOT / "data" / "training_frames"
IMAGES_DIR  = TRAIN_DIR / "images"
LABELS_DIR  = TRAIN_DIR / "labels"
REVIEW_FILE = TRAIN_DIR / "needs_review.json"
DATASET_DIR = ROOT / "data" / "training_dataset"
MODELS_DIR  = ROOT / "models"
BACKUP_DIR  = MODELS_DIR / "backup"

for _d in (IMAGES_DIR, LABELS_DIR, DATASET_DIR, BACKUP_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ── Shared mutable state ───────────────────────────────────────────────────────
_state: dict = {
    "status": "idle",   # idle | running | done | error
    "phase":  "",
    "progress": 0,
    "log": [],
    "metrics": {},
    "best_model": None,
}
_proc: subprocess.Popen | None = None
_lock = threading.Lock()
_auto_label_skipped: set[str] = set()
_rejected_cache: dict[str, str] = {}


def _load_review_set() -> set[str]:
    if REVIEW_FILE.exists():
        try:
            return set(json.loads(REVIEW_FILE.read_text(encoding="utf-8")) or [])
        except Exception:
            return set()
    return set()


def _save_review_set(items: set[str]):
    REVIEW_FILE.parent.mkdir(parents=True, exist_ok=True)
    REVIEW_FILE.write_text(json.dumps(sorted(items), indent=2), encoding="utf-8")


def _mark_needs_review(names: list[str] | set[str]):
    with _lock:
        s = _load_review_set()
        s.update(names)
        _save_review_set(s)


def _mark_approved(names: list[str] | set[str]):
    with _lock:
        s = _load_review_set()
        changed = False
        for n in names:
            if n in s:
                s.discard(n)
                changed = True
        if changed:
            _save_review_set(s)


_auto_state: dict = {
    "enabled": True,
    "harvested_session": 0,
    "total_harvested": 0,
    "is_training": False,
    "last_train_time": 0.0,
    "last_mAP50": None,
    "last_harvest_pos": 0.0,
    "last_harvest_neg": 0.0,
    "was_camera_running": False,
}
_harvester_started = False


def _log(*msgs):
    for m in msgs:
        for line in str(m).splitlines():
            line = line.rstrip()
            if line:
                # Ensure ASCII-safe logging to avoid Windows cp1252 encoding issues
                line = line.encode("ascii", errors="replace").decode("ascii")
                _state["log"].append(line)
    if len(_state["log"]) > 800:
        _state["log"] = _state["log"][-800:]


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except Exception:
        return False


def _capture_bytes(uploaded: bytes, frame_getter):
    """Return a JPEG supplied by a client or by the shared live camera."""
    body = uploaded or (frame_getter() if frame_getter else None)
    if not body:
        raise HTTPException(
            409,
            "Camera is not delivering live frames. Start Camera in Live Preview first.",
        )
    if not isinstance(body, bytes) or not body.startswith(b"\xff\xd8"):
        raise HTTPException(400, "Camera did not provide a valid JPEG frame")
    return body


def _notify_tracker(camera_control, loop_getter=None):
    """Notify the active AI tracker to reload models without restarting the process."""
    if camera_control:
        try:
            import inspect
            if inspect.iscoroutinefunction(camera_control):
                loop = loop_getter() if loop_getter else None
                if loop is None:
                    try:
                        loop = asyncio.get_running_loop()
                    except RuntimeError:
                        loop = None
                if loop is not None and loop.is_running():
                    asyncio.run_coroutine_threadsafe(camera_control("reload_model"), loop)
                else:
                    asyncio.run(camera_control("reload_model"))
            else:
                camera_control("reload_model")
            _log("⚡ AI ball tracker notified: active model hot-reloaded into live camera feed!")
        except Exception as exc:
            _log(f"Model hot-reload note: {exc}")


def _record_model_history(model_path, metrics):
    """Save an immutable audit trail of deployed models and validation scores."""
    try:
        history_file = MODELS_DIR / "model_history.json"
        history = []
        if history_file.exists():
            try:
                history = json.loads(history_file.read_text(encoding="utf-8"))
            except Exception:
                history = []
        all_imgs = list(IMAGES_DIR.glob("*.jpg"))
        entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model_file": str(model_path),
            "mAP50": metrics.get("mAP50"),
            "mAP50_95": metrics.get("mAP50_95"),
            "total_frames": len(all_imgs),
        }
        history.insert(0, entry)
        history_file.write_text(json.dumps(history[:50], indent=2), encoding="utf-8")
    except Exception as exc:
        _log(f"History record note: {exc}")


def _model_eval_snapshot(model_path: Path, sample_limit: int = 24) -> dict:
    """Evaluate a YOLO model on labeled/negative frames using the shared detector logic."""
    try:
        import cv2
        from ai import ball_tracker as bt
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    val_imgs_dir = DATASET_DIR / "images" / "val"
    val_lbls_dir = DATASET_DIR / "labels" / "val"
    if val_imgs_dir.exists() and any(val_imgs_dir.glob("*.jpg")):
        img_dir, lbl_dir = val_imgs_dir, val_lbls_dir
    else:
        img_dir, lbl_dir = IMAGES_DIR, LABELS_DIR

    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp")) if img_dir.exists() else []
    imgs = imgs[:sample_limit]
    if not imgs:
        return {"ok": True, "frames": 0, "pos_recall": None, "fp_rate": None, "mean_ms": None}

    det = bt.Detector()
    if not det.load(str(model_path)):
        return {"ok": False, "error": det.error or "Failed to load model"}

    pos_total = pos_hits = neg_total = neg_fp = 0
    latencies = []
    for p in imgs:
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        lbl = lbl_dir / f"{p.stem}.txt"
        gt = []
        if lbl.exists():
            for ln in lbl.read_text(encoding="utf-8").splitlines():
                ps = ln.split()
                if len(ps) == 5:
                    _, cx, cy, bw, bh = [float(v) for v in ps]
                    gt.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
        t0 = time.perf_counter()
        dets = det.detect(frame)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        ball = bt.select_best_ball(dets, w, h, frame=frame)
        if ball is not None and ball.get("confidence", 0.0) < 0.25:
            ball = None
        if gt:
            pos_total += 1
            if ball is not None:
                bx, by = ball["x"], ball["y"]
                if any(g[0] - 25 <= bx <= g[2] + 25 and g[1] - 25 <= by <= g[3] + 25 for g in gt):
                    pos_hits += 1
        else:
            neg_total += 1
            if ball is not None:
                neg_fp += 1

    return {
        "ok": True,
        "frames": len(latencies),
        "pos_total": pos_total,
        "pos_hits": pos_hits,
        "pos_recall": round(pos_hits / pos_total, 4) if pos_total else None,
        "neg_total": neg_total,
        "neg_fp": neg_fp,
        "fp_rate": round(neg_fp / neg_total, 4) if neg_total else 0.0,
        "mean_ms": round(sum(latencies) / max(1, len(latencies)), 2),
    }


def _validate_candidate_model(candidate_pt: Path, candidate_metrics: dict | None = None) -> tuple[bool, dict, str]:
    """Compare a newly trained candidate model against the currently deployed models/best.pt."""
    active_pt = MODELS_DIR / "best.pt"
    cand_eval = _model_eval_snapshot(candidate_pt)
    if not cand_eval.get("ok"):
        return False, {"candidate": cand_eval}, f"Candidate model failed to load: {cand_eval.get('error')}"

    if not active_pt.exists():
        return True, {"candidate": cand_eval, "active": None}, "No existing model deployed; candidate approved."

    active_eval = _model_eval_snapshot(active_pt)
    comparison = {"candidate": cand_eval, "active": active_eval, "candidate_metrics": candidate_metrics or {}}

    # 1. Check historical mAP50 regression if previous deployed mAP50 is recorded
    new_m50 = (candidate_metrics or {}).get("mAP50")
    history_file = MODELS_DIR / "model_history.json"
    prev_m50 = None
    if history_file.exists():
        try:
            hist = json.loads(history_file.read_text(encoding="utf-8")) or []
            for h in hist:
                if h.get("mAP50") is not None:
                    prev_m50 = float(h["mAP50"])
                    break
        except Exception:
            pass
    if new_m50 is not None and prev_m50 is not None and float(new_m50) < prev_m50 - 0.06:
        return False, comparison, f"Validation mAP50 dropped ({new_m50:.3f} < previous {prev_m50:.3f} - 0.06)"

    # 2. Check frame-level positive recall & false-positive rate against active model
    if active_eval.get("ok") and active_eval.get("pos_recall") is not None and cand_eval.get("pos_recall") is not None:
        if cand_eval["pos_recall"] + 0.10 < active_eval["pos_recall"]:
            return False, comparison, (
                f"Candidate recall ({cand_eval['pos_recall']:.2%}) dropped >10% below active ({active_eval['pos_recall']:.2%})"
            )
    if active_eval.get("ok") and active_eval.get("fp_rate") is not None and cand_eval.get("fp_rate") is not None:
        if cand_eval["fp_rate"] > active_eval["fp_rate"] + 0.15:
            return False, comparison, (
                f"Candidate false-positive rate ({cand_eval['fp_rate']:.2%}) spiked above active ({active_eval['fp_rate']:.2%})"
            )

    return True, comparison, "Candidate validated against active model without regression."


def _prune_training_artifacts(keep_backups: int = 5, keep_runs: int = 1):
    """Prevent old runs/detect checkpoints and duplicate model backups from filling disk."""
    runs_detect = ROOT / "runs" / "detect"
    if runs_detect.exists():
        run_dirs = sorted(
            [d for d in runs_detect.iterdir() if d.is_dir()],
            key=lambda d: d.stat().st_mtime,
            reverse=True,
        )
        for idx, d in enumerate(run_dirs):
            if idx >= keep_runs:
                shutil.rmtree(d, ignore_errors=True)
            else:
                wdir = d / "weights"
                if wdir.exists():
                    for wf in wdir.glob("epoch*.pt"):
                        wf.unlink(missing_ok=True)
                    last_pt = wdir / "last.pt"
                    if last_pt.exists():
                        last_pt.unlink(missing_ok=True)
                    best_w = wdir / "best.pt"
                    if best_w.exists() and best_w.stat().st_size > 80 * 1024 * 1024:
                        try:
                            from ultralytics.utils.torch_utils import strip_optimizer
                            strip_optimizer(best_w)
                        except Exception:
                            pass

    if BACKUP_DIR.exists():
        import hashlib
        seen_hashes: set[str] = set()
        bdirs = sorted(
            [d for d in BACKUP_DIR.iterdir() if d.is_dir() and (d / "best.pt").exists()],
            key=lambda d: d.stat().st_mtime,
            reverse=True,
        )
        kept = 0
        for d in bdirs:
            pt = d / "best.pt"
            h = hashlib.sha256()
            with pt.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    h.update(chunk)
            digest = h.hexdigest()
            if digest in seen_hashes or kept >= keep_backups:
                shutil.rmtree(d, ignore_errors=True)
            else:
                seen_hashes.add(digest)
                kept += 1


def _validate_yolo_checkpoint(pt_path: Path):
    """Verify an uploaded .pt checkpoint is a runnable Ultralytics YOLO detection model."""
    import torch
    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or ("model" not in ckpt and "ema" not in ckpt):
        raise ValueError("checkpoint dictionary lacks a YOLO 'model' or 'ema' module")
    mod = ckpt.get("model") or ckpt.get("ema")
    if isinstance(mod, dict) or not hasattr(mod, "forward"):
        raise TypeError(
            "checkpoint stores a raw state_dict instead of an Ultralytics YOLO DetectionModel "
            "(for example RF-DETR or custom weights.pt)"
        )
    from ultralytics import YOLO
    YOLO(str(pt_path))


def _yt_dlp_base_opts() -> dict:
    """Resilient yt-dlp options avoiding strict combined MP4 format errors."""
    return {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "ignoreerrors": False,
        "extractor_args": {
            "youtube": {
                "player_client": ["android", "web"],
            }
        },
    }


def _select_best_video_stream(info: dict) -> str | None:
    """Pick a smooth H.264/MP4 <=720p stream first (fast CPU decode & low CDN stalls), falling back to <=1080p."""
    formats = info.get("formats") or []
    valid_video = [
        f for f in formats
        if f.get("url")
        and f.get("vcodec") not in (None, "none")
        and (f.get("protocol") or "").startswith(("http", "m3u8"))
    ]
    if valid_video:
        h264_720 = [
            f for f in valid_video
            if f.get("ext") == "mp4"
            and 240 <= (f.get("height") or 0) <= 720
            and str(f.get("vcodec") or "").startswith("avc1")
        ]
        mp4_hd = [
            f for f in valid_video
            if f.get("ext") == "mp4" and (f.get("height") or 0) <= 1080
        ]
        pool = h264_720 or mp4_hd or valid_video
        pool.sort(key=lambda f: (
            1 if str(f.get("vcodec") or "").startswith("avc1") else 0,
            f.get("height") or 0,
            f.get("tbr") or 0,
        ), reverse=True)
        return pool[0]["url"]

    return info.get("url")


def inspect_youtube_video(url: str) -> dict:
    """Validate YouTube URL accessibility using permitted yt-dlp metadata extraction."""
    raw = str(url or "").strip()
    if not raw or not any(h in raw.lower() for h in ("youtube.com/", "youtu.be/")):
        return {"ok": False, "error": "Enter a valid YouTube URL (youtube.com or youtu.be)."}
    import importlib
    importlib.invalidate_caches()
    try:
        import yt_dlp
    except ImportError:
        return {
            "ok": False,
            "error": "yt-dlp is not installed in this environment. Install with `pip install yt-dlp`, or upload a local cricket video file instead.",
            "missing_dependency": "yt-dlp",
        }

    opts = {
        **_yt_dlp_base_opts(),
        "skip_download": True,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(raw, download=False)
        if not info:
            return {"ok": False, "error": "Unable to read YouTube video metadata."}
        if info.get("is_live"):
            return {"ok": False, "error": "Live YouTube streams cannot be imported as finite training clips; record a clip or use a finished video."}
        stream_url = _select_best_video_stream(info)
        if not stream_url:
            return {"ok": False, "error": "No playable video stream was exposed for this YouTube video (it may be restricted or DRM-protected)."}
        return {
            "ok": True,
            "title": str(info.get("title") or "YouTube Cricket Video"),
            "duration": int(info.get("duration") or 0),
            "stream_url": stream_url,
            "webpage_url": str(info.get("webpage_url") or raw),
        }
    except Exception as exc:
        msg = str(exc)
        if any(k in msg.lower() for k in ("private", "sign in", "drm", "unavailable", "age", "copyright", "blocked")):
            return {"ok": False, "error": f"YouTube video is restricted or unavailable: {msg[:240]}"}
        return {"ok": False, "error": f"YouTube access failed: {msg[:240]}"}


def build_router(auth_dep, frame_getter=None, camera_control=None, store=None, tracker_holder=None, loop_getter=None) -> APIRouter:
    global _harvester_started
    router = APIRouter(prefix="/api/training")

    # Load persistent setting if available
    if store is not None:
        try:
            persisted = store.get("settings/auto_train_enabled")
            if persisted is not None:
                _auto_state["enabled"] = bool(persisted)
        except Exception:
            pass

    # ── Background Continuous Harvester & Training Thread ─────────────────────
    def _harvester_loop():
        while True:
            time.sleep(0.5)
            if not _auto_state["enabled"] or tracker_holder is None:
                continue
            try:
                st = getattr(tracker_holder, "status", None) or {}
                cam_running = bool(st.get("camera_running"))
                now = time.time()

                if cam_running:
                    det = getattr(tracker_holder, "last_detection", None)
                    frame = getattr(tracker_holder, "last_frame", None)
                    det_ts = (det or {}).get("timestamp", 0)

                    # 1. Harvest positive frame (high-confidence ball with sane ball-sized box)
                    if det and frame and (now - det_ts < 1.2) and det.get("detected"):
                        if float(det.get("confidence", 0)) >= 0.50 and (now - _auto_state["last_harvest_pos"] >= 3.0):
                            fw = max(1, det.get("frame_width", 1280))
                            fh = max(1, det.get("frame_height", 720))
                            box = det.get("box") or [det["x"] - 15, det["y"] - 15, det["x"] + 15, det["y"] + 15]
                            x1, y1, x2, y2 = box
                            cx = max(0.001, min(0.999, ((x1 + x2) / 2.0) / fw))
                            cy = max(0.001, min(0.999, ((y1 + y2) / 2.0) / fh))
                            w = max(0.002, min(0.999, abs(x2 - x1) / fw))
                            h = max(0.002, min(0.999, abs(y2 - y1) / fh))
                            # Reject oversized false positives (people/hands/stumps)
                            if w <= 0.12 and h <= 0.15:
                                name = f"auto_{int(now * 1000)}"
                                (IMAGES_DIR / f"{name}.jpg").write_bytes(frame)
                                (LABELS_DIR / f"{name}.txt").write_text(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n", encoding="utf-8")
                                _mark_needs_review([f"{name}.jpg"])
                                _auto_state["last_harvest_pos"] = now
                                _auto_state["harvested_session"] += 1
                                _auto_state["total_harvested"] += 1

                    # 2. Harvest negative frame (pitch/field with no ball present)
                    elif frame and (not det or not det.get("detected") or (now - det_ts >= 1.2)):
                        if now - _auto_state["last_harvest_neg"] >= 20.0:
                            name = f"auto_neg_{int(now * 1000)}"
                            (IMAGES_DIR / f"{name}.jpg").write_bytes(frame)
                            (LABELS_DIR / f"{name}.txt").write_text("", encoding="utf-8")
                            _auto_state["last_harvest_neg"] = now
                            _auto_state["harvested_session"] += 1
                            _auto_state["total_harvested"] += 1

                # 3. Check transition: Camera stopped after harvesting samples
                if _auto_state["was_camera_running"] and not cam_running:
                    if _auto_state["harvested_session"] >= 6 and not _auto_state["is_training"] and _state["status"] != "running":
                        _log(f"⚡ Camera session ended: {_auto_state['harvested_session']} new frames collected. Triggering auto fine-tune & deploy...")
                        _auto_state["harvested_session"] = 0
                        _start_pipeline_worker(epochs=20, batch=8, auto_deploy=True, camera_control=camera_control)

                _auto_state["was_camera_running"] = cam_running
            except Exception:
                pass

    if tracker_holder is not None and not _harvester_started:
        _harvester_started = True
        threading.Thread(target=_harvester_loop, daemon=True, name="auto-harvester").start()

    # ── Pipeline Worker (Used by both manual and auto training) ────────────────
    def _start_pipeline_worker(epochs=30, batch=8, auto_deploy=False, camera_control=None, device="auto"):
        global _proc
        _auto_state["is_training"] = True
        _state.update({
            "status": "running", "phase": "building dataset",
            "progress": 0, "log": [], "metrics": {}, "best_model": None
        })

        def _worker():
            global _proc
            try:
                python = sys.executable
                all_imgs = list(IMAGES_DIR.glob("*.jpg"))
                labeled = [f for f in all_imgs
                           if (LABELS_DIR / (f.stem + ".txt")).exists()
                           and (LABELS_DIR / (f.stem + ".txt")).read_text(encoding="utf-8").strip()]

                _log("=" * 55)
                _log(f"🔄 Training Pipeline: {len(all_imgs)} cumulative frames ({len(labeled)} labeled with ball)")
                _log("Building dataset splits (train / val)...")
                _state["phase"] = "building dataset"
                _state["progress"] = 5

                # Step A: build dataset (excludes unapproved auto-labels in needs_review.json)
                r = subprocess.run(
                    [python, str(ROOT / "tools/train/3_build_dataset.py"),
                     "--frames", str(IMAGES_DIR),
                     "--labels", str(LABELS_DIR),
                     "--out", str(DATASET_DIR),
                     "--val-split", "0.15",
                     "--exclude-file", str(REVIEW_FILE)],
                    capture_output=True, text=True, encoding="utf-8", cwd=str(ROOT)
                )
                _log(r.stdout, r.stderr)
                if r.returncode != 0:
                    _state["status"] = "error"
                    _state["phase"] = "dataset failed"
                    _log("❌ Dataset build failed")
                    return

                # Step B: fine-tune YOLO model
                _state["phase"] = "fine-tuning YOLO"
                _state["progress"] = 10
                base_model = ROOT / "models" / "best.pt"
                eff_batch = min(batch, 4) if len(all_imgs) < 40 else batch
                eff_freeze = 0 if len(all_imgs) < 35 else 4
                eff_imgsz = "416" if (len(all_imgs) > 200 and str(device or "auto").lower() in ("auto", "cpu", "xpu:0")) else "640"
                _log(f"Fine-tuning YOLO weights ({epochs} epochs, batch {eff_batch}, imgsz={eff_imgsz}, freeze={eff_freeze}, starting from {base_model.name})...")
                _log("-" * 55)

                run_name = f"cricket_train_{int(time.time())}"
                _proc = subprocess.Popen(
                    [python, str(ROOT / "tools/train/4_train.py"),
                     "--data", str(DATASET_DIR / "data.yaml"),
                     "--model", str(base_model),
                     "--epochs", str(epochs),
                     "--batch", str(eff_batch),
                     "--imgsz", eff_imgsz,
                     "--device", str(device or "auto"),
                     "--name", run_name,
                     "--lr0", "0.002",
                     "--freeze", str(eff_freeze),
                     "--patience", "15"],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", cwd=str(ROOT)
                )

                for line in _proc.stdout:
                    line = line.rstrip()
                    _log(line)
                    if "Epoch" in line:
                        try:
                            parts = line.split("Epoch")[-1].strip().split("/")
                            cur = int(parts[0].strip())
                            tot = int(parts[1].split()[0])
                            _state["progress"] = 10 + int(cur / tot * 80)
                        except Exception:
                            pass
                    if "mAP50" in line and "all" in line:
                        try:
                            nums = [x for x in line.split() if _is_float(x)]
                            if len(nums) >= 2:
                                _state["metrics"]["mAP50"] = float(nums[-2])
                                _state["metrics"]["mAP50_95"] = float(nums[-1])
                                _auto_state["last_mAP50"] = float(nums[-2])
                        except Exception:
                            pass

                _proc.wait()
                best = ROOT / "runs" / "detect" / run_name / "weights" / "best.pt"

                # Read accurate mAP50 / mAP50-95 from Ultralytics results.csv
                results_csv = ROOT / "runs" / "detect" / run_name / "results.csv"
                if results_csv.exists():
                    try:
                        import csv as _csv
                        with results_csv.open("r", encoding="utf-8") as cf:
                            rows = list(_csv.DictReader(cf))
                        best_m50, best_m95 = -1.0, None
                        for row in rows:
                            clean = {k.strip(): v.strip() for k, v in row.items() if k}
                            m50 = float(clean.get("metrics/mAP50(B)", -1))
                            m95 = float(clean.get("metrics/mAP50-95(B)", -1))
                            if m50 >= best_m50:
                                best_m50 = m50
                                best_m95 = m95
                        if best_m50 >= 0:
                            _state["metrics"]["mAP50"] = round(best_m50, 4)
                            _state["metrics"]["mAP50_95"] = round(best_m95, 4) if best_m95 >= 0 else None
                            _auto_state["last_mAP50"] = round(best_m50, 4)
                    except Exception:
                        pass

                if _proc.returncode == 0 and best.exists():
                    _state["status"] = "done"
                    _state["progress"] = 95
                    _state["phase"] = "training complete"
                    _state["best_model"] = str(best)
                    _log("-" * 55)
                    _log("✅ Model training complete!")
                    m = _state["metrics"]
                    if m:
                        _log(f"   Validation mAP50 = {m.get('mAP50', '?')}   mAP50-95 = {m.get('mAP50_95', '?')}")

                    if auto_deploy:
                        _log("🔍 Validating newly trained model against active models/best.pt...")
                        _state["phase"] = "validating"
                        ok_val, val_report, val_reason = _validate_candidate_model(best, _state.get("metrics", {}))
                        _state["validation"] = val_report
                        _log(f"   Validation result: {val_reason}")
                        if not ok_val:
                            _state["phase"] = "deploy blocked (model protected)"
                            _log("🛡️ Existing models/best.pt preserved; candidate not auto-deployed.")
                        else:
                            _log("🚀 Auto-deploying validated weights to models/best.pt...")
                            _state["phase"] = "deploying"
                            dep = subprocess.run(
                                [python, str(ROOT / "tools/train/5_export_and_deploy.py"),
                                 "--model", str(best)],
                                capture_output=True, text=True, encoding="utf-8", cwd=str(ROOT)
                            )
                            _log(dep.stdout, dep.stderr)
                            if dep.returncode == 0:
                                _state["phase"] = "deployed"
                                _state["progress"] = 100
                                _notify_tracker(camera_control, loop_getter)
                                _record_model_history(best, _state.get("metrics", {}))
                                _prune_training_artifacts(keep_runs=0)
                                _log("🎉 New model deployed and hot-reloaded into live camera feed!")
                            else:
                                _state["phase"] = "deploy failed"
                                _log("⚠️ Model deploy failed, but trained weights are saved in runs/")
                    else:
                        _prune_training_artifacts()
                        _log("Click 'Deploy Model' to activate it.")
                else:
                    _prune_training_artifacts()
                    _state["status"] = "error"
                    _state["phase"] = "training failed"
                    _log("❌ Training process did not produce best.pt")

            except Exception as exc:
                _log(f"❌ Training exception: {exc}")
                _state["status"] = "error"
                _state["phase"] = "failed"
            finally:
                _auto_state["is_training"] = False
                _auto_state["last_train_time"] = time.time()

        threading.Thread(target=_worker, daemon=True, name="model-train-pipeline").start()

    # ── capture ───────────────────────────────────────────────────────────────
    @router.post("/capture")
    async def capture(request: Request, _=auth_dep):
        body = _capture_bytes(await request.body(), frame_getter)
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        name = f"frame_{int(time.time() * 1000)}.jpg"
        (IMAGES_DIR / name).write_bytes(body)
        return {"name": name}

    # ── list frames ───────────────────────────────────────────────────────────
    @router.get("/frames")
    def list_frames(_=auth_dep):
        review_set = _load_review_set()
        frames = []
        for img in sorted(IMAGES_DIR.iterdir()):
            if img.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
                continue
            lbl = LABELS_DIR / (img.stem + ".txt")
            has_lbl = lbl.exists()
            has_ball = has_lbl and bool(lbl.read_text(encoding="utf-8").strip())
            no_ball = has_lbl and not lbl.read_text(encoding="utf-8").strip()
            frames.append({
                "name": img.name,
                "labeled": has_ball,
                "no_ball": no_ball,
                "pending": not has_lbl,
                "needs_review": has_lbl and (img.name in review_set),
            })
        total = len(frames)
        labeled = sum(1 for f in frames if f["labeled"])
        no_ball = sum(1 for f in frames if f["no_ball"])
        needs_review = sum(1 for f in frames if f["needs_review"])
        return {"frames": frames, "total": total,
                "labeled": labeled, "no_ball": no_ball,
                "pending": total - labeled - no_ball,
                "needs_review": needs_review}

    # ── serve image ───────────────────────────────────────────────────────────
    @router.get("/frames/{name}/image")
    def frame_image(name: str, _=auth_dep):
        p = IMAGES_DIR / Path(name).name
        if not p.exists():
            raise HTTPException(404, "Frame not found")
        return FileResponse(str(p), media_type="image/jpeg")

    # ── get label ─────────────────────────────────────────────────────────────
    @router.get("/frames/{name}/label")
    def get_label(name: str, _=auth_dep):
        lbl = LABELS_DIR / (Path(name).stem + ".txt")
        if not lbl.exists():
            return {"boxes": None}
        text = lbl.read_text(encoding="utf-8").strip()
        if not text:
            return {"boxes": []}
        boxes = []
        for line in text.splitlines():
            p = line.split()
            if len(p) == 5:
                boxes.append({"cls": int(p[0]),
                              "cx": float(p[1]), "cy": float(p[2]),
                              "w": float(p[3]), "h": float(p[4])})
        return {"boxes": boxes}

    # ── save label ────────────────────────────────────────────────────────────
    @router.post("/frames/{name}/label")
    async def save_label(name: str, request: Request, _=auth_dep):
        body = await request.json()
        boxes = body.get("boxes", [])
        lbl = LABELS_DIR / (Path(name).stem + ".txt")
        if boxes:
            lines = [f"0 {b['cx']:.6f} {b['cy']:.6f} {b['w']:.6f} {b['h']:.6f}"
                     for b in boxes]
            lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
        else:
            lbl.write_text("", encoding="utf-8")
        _mark_approved([Path(name).name])
        return {"saved": True}

    @router.post("/frames/approve-all")
    def approve_all_frames(_=auth_dep):
        s = _load_review_set()
        cnt = len(s)
        _save_review_set(set())
        _log(f"✅ Approved {cnt} auto-labeled frame(s) for training")
        return {"approved": cnt}

    @router.post("/frames/{name}/approve")
    def approve_frame(name: str, _=auth_dep):
        fname = Path(name).name
        lbl = LABELS_DIR / (Path(fname).stem + ".txt")
        if not lbl.exists() and fname in _rejected_cache:
            lbl.write_text(_rejected_cache.pop(fname), encoding="utf-8")
        _mark_approved([fname])
        _auto_label_skipped.discard(fname)
        return {"approved": True, "name": fname}

    @router.post("/frames/{name}/reject")
    def reject_frame(name: str, _=auth_dep):
        """Reject a label: cache it for undo, remove its .txt label and review flag."""
        fname = Path(name).name
        lbl = LABELS_DIR / (Path(fname).stem + ".txt")
        if lbl.exists():
            _rejected_cache[fname] = lbl.read_text(encoding="utf-8")
            lbl.unlink(missing_ok=True)
        _mark_approved([fname])
        _auto_label_skipped.add(fname)
        return {"rejected": True, "name": fname}

    # ── delete frame ──────────────────────────────────────────────────────────
    @router.delete("/frames/{name}")
    def delete_frame(name: str, _=auth_dep):
        stem = Path(name).stem
        (IMAGES_DIR / Path(name).name).unlink(missing_ok=True)
        (LABELS_DIR / (stem + ".txt")).unlink(missing_ok=True)
        _mark_approved([Path(name).name])
        return {"deleted": True}

    # ── training status ───────────────────────────────────────────────────────
    @router.get("/status")
    def status(_=auth_dep):
        st = dict(_state)
        # Check disk for latest trained run so UI always knows about ready models
        runs_dir = ROOT / "runs" / "detect"
        if runs_dir.exists():
            candidates = sorted(
                runs_dir.glob("*/weights/best.pt"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if candidates:
                latest_best = candidates[0]
                run_dir = latest_best.parent.parent
                st["latest_run"] = run_dir.name
                st["latest_run_time"] = latest_best.stat().st_mtime
                st["has_trained_model"] = True
                if not st.get("best_model"):
                    st["best_model"] = str(latest_best)
                # Check for results.csv or metrics if not set
                if not st.get("metrics") or not st["metrics"].get("mAP50"):
                    res_csv = run_dir / "results.csv"
                    if res_csv.exists():
                        try:
                            import csv as _csv
                            with res_csv.open("r", encoding="utf-8") as cf:
                                rows = list(_csv.DictReader(cf))
                            for row in rows:
                                clean = {k.strip(): v.strip() for k, v in row.items() if k}
                                m50 = float(clean.get("metrics/mAP50(B)", -1))
                                m95 = float(clean.get("metrics/mAP50-95(B)", -1))
                                if m50 >= 0:
                                    st.setdefault("metrics", {})["mAP50"] = round(m50, 4)
                                    if m95 >= 0:
                                        st["metrics"]["mAP50_95"] = round(m95, 4)
                        except Exception:
                            pass
        return st

    # ── start manual training ─────────────────────────────────────────────────
    @router.post("/run")
    async def run_training(request: Request, _=auth_dep):
        if _state["status"] == "running" or _auto_state["is_training"]:
            raise HTTPException(409, "Training is already running")

        body = await request.json() if request.headers.get("content-type", "").startswith("application/json") else {}
        epochs = int(body.get("epochs", 30))
        batch = int(body.get("batch", 8))
        device = str(body.get("device", "auto") or "auto")

        all_imgs = list(IMAGES_DIR.glob("*.jpg"))
        labeled = [f for f in all_imgs
                   if (LABELS_DIR / (f.stem + ".txt")).exists()
                   and (LABELS_DIR / (f.stem + ".txt")).read_text(encoding="utf-8").strip()]
        if len(labeled) < 5:
            raise HTTPException(400,
                f"Need at least 5 frames with ball labels (have {len(labeled)}). "
                "Capture and label more frames first, or use camera to auto-harvest.")

        _start_pipeline_worker(epochs=epochs, batch=batch, auto_deploy=False, camera_control=camera_control, device=device)
        return {"started": True, "epochs": epochs, "batch": batch, "device": device}

    # ── stop training ─────────────────────────────────────────────────────────
    @router.post("/stop")
    def stop_training(_=auth_dep):
        global _proc
        if _proc and _proc.poll() is None:
            _proc.terminate()
            _state["status"] = "idle"
            _state["phase"] = "stopped"
            _auto_state["is_training"] = False
            _log("⏹ Training stopped by user")
        return {"stopped": True}

    # ── deploy model ──────────────────────────────────────────────────────────
    @router.post("/deploy")
    def deploy(force: bool = False, _=auth_dep):
        best = _state.get("best_model")
        if not best or not Path(best).exists():
            # Fallback: find the newest trained best.pt on disk (survives app restarts)
            runs_dir = ROOT / "runs" / "detect"
            candidates = sorted(
                runs_dir.glob("*/weights/best.pt"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            ) if runs_dir.exists() else []
            if candidates:
                best = str(candidates[0])
                _state["best_model"] = best
        if not best or not Path(best).exists():
            raise HTTPException(400, "No trained model ready. Run training first.")

        ok_val, val_report, val_reason = _validate_candidate_model(Path(best), _state.get("metrics", {}))
        _state["validation"] = val_report
        _log(f"Validation check: {val_reason}")
        if not ok_val and not force:
            raise HTTPException(409, f"Model protection blocked deploy: {val_reason}. Pass force=true to override.")

        _log("Deploying trained model to models/best.pt...")
        r = subprocess.run(
            [sys.executable, str(ROOT / "tools/train/5_export_and_deploy.py"),
             "--model", best],
            capture_output=True, text=True, encoding="utf-8", cwd=str(ROOT)
        )
        _log(r.stdout, r.stderr)
        if r.returncode != 0:
            raise HTTPException(500, f"Deploy failed: {r.stderr or r.stdout}")
        _state["phase"] = "deployed"

        _notify_tracker(camera_control, loop_getter)
        _record_model_history(best, _state.get("metrics", {}))
        return {
            "deployed": True,
            "hot_reloaded": True,
            "model": best,
            "validation": val_report,
            "validation_reason": val_reason,
            "log": (r.stdout or "") + ("\n" + r.stderr if r.stderr else "")
        }

    @router.post("/reload-model")
    def reload_model(_=auth_dep):
        """Hot-reload the active AI model into the live ball tracker."""
        _notify_tracker(camera_control, loop_getter)
        return {"ok": True, "reloaded": True, "model": str(ROOT / "models" / "best.pt")}

    # ── Continuous Auto-Training Endpoints ─────────────────────────────────────
    @router.get("/auto/status")
    def auto_status(_=auth_dep):
        all_imgs = list(IMAGES_DIR.glob("*.jpg"))
        labeled = [f for f in all_imgs
                   if (LABELS_DIR / (f.stem + ".txt")).exists()
                   and (LABELS_DIR / (f.stem + ".txt")).read_text(encoding="utf-8").strip()]
        return {
            "auto_train_enabled": _auto_state["enabled"],
            "harvested_session": _auto_state["harvested_session"],
            "total_harvested": _auto_state["total_harvested"],
            "total_frames": len(all_imgs),
            "labeled_frames": len(labeled),
            "is_training": _auto_state["is_training"] or (_state["status"] == "running"),
            "training_phase": _state.get("phase", ""),
            "training_progress": _state.get("progress", 0),
            "last_mAP50": _auto_state.get("last_mAP50"),
            "active_model": str(ROOT / "models" / "best.pt"),
        }

    @router.post("/auto/toggle")
    async def auto_toggle(request: Request, _=auth_dep):
        body = await request.json() if request.headers.get("content-type", "").startswith("application/json") else {}
        val = body.get("enabled")
        if val is None:
            _auto_state["enabled"] = not _auto_state["enabled"]
        else:
            _auto_state["enabled"] = bool(val)
        if store:
            try:
                store.set("settings/auto_train_enabled", _auto_state["enabled"])
            except Exception:
                pass
        _log(f"Continuous learning mode {'ENABLED' if _auto_state['enabled'] else 'DISABLED'}")
        return {"auto_train_enabled": _auto_state["enabled"]}

    @router.post("/auto/train-now")
    def auto_train_now(_=auth_dep):
        if _auto_state["is_training"] or _state["status"] == "running":
            raise HTTPException(409, "Training is already in progress")
        all_imgs = list(IMAGES_DIR.glob("*.jpg"))
        labeled = [f for f in all_imgs
                   if (LABELS_DIR / (f.stem + ".txt")).exists()
                   and (LABELS_DIR / (f.stem + ".txt")).read_text(encoding="utf-8").strip()]
        if len(labeled) < 5:
            raise HTTPException(400, f"Need at least 5 frames with ball labels (have {len(labeled)}). Start camera to auto-harvest frames.")
        _start_pipeline_worker(epochs=20, batch=8, auto_deploy=True, camera_control=camera_control)
        return {"started": True, "message": "Continuous auto-training started in background"}

    # ── Model History & Rollback ──────────────────────────────────────────────
    @router.get("/models/history")
    def model_history(_=auth_dep):
        history_file = MODELS_DIR / "model_history.json"
        history = []
        if history_file.exists():
            try:
                history = json.loads(history_file.read_text(encoding="utf-8"))
            except Exception:
                history = []
        backups = []
        if BACKUP_DIR.exists():
            for d in sorted(BACKUP_DIR.iterdir(), reverse=True):
                if d.is_dir() and (d / "best.pt").exists():
                    backups.append({"stamp": d.name, "path": str(d / "best.pt")})
        return {"history": history, "backups": backups, "active": str(ROOT / "models" / "best.pt")}

    @router.post("/models/rollback")
    async def rollback(request: Request, _=auth_dep):
        body = await request.json()
        stamp = body.get("stamp")
        if not stamp:
            raise HTTPException(400, "Missing backup stamp")
        backup_dir = BACKUP_DIR / stamp
        src_pt = backup_dir / "best.pt"
        if not src_pt.exists():
            raise HTTPException(404, f"Backup not found: {stamp}")
        dst_pt = ROOT / "models" / "best.pt"
        shutil.copy2(src_pt, dst_pt)
        src_ov = backup_dir / "best_openvino_model"
        dst_ov = ROOT / "models" / "best_openvino_model"
        if src_ov.exists():
            if dst_ov.exists():
                shutil.rmtree(dst_ov)
            shutil.copytree(src_ov, dst_ov)
        _notify_tracker(camera_control, loop_getter)
        _log(f"⏪ Rolled back model to backup {stamp} and hot-reloaded into AI tracker!")
        return {"rolled_back": True, "stamp": stamp}

    @router.delete("/models/backup/{stamp}")
    def delete_model_backup(stamp: str, _=auth_dep):
        if "/" in stamp or "\\" in stamp or ".." in stamp:
            raise HTTPException(400, "Invalid backup stamp")
        backup_dir = (BACKUP_DIR / stamp).resolve()
        if backup_dir.parent != BACKUP_DIR.resolve() or not backup_dir.is_dir():
            raise HTTPException(404, f"Backup not found: {stamp}")
        shutil.rmtree(backup_dir)
        _log(f"🗑️ Deleted model backup {stamp}")
        return {"deleted": True, "stamp": stamp}

    @router.delete("/models/backups")
    def delete_all_model_backups(_=auth_dep):
        removed = 0
        if BACKUP_DIR.exists():
            for d in list(BACKUP_DIR.iterdir()):
                if d.is_dir():
                    shutil.rmtree(d, ignore_errors=True)
                    removed += 1
        _log(f"🗑️ Deleted {removed} old model backup(s)")
        return {"deleted": True, "count": removed}

    @router.delete("/frames-auto")
    def delete_auto_frames(_=auth_dep):
        removed = 0
        for img in list(IMAGES_DIR.glob("auto_*.jpg")):
            img.unlink(missing_ok=True)
            (LABELS_DIR / f"{img.stem}.txt").unlink(missing_ok=True)
            removed += 1
        _auto_state["harvested_session"] = 0
        _log(f"🗑️ Deleted {removed} auto-harvested frame(s)")
        return {"deleted": True, "count": removed}

    @router.delete("/frames-all")
    def delete_all_frames(_=auth_dep):
        removed = 0
        for img in list(IMAGES_DIR.iterdir()):
            if img.is_file():
                img.unlink(missing_ok=True)
                removed += 1
        for lbl in list(LABELS_DIR.glob("*.txt")):
            lbl.unlink(missing_ok=True)
        _save_review_set(set())
        _auto_label_skipped.clear()
        _auto_state["harvested_session"] = 0
        _log(f"🗑️ Cleared all {removed} training frame(s)")
        return {"deleted": True, "count": removed}

    @router.post("/models/upload")
    async def upload_model(request: Request, filename: str = "best.pt", _=auth_dep):
        """Upload a ready-made YOLOv8 .pt model, backup current model, and hot-reload."""
        if not filename.lower().endswith(".pt"):
            raise HTTPException(400, "Please upload a valid YOLO .pt model file.")
        body = await request.body()
        if len(body) < 100_000:
            raise HTTPException(400, "Uploaded file is too small to be a valid YOLO .pt model.")
        if len(body) > 500 * 1024 * 1024:
            raise HTTPException(413, "Model file exceeds 500 MB limit.")

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        for stale_tmp in list(MODELS_DIR.glob("upload_*.pt.tmp")) + list(MODELS_DIR.glob("upload_*.tmp.pt")):
            try:
                stale_tmp.unlink()
            except Exception:
                pass

        tmp_pt = MODELS_DIR / f"upload_{int(time.time() * 1000)}.tmp.pt"
        tmp_pt.write_bytes(body)
        try:
            _validate_yolo_checkpoint(tmp_pt)
        except Exception as exc:
            try:
                tmp_pt.unlink()
            except Exception:
                pass
            raise HTTPException(
                400,
                f"Uploaded .pt model is not a compatible Ultralytics YOLO checkpoint ({exc}). "
                "Export your model as a YOLOv8/YOLO11 .pt checkpoint (RF-DETR/raw state_dicts cannot run here)."
            )

        dst_pt = MODELS_DIR / "best.pt"
        if dst_pt.exists():
            stamp = time.strftime("%Y%m%d_%H%M%S")
            bdir = BACKUP_DIR / stamp
            bdir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst_pt, bdir / "best.pt")

        shutil.move(str(tmp_pt), str(dst_pt))
        _prune_training_artifacts()

        _notify_tracker(camera_control, loop_getter)
        _record_model_history(f"uploaded:{Path(filename).name}", {})
        _log(f"⬆️ Uploaded & activated custom model ({Path(filename).name}, {len(body) // (1024 * 1024)} MB)")
        return {"uploaded": True, "filename": Path(filename).name, "bytes": len(body)}

    @router.post("/frames/upload")
    async def upload_frame(request: Request, filename: str = "upload.jpg", _=auth_dep):
        """Upload an image file directly into training_frames/images for batch labeling."""
        body = await request.body()
        if len(body) < 512:
            raise HTTPException(400, "Uploaded image is empty or invalid.")
        if len(body) > 25 * 1024 * 1024:
            raise HTTPException(413, "Image exceeds 25 MB limit.")
        ext = Path(filename).suffix.lower()
        if ext not in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
            ext = ".jpg"
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        name = f"frame_{int(time.time() * 1000)}_{abs(hash(filename)) % 10000}{ext}"
        (IMAGES_DIR / name).write_bytes(body)
        return {"name": name}

    @router.post("/auto-label")
    def auto_label_frames(body: dict | None = None, _=auth_dep):
        """Auto-label up to 30 pending frames (or a single frame) with low CPU/RAM."""
        import gc
        target_name = body.get("frame") if isinstance(body, dict) else None
        limit = max(1, min(50, int((body or {}).get("limit", 30)))) if isinstance(body, dict) else 30

        model_path = MODELS_DIR / "best.pt"
        if not model_path.exists():
            raise HTTPException(404, "models/best.pt not found")

        remaining = 0
        if target_name:
            if "/" in target_name or "\\" in target_name or ".." in target_name:
                raise HTTPException(400, "Invalid frame name")
            p = IMAGES_DIR / target_name
            if not p.exists():
                raise HTTPException(404, "Frame not found")
            targets = [p]
        else:
            all_pending = [
                p for p in sorted(IMAGES_DIR.iterdir())
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp")
                and not (LABELS_DIR / f"{p.stem}.txt").exists()
                and p.name not in _auto_label_skipped
            ]
            if not all_pending and _auto_label_skipped:
                _auto_label_skipped.clear()
                all_pending = [
                    p for p in sorted(IMAGES_DIR.iterdir())
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp")
                    and not (LABELS_DIR / f"{p.stem}.txt").exists()
                ]
            targets = all_pending[:limit]
            remaining = max(0, len(all_pending) - len(targets))

        if not targets:
            return {"checked": 0, "labeled": 0, "skipped": 0, "remaining": 0}

        from ultralytics import YOLO
        model = YOLO(str(model_path))
        labeled_count = 0
        skipped_count = 0
        first_box = None

        for img_path in targets:
            # imgsz=416 uses ~2.3x less CPU/RAM than 640; conf=0.22 + review queue catches more balls
            res = model.predict(str(img_path), imgsz=416, conf=0.22, verbose=False, device="cpu")
            best_box = None
            best_conf = 0.0
            if res and len(res) > 0:
                ih, iw = res[0].orig_shape[:2]
                for b in res[0].boxes:
                    conf = float(b.conf[0])
                    x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
                    bw, bh = abs(x2 - x1) / max(1, iw), abs(y2 - y1) / max(1, ih)
                    if bw <= 0 or bh <= 0:
                        continue
                    ratio = (bw * iw) / max(1e-6, (bh * ih))
                    if bw <= 0.45 and bh <= 0.45 and 0.35 <= ratio <= 2.8 and conf > best_conf:
                        best_conf = conf
                        best_box = (
                            max(0.001, min(0.999, ((x1 + x2) / 2.0) / iw)),
                            max(0.001, min(0.999, ((y1 + y2) / 2.0) / ih)),
                            max(0.002, min(0.999, bw)),
                            max(0.002, min(0.999, bh)),
                        )
            if best_box is not None:
                cx, cy, w, h = best_box
                (LABELS_DIR / f"{img_path.stem}.txt").write_text(
                    f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n", encoding="utf-8"
                )
                _mark_needs_review([img_path.name])
                labeled_count += 1
                if first_box is None:
                    first_box = {"cx": cx, "cy": cy, "w": w, "h": h}
            else:
                if not target_name:
                    _auto_label_skipped.add(img_path.name)
                skipped_count += 1

        del model
        gc.collect()
        _log(f"🤖 Auto-labeled {labeled_count}/{len(targets)} frame(s) ({remaining} pending left)")
        return {"checked": len(targets), "labeled": labeled_count, "skipped": skipped_count, "remaining": remaining, "box": first_box}

    def _extract_and_autolabel_video(
        video_path: str,
        prefix: str,
        max_frames: int = 40,
        include_negatives: bool = True,
        start_seconds: float = 0.0,
    ) -> dict:
        import cv2
        from ai import ball_tracker as bt

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise HTTPException(400, "Could not decode video source.")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        start_offset_frames = 0

        if start_seconds > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, start_seconds * 1000.0)
            if fps > 0:
                start_offset_frames = int(start_seconds * fps)

        remaining_frames = max(0, total - start_offset_frames) if total > 0 else 0
        step = max(1, remaining_frames // max_frames) if remaining_frames > max_frames else 1

        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        extracted = []
        try:
            idx = 0
            while len(extracted) < max_frames:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if idx % step == 0:
                    name = f"{prefix}_{int(time.time() * 1000)}_{len(extracted):03d}.jpg"
                    out_p = IMAGES_DIR / name
                    okj, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                    if okj:
                        out_p.write_bytes(jpg.tobytes())
                        extracted.append(out_p)
                idx += 1
        finally:
            cap.release()

        labeled_count = 0
        red_count = 0
        white_count = 0
        neg_count = 0
        model_path = MODELS_DIR / "best.pt"
        if extracted and model_path.exists():
            det = bt.Detector()
            if det.load(str(model_path)):
                for img_path in extracted:
                    frame = cv2.imread(str(img_path))
                    if frame is None:
                        continue
                    ih, iw = frame.shape[:2]
                    dets = det.detect(frame)
                    ball = bt.select_best_ball(dets, iw, ih, frame=frame)
                    if ball is not None and ball.get("confidence", 0.0) >= 0.28:
                        x1, y1, x2, y2 = ball["box"]
                        bw = max(0.002, min(0.999, abs(x2 - x1) / max(1, iw)))
                        bh = max(0.002, min(0.999, abs(y2 - y1) / max(1, ih)))
                        cx = max(0.001, min(0.999, ((x1 + x2) / 2.0) / max(1, iw)))
                        cy = max(0.001, min(0.999, ((y1 + y2) / 2.0) / max(1, ih)))
                        (LABELS_DIR / f"{img_path.stem}.txt").write_text(
                            f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8"
                        )
                        _mark_needs_review([img_path.name])
                        labeled_count += 1
                        if ball.get("ball_color") == "red":
                            red_count += 1
                        elif ball.get("ball_color") == "white":
                            white_count += 1
                    elif include_negatives and not dets and neg_count < max(2, len(extracted) // 4):
                        # Save clean negative frames (zero raw detections) for review
                        (LABELS_DIR / f"{img_path.stem}.txt").write_text("", encoding="utf-8")
                        _mark_needs_review([img_path.name])
                        neg_count += 1
        return {
            "extracted": len(extracted),
            "labeled": labeled_count,
            "red": red_count,
            "white": white_count,
            "negatives": neg_count,
            "pending": max(0, len(extracted) - labeled_count - neg_count),
        }

    @router.post("/youtube/check")
    async def check_youtube_training(request: Request, _=auth_dep):
        body = await request.json() if request.headers.get("content-type", "").startswith("application/json") else {}
        info = inspect_youtube_video(body.get("url", ""))
        if not info.get("ok"):
            raise HTTPException(422 if not info.get("missing_dependency") else 501, info.get("error", "YouTube URL inaccessible"))
        return {"ok": True, "title": info["title"], "duration": info["duration"], "url": info["webpage_url"]}

    @router.post("/youtube/import")
    async def import_youtube_frames(request: Request, _=auth_dep):
        """Download permitted YouTube clip (fast-forwarded by start_seconds, default 10 min), extract frames, and auto-label."""
        import tempfile
        body = await request.json() if request.headers.get("content-type", "").startswith("application/json") else {}
        url = str(body.get("url") or "").strip()
        max_frames = max(5, min(120, int(body.get("max_frames", 40))))
        include_negatives = bool(body.get("include_negatives", True))
        # Default 600s (10 minutes) fast-forward; pass start_seconds=0 in payload to start from beginning
        start_seconds = max(0, int(body.get("start_seconds", 600)))

        info = inspect_youtube_video(url)
        if not info.get("ok"):
            raise HTTPException(422 if not info.get("missing_dependency") else 501, info.get("error", "YouTube URL inaccessible"))
        duration = info.get("duration", 0)
        if duration > 14400:
            raise HTTPException(400, "Please choose a YouTube video under 4 hours for training extraction.")
        if duration > 0 and start_seconds >= duration:
            raise HTTPException(400, f"Video duration ({duration}s) is shorter than the {start_seconds}s fast-forward offset.")

        import yt_dlp
        from yt_dlp.utils import download_range_func

        tmp_dir = tempfile.mkdtemp(prefix="yt_train_")
        out_tpl = str(Path(tmp_dir) / "clip.%(ext)s")
        try:
            end_seconds = duration if duration > 0 else (start_seconds + 1200)
            dl_opts = {
                **_yt_dlp_base_opts(),
                "format": "bestvideo[height<=1080][ext=mp4]/bestvideo[height<=1080]/best[height<=1080]/bestvideo/best",
                "outtmpl": out_tpl,
                "max_filesize": 400 * 1024 * 1024,
            }
            # Download only from start_seconds onward (falls back to full download + OpenCV seek if ffmpeg isn't installed)
            if start_seconds > 0 and shutil.which("ffmpeg"):
                dl_opts["download_ranges"] = download_range_func(None, [(start_seconds, end_seconds)])
                dl_opts["force_keyframes_at_cuts"] = True
                seek_in_cv2 = 0.0
            else:
                seek_in_cv2 = float(start_seconds)

            with yt_dlp.YoutubeDL(dl_opts) as ydl:
                ydl.download([info["webpage_url"]])
            downloaded = next((p for p in Path(tmp_dir).iterdir() if p.is_file()), None)
            if not downloaded:
                raise HTTPException(502, "YouTube clip download produced no file.")
            stats = _extract_and_autolabel_video(
                str(downloaded),
                "yt",
                max_frames=max_frames,
                include_negatives=include_negatives,
                start_seconds=seek_in_cv2,
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(422, f"Unable to process YouTube video: {exc}")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        _log(
            f"📺 Imported YouTube '{info['title']}' (from {start_seconds // 60}m{start_seconds % 60:02d}s): "
            f"{stats['extracted']} frames, {stats['labeled']} ball labels (red={stats['red']}, white={stats['white']}), "
            f"{stats['negatives']} negative samples queued for review"
        )
        return {"ok": True, "title": info["title"], "start_seconds": start_seconds, **stats}

    @router.post("/video/import")
    async def import_video_frames(
        request: Request,
        filename: str = "clip.mp4",
        max_frames: int = 40,
        start_seconds: int = 0,
        _=auth_dep,
    ):
        """Extract evenly-spaced frames from a cricket video (optionally fast-forwarded) and auto-label them."""
        import tempfile
        body = await request.body()
        if len(body) < 10_000:
            raise HTTPException(400, "Uploaded video is empty or invalid.")
        if len(body) > 400 * 1024 * 1024:
            raise HTTPException(413, "Video exceeds 400 MB limit.")

        max_frames = max(5, min(120, int(max_frames)))
        start_seconds = max(0, int(start_seconds))
        ext = Path(filename).suffix.lower() or ".mp4"
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=ext)
        os.close(tmp_fd)
        try:
            Path(tmp_path).write_bytes(body)
            stats = _extract_and_autolabel_video(
                tmp_path,
                "vid",
                max_frames=max_frames,
                include_negatives=False,
                start_seconds=float(start_seconds),
            )
        finally:
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except Exception:
                pass

        _log(f"🎬 Imported video ({Path(filename).name}, from {start_seconds}s): extracted {stats['extracted']} frames, auto-labeled {stats['labeled']}")
        return {"extracted": stats["extracted"], "labeled": stats["labeled"], "red": stats["red"], "white": stats["white"], "pending": stats["pending"]}

    return router