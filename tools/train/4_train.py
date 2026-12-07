#!/usr/bin/env python3
"""
Step 4 — Fine-tune / retrain the cricket ball detector.

Fine-tunes the EXISTING models/best.pt on your new labelled data.
Starting from the existing weights is MUCH faster than training from scratch
(typically 20-50 epochs vs 300+) and needs far fewer labelled images.

Usage:
    python tools/train/4_train.py --data training_data/dataset/data.yaml

Options:
    --model  Path to starting weights (default: models/best.pt)
    --epochs Number of training epochs (default: 50)
    --imgsz  Image size for training (default: 640)
    --batch  Batch size — lower if GPU OOM (default: 8)
    --device cuda:0 | cpu | mps (default: auto)
    --name   Run name used for output folder (default: cricket_v2)
    --lr0    Initial learning rate (default: 0.001 — lower for fine-tuning)
    --freeze N  Freeze first N layers of backbone (default: 10, fine-tune head only)

Output is saved to runs/detect/<name>/weights/best.pt
"""
from __future__ import annotations
import argparse, os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data",   required=True, help="Path to data.yaml")
    ap.add_argument("--model",  default=str(ROOT / "models" / "best.pt"),
                    help="Starting weights (default models/best.pt)")
    ap.add_argument("--epochs", type=int,   default=50,   help="Epochs (default 50)")
    ap.add_argument("--imgsz",  type=int,   default=640,  help="Image size (default 640)")
    ap.add_argument("--batch",  type=int,   default=8,    help="Batch size (default 8)")
    ap.add_argument("--device", default=None,             help="Device: cuda:0 | cpu | mps")
    ap.add_argument("--name",   default="cricket_v2",     help="Run name (default cricket_v2)")
    ap.add_argument("--lr0",    type=float, default=0.001,help="Initial LR (default 0.001)")
    ap.add_argument("--freeze", type=int,   default=10,   help="Freeze N backbone layers (default 10)")
    ap.add_argument("--patience", type=int, default=15,   help="Early-stop patience (default 15)")
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("ultralytics not found — run from project venv: .venv\\Scripts\\python.exe")

    model_path = Path(args.model)
    if not model_path.exists():
        sys.exit(f"Model not found: {model_path}")
    data_path = Path(args.data)
    if not data_path.exists():
        sys.exit(f"data.yaml not found: {data_path}")

    device = args.device
    if device in (None, "", "auto"):
        try:
            import torch
            if torch.cuda.is_available():
                device = "0"
            elif hasattr(torch, "xpu") and torch.xpu.is_available():
                device = "xpu:0"
            else:
                device = "cpu"
        except Exception:
            device = "cpu"
    elif str(device).startswith("xpu"):
        try:
            import torch
            if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
                print("⚠️  Intel GPU (XPU) not available in this PyTorch build (install torch xpu wheel); falling back to CPU.")
                device = "cpu"
        except Exception:
            device = "cpu"
    elif str(device) in ("0", "cuda", "cuda:0"):
        try:
            import torch
            if not torch.cuda.is_available():
                print("⚠️  NVIDIA CUDA GPU not available in this PyTorch build; falling back to CPU.")
                device = "cpu"
        except Exception:
            device = "cpu"

    print(f"Model  : {model_path}")
    print(f"Data   : {data_path}")
    print(f"Device : {device}")
    print(f"Epochs : {args.epochs}  |  Batch: {args.batch}  |  imgsz: {args.imgsz}")
    print(f"Freeze : first {args.freeze} backbone layers (fine-tuning mode)")
    print()

    is_android = (
        os.path.exists("/data/data/com.termux")
        or os.path.exists("/data/data/tech.ula")
        or os.path.exists("/system/build.prop")
        or "ANDROID_ROOT" in os.environ
        or "ANDROID_DATA" in os.environ
        or "TERMUX_VERSION" in os.environ
        or getattr(sys, "platform", "") == "android"
    )
    train_kwargs = {}
    if is_android:
        # Android/Termux restricts /dev/shm; single-process loading avoids DataLoader shm crashes.
        train_kwargs["workers"] = 0
    elif os.name == "nt":
        # Avoid spawning 8 heavy Python DataLoader processes on Windows
        train_kwargs["workers"] = 2
    if str(device).startswith("xpu"):
        # Intel Iris Xe Level Zero backend fails Ultralytics AMP FP16 checks
        train_kwargs["amp"] = False

    def _run_train(dev, extra_kwargs):
        m = YOLO(str(model_path))
        return m.train(
            data       = str(data_path),
            epochs     = args.epochs,
            imgsz      = args.imgsz,
            batch      = args.batch,
            device     = dev,
            name       = args.name,
            lr0        = args.lr0,
            lrf        = 0.05,          # gentler final LR decay for small datasets
            cos_lr     = True,
            momentum   = 0.937,
            weight_decay = 0.0005,
            warmup_epochs = 2,
            freeze     = args.freeze,
            patience   = args.patience,
            # Augmentation — tuned for small fast-moving cricket ball
            hsv_h      = 0.015,
            hsv_s      = 0.6,
            hsv_v      = 0.4,
            degrees    = 5.0,
            translate  = 0.08,
            scale      = 0.25,          # avoid shrinking tiny ball out of frame
            fliplr     = 0.5,
            flipud     = 0.0,
            mosaic     = 0.3,
            close_mosaic = 5,           # clean un-mosaiced frames in final 5 epochs
            mixup      = 0.0,
            copy_paste = 0.0,
            # Save settings
            save       = True,
            save_period = -1,          # do not save 100-250MB intermediate epoch*.pt files
            project    = str(ROOT / "runs" / "detect"),
            exist_ok   = True,
            verbose    = True,
            **extra_kwargs,
        )

    try:
        results = _run_train(device, train_kwargs)
    except RuntimeError as exc:
        if str(device).startswith("xpu") and ("level_zero" in str(exc).lower() or "xpu" in str(exc).lower()):
            print(f"⚠️  Intel XPU training failed on this GPU ({exc}); retrying on CPU...")
            xpu_fallback = {k: v for k, v in train_kwargs.items() if k != "amp"}
            results = _run_train("cpu", xpu_fallback)
        else:
            raise

    best_pt = ROOT / "runs" / "detect" / args.name / "weights" / "best.pt"
    if not best_pt.exists():
        print("⚠️  best.pt not found in expected location — check runs/detect/ folder")
        return

    # Strip optimizer state from best.pt and remove heavy last.pt/epoch*.pt checkpoints
    try:
        from ultralytics.utils.torch_utils import strip_optimizer
        strip_optimizer(best_pt)
    except Exception:
        pass
    for extra_pt in best_pt.parent.glob("*.pt"):
        if extra_pt.name != "best.pt":
            try:
                extra_pt.unlink()
            except Exception:
                pass

    print(f"\n✅ Training complete!")
    print(f"   Best model: {best_pt}")
    print(f"\nNext: run Step 5 (5_export_and_deploy.py) to deploy best.pt.")


if __name__ == "__main__":
    main()
