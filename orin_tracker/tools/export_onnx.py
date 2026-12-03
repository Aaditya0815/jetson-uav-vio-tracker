"""
export_onnx.py — Export YOLOv8 models to ONNX format with custom resolution.

Run this on your WINDOWS PC (Python 3.8+, ultralytics installed).
Do NOT run it on the Jetson/Orin — those environments are meant for TensorRT compilation.

What this does:
  1. Downloads pretrained weights (default: yolov8s.pt) if not present (~22 MB).
  2. Exports to ONNX format (default 640x640 for Orin Nano Super inference).
  3. Simplifies the ONNX computation graph for faster TensorRT compilation.

Usage:
  python tools/export_onnx.py                      # Exports YOLOv8s 640x640 (Orin default)
  python tools/export_onnx.py --imgsz 416          # Exports 416x416 ONNX (Nano fallback)
  python tools/export_onnx.py --weights yolov8m.pt # Exports YOLOv8 medium model
"""

import argparse
import os
import sys


def main():
    if sys.version_info < (3, 8):
        print("ERROR: This script requires Python 3.8+.")
        print(f"       You are running Python {sys.version}")
        print("       Run this on your Windows PC, not on the Jetson/Orin.")
        return 1

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics is not installed.")
        print("       Run: pip install ultralytics")
        return 1

    parser = argparse.ArgumentParser(description="Export YOLOv8 model to ONNX for TensorRT compilation.")
    parser.add_argument("--weights", type=str, default="yolov8s.pt", help="Pretrained weights file or model name.")
    parser.add_argument("--imgsz", type=int, default=640, help="Square input image resolution (e.g., 640 or 416).")
    args = parser.parse_args()

    # Ensure models/ directory exists
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    models_dir = os.path.join(project_root, "models")
    os.makedirs(models_dir, exist_ok=True)

    model_basename = os.path.splitext(os.path.basename(args.weights))[0]
    out_filename = f"{model_basename}_{args.imgsz}.onnx" if args.imgsz != 640 else f"{model_basename}.onnx"
    onnx_path = os.path.join(models_dir, out_filename)

    if os.path.exists(onnx_path):
        size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
        print(f"ONNX file already exists: {onnx_path} ({size_mb:.1f} MB)")
        print("Delete it and re-run if you want to re-export.")
        return 0

    print(f"Exporting {args.weights} → ONNX at {args.imgsz}x{args.imgsz} ...")
    model = YOLO(args.weights)

    exported = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=12,
        dynamic=False,
        half=False,
        simplify=True,
    )

    default_out = str(exported)
    if os.path.exists(default_out) and default_out != onnx_path:
        import shutil
        shutil.move(default_out, onnx_path)
        print(f"Moved to: {onnx_path}")

    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"\nExport complete: {onnx_path} ({size_mb:.1f} MB)")
    print("\nNext step \u2014 copy to the Orin:")
    print(f"  scp {onnx_path} <orin-user>@<ORIN_IP>:~/Desktop/orin_tracker/models/")
    print("\nThen on the Orin, build the TensorRT engine:")
    print(f"  python3 tools/build_engine.py --onnx models/{out_filename}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
