"""
export_onnx_416.py â€” Export YOLOv8n at 416x416 input for faster Jetson inference.

640x640 gives 56ms GPU inference on Maxwell (128 CUDA cores) = too slow.
416x416 reduces computation by ~58% and anchor count from 8400 to 3549.

Run on Windows:
  cd <repo-root>\\\\jetson_tracker
  python tools/export_onnx_416.py
"""

import os
import sys


def main():
    if sys.version_info < (3, 8):
        print("ERROR: Requires Python 3.8+. Run on Windows, not Jetson.")
        return 1

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: pip install ultralytics")
        return 1

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    models_dir = os.path.join(project_root, "models")
    os.makedirs(models_dir, exist_ok=True)
    onnx_path = os.path.join(models_dir, "yolov8n_416.onnx")

    if os.path.exists(onnx_path):
        size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
        print(f"Already exists: {onnx_path} ({size_mb:.1f} MB)")
        return 0

    print("Exporting YOLOv8n at 416x416...")
    model = YOLO("yolov8n.pt")
    exported = model.export(
        format="onnx",
        imgsz=416,
        opset=12,
        dynamic=False,
        half=False,
        simplify=True,
    )

    default_out = str(exported)
    if os.path.exists(default_out) and default_out != onnx_path:
        import shutil
        shutil.move(default_out, onnx_path)

    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"\nExport complete: {onnx_path} ({size_mb:.1f} MB)")
    print(f"\nscp {onnx_path} <jetson-user>@<JETSON_IP>:~/Desktop/jetson_tracker/models/")
    print("Then on Jetson: python3 tools/build_engine.py --onnx models/yolov8n_416.onnx --engine models/yolov8n_416_fp16.engine")
    return 0


if __name__ == "__main__":
    sys.exit(main())
