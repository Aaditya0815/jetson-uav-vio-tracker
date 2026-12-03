"""
test_detector.py — Day 2 verification script.

Run this on the Jetson AFTER building the TensorRT engine to confirm:
  (a) The engine loads successfully
  (b) Inference runs at close to 30 FPS
  (c) Detections look correct (person/vehicle/animal classes, sane bounding boxes)

Usage (on Jetson):
  cd ~/Desktop/jetson_tracker
  python3 tools/test_detector.py

Expected output:
  TensorRT engine ready. Input: (1, 3, 640, 640), Output: (1, 84, 8400)
  No display (SSH session) — running headless. Printing detections only.
  Frame #  30 | FPS: 28.4 | Detections: 2 | [person 0.87, car 0.73]
  Frame #  60 | FPS: 29.1 | ...

If FPS is below 15: check that FP16 was enabled during engine build.
If detections are empty on every frame: lower conf_threshold in settings.yaml.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
from perception.camera.usb_camera import USBCamera
from perception.detector.tensorrt_detector import TensorRTDetector


def load_config():
    cfg_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "config", "settings.yaml"
    )
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def main() -> int:
    cfg = load_config()

    # --- Camera ---
    cam_cfg = cfg["camera"]
    cam = USBCamera(
        device=cam_cfg["device"],
        width=cam_cfg["width"],
        height=cam_cfg["height"],
        fps=cam_cfg["fps"],
    )
    if not cam.open():
        print("[FAIL] Could not open camera.")
        return 1

    # --- Detector ---
    det_cfg = cfg["detector"]
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    engine_path = os.path.join(project_root, det_cfg["model_path"])

    if not os.path.exists(engine_path):
        print(f"[FAIL] Engine file not found: {engine_path}")
        print("  Build it first: python3 tools/build_engine.py")
        cam.release()
        return 1

    detector = TensorRTDetector(
        engine_path=engine_path,
        input_size=det_cfg["input_size"],
        conf_threshold=det_cfg["conf_threshold"],
        iou_threshold=det_cfg["iou_threshold"],
        target_classes=det_cfg["target_classes"],
    )
    if not detector.load():
        print("[FAIL] Detector failed to load.")
        cam.release()
        return 1

    import cv2
    has_display = bool(os.environ.get("DISPLAY"))
    if not has_display:
        print("No display (SSH session) — running headless. Press Ctrl+C to stop.\n")
    else:
        print("Display detected — opening preview window. Press 'q' to quit.\n")

    frame_count = 0
    t_start = time.monotonic()

    try:
        while True:
            frame = cam.read()
            if frame is None:
                time.sleep(0.05)
                continue

            detections = detector.detect(frame)
            frame_count += 1

            if frame_count % 30 == 0:
                elapsed = time.monotonic() - t_start
                fps = frame_count / elapsed
                det_summary = ", ".join(
                    f"{d.class_name} {d.confidence:.2f}" for d in detections
                ) or "none"
                print(
                    f"Frame #{frame_count:5d} | FPS: {fps:5.1f} | "
                    f"Detections: {len(detections)} | [{det_summary}]"
                )

            if has_display:
                display = frame.image.copy()
                for d in detections:
                    x1, y1, x2, y2 = d.bbox
                    cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        display,
                        f"{d.class_name} {d.confidence:.2f}",
                        (x1, max(y1 - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                    )
                elapsed = time.monotonic() - t_start
                fps = frame_count / elapsed if elapsed > 0 else 0
                cv2.putText(
                    display, f"FPS: {fps:.1f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2,
                )
                cv2.imshow("Detector Test — press q to quit", display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        pass

    finally:
        detector.release()
        cam.release()
        cv2.destroyAllWindows()

    elapsed = time.monotonic() - t_start
    avg_fps = frame_count / elapsed if elapsed > 0 else 0
    print(f"\n{'='*50}")
    print(f"Result: {frame_count} frames, {avg_fps:.1f} FPS average")
    if avg_fps >= 25:
        print("PASS — detector running near target frame rate.")
    else:
        print("WARN — FPS below 25. Check FP16 was enabled during engine build.")
    print(f"{'='*50}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
