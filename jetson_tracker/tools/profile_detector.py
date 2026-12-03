"""
profile_detector.py — Micro-benchmark to find where time is spent in detection.

Run on Jetson:
  cd ~/Desktop/jetson_tracker
  python3 tools/profile_detector.py

This prints a breakdown of time spent in each stage of detect():
  - Preprocessing (CPU: resize, BGR→RGB, normalise, transpose)
  - H→D copy (host to GPU memory transfer)
  - GPU inference (actual TensorRT execution)
  - D→H copy (GPU output back to host)
  - Postprocessing (parse boxes, NMS, filter classes)

This tells us exactly which stage is the bottleneck.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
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


def main():
    cfg = load_config()
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Open camera
    cam_cfg = cfg["camera"]
    cam = USBCamera(device=cam_cfg["device"], width=cam_cfg["width"],
                    height=cam_cfg["height"], fps=cam_cfg["fps"])
    if not cam.open():
        print("[FAIL] Camera failed to open.")
        return 1

    # Load detector
    det_cfg = cfg["detector"]
    engine_path = os.path.join(project_root, det_cfg["model_path"])
    det = TensorRTDetector(
        engine_path=engine_path,
        input_size=det_cfg["input_size"],
        conf_threshold=det_cfg["conf_threshold"],
        iou_threshold=det_cfg["iou_threshold"],
        target_classes=det_cfg["target_classes"],
    )
    if not det.load():
        print("[FAIL] Detector failed to load.")
        cam.release()
        return 1

    import pycuda.driver as cuda

    N_WARMUP = 20
    N_MEASURE = 100

    times_preproc = []
    times_htod    = []
    times_infer   = []
    times_dtoh    = []
    times_postproc = []
    times_total   = []

    print(f"Warming up ({N_WARMUP} frames)...")
    for _ in range(N_WARMUP):
        frame = cam.read()
        if frame is None:
            continue
        det.detect(frame)

    print(f"Measuring {N_MEASURE} frames...\n")

    for i in range(N_MEASURE):
        frame = cam.read()
        if frame is None:
            continue

        t_total_start = time.perf_counter()

        # --- Preprocessing (CPU) ---
        t0 = time.perf_counter()
        blob = det._preprocess(frame.image)
        np.copyto(det._h_input, blob.ravel())
        t_preproc = (time.perf_counter() - t0) * 1000

        # --- H→D copy ---
        t0 = time.perf_counter()
        cuda.memcpy_htod_async(det._d_input, det._h_input, det._stream)
        det._stream.synchronize()
        t_htod = (time.perf_counter() - t0) * 1000

        # --- GPU inference only ---
        t0 = time.perf_counter()
        det._context.execute_async_v2(
            bindings=[int(det._d_input), int(det._d_output)],
            stream_handle=det._stream.handle,
        )
        det._stream.synchronize()
        t_infer = (time.perf_counter() - t0) * 1000

        # --- D→H copy ---
        t0 = time.perf_counter()
        cuda.memcpy_dtoh_async(det._h_output, det._d_output, det._stream)
        det._stream.synchronize()
        t_dtoh = (time.perf_counter() - t0) * 1000

        # --- Postprocessing (CPU) ---
        t0 = time.perf_counter()
        raw = det._h_output.reshape(det._output_shape)
        det._postprocess(raw, frame.width, frame.height)
        t_postproc = (time.perf_counter() - t0) * 1000

        t_total = (time.perf_counter() - t_total_start) * 1000

        times_preproc.append(t_preproc)
        times_htod.append(t_htod)
        times_infer.append(t_infer)
        times_dtoh.append(t_dtoh)
        times_postproc.append(t_postproc)
        times_total.append(t_total)

    def stats(lst):
        a = np.array(lst)
        return np.mean(a), np.percentile(a, 95)

    print("=" * 55)
    print(f"{'Stage':<20} {'Mean':>10} {'P95':>10}")
    print("-" * 55)
    for name, lst in [
        ("Preprocess (CPU)",  times_preproc),
        ("H→D copy",          times_htod),
        ("GPU inference",     times_infer),
        ("D→H copy",          times_dtoh),
        ("Postprocess (CPU)", times_postproc),
        ("TOTAL (detect)",    times_total),
    ]:
        m, p = stats(lst)
        print(f"  {name:<18} {m:>8.2f}ms {p:>8.2f}ms")
    print("=" * 55)

    implied_fps = 1000.0 / np.mean(times_total)
    print(f"\nImplied FPS (detect only, no camera wait): {implied_fps:.1f}")
    print("Note: overall pipeline FPS = 1 / (camera_wait + detect_total)")
    print("      camera_wait ≈ 33ms at 30fps — so max pipeline FPS ≈",
          round(1000.0 / (33 + np.mean(times_total)), 1))

    det.release()
    cam.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
