"""
test_camera.py — Day 1 verification script.

Run this on the Jetson BEFORE running the full pipeline to confirm:
  (a) the camera device is visible at /dev/video0
  (b) the GStreamer hardware-decode pipeline opens successfully
  (c) frames are arriving at close to 30 FPS

Usage (SSH into the Jetson, then):
    cd ~/Desktop/jetson_tracker
    python3 tools/test_camera.py

Expected output (headless over SSH):
    Camera ready (GStreamer hardware decode): 1280x720 @ 30 fps
    Frame #   30 | FPS: 29.8 | 1280x720 | GStreamer: YES
    Frame #   60 | FPS: 30.1 | 1280x720 | GStreamer: YES
    ...
    Ctrl+C to stop.

If GStreamer: NO appears, the camera is falling back to CPU decode.
Check that OpenCV on the Jetson was built with GStreamer support.

If the script crashes immediately with "Failed to open camera":
    - Is the camera plugged into the BLUE USB 3.0 Type-A port? (not Type-C)
    - Run: ls /dev/video*  (should show /dev/video0)
    - Run: v4l2-ctl --list-devices  (confirms camera is detected by kernel)
"""

import os
import sys
import time

# Allow running from the project root without installing the package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
from perception.camera.usb_camera import USBCamera


def main() -> int:
    cam = USBCamera(device="/dev/video0", width=1280, height=720, fps=30)

    if not cam.open():
        print("\n[FAIL] Could not open camera. See error messages above.")
        return 1

    # Detect whether we have a graphical display (not the case over plain SSH).
    has_display = bool(os.environ.get("DISPLAY"))
    if has_display:
        print("Display detected — opening preview window. Press 'q' to quit.")
    else:
        print("No display (SSH session) — running headless. Press Ctrl+C to stop.\n")

    frame_count = 0
    t_start = time.monotonic()

    try:
        while True:
            frame = cam.read()

            if frame is None:
                print("[WARN] Got None frame — camera may have disconnected.")
                time.sleep(0.5)
                continue

            frame_count += 1

            # Print a status line every 30 frames (~1 second at 30 fps).
            if frame_count % 30 == 0:
                elapsed = time.monotonic() - t_start
                fps = frame_count / elapsed
                print(
                    f"Frame #{frame_count:5d} | "
                    f"FPS: {fps:5.1f} | "
                    f"{frame.width}x{frame.height} | "
                    f"GStreamer: {'YES' if cam.using_gstreamer else 'NO (CPU fallback)'}"
                )

            if has_display:
                # Overlay FPS on the image before showing.
                elapsed = time.monotonic() - t_start
                fps = frame_count / elapsed if elapsed > 0 else 0
                display = frame.image.copy()
                cv2.putText(
                    display,
                    f"FPS: {fps:.1f}  GStreamer: {'YES' if cam.using_gstreamer else 'NO'}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("Camera Test — press q to quit", display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        pass

    finally:
        cam.release()
        cv2.destroyAllWindows()

    elapsed = time.monotonic() - t_start
    avg_fps = frame_count / elapsed if elapsed > 0 else 0
    print(f"\n{'='*50}")
    print(f"Result: {frame_count} frames in {elapsed:.1f}s = {avg_fps:.1f} FPS average")
    if avg_fps >= 28:
        print("PASS — camera is running at target frame rate.")
    else:
        print("WARN — FPS below target. Check USB connection and GStreamer status.")
    print(f"{'='*50}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
