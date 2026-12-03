"""
build_engine.py â€” Compile ONNX model â†’ TensorRT FP16 engine.

Run this on the JETSON NANO, not on your Windows PC.
TensorRT engines are hardware-specific: an engine built on Maxwell (Jetson Nano)
will not run on Ampere (Orin Nano) and vice versa.

What this does:
  1. Reads models/yolov8n.onnx (copy it from Windows first â€” see export_onnx.py).
  2. Parses it with TensorRT's ONNX parser.
  3. Compiles it to a GPU-optimised FP16 engine (best performance on Maxwell).
  4. Saves the engine to models/yolov8n_fp16.engine.

FP16 (half precision) on Maxwell:
  Maxwell GPUs have hardware FP16 execution units. Running in FP16 roughly
  doubles throughput vs FP32 with minimal accuracy loss for detection tasks.
  TensorRT verifies hardware support before enabling FP16 (builder.platform_has_fast_fp16).

Workspace memory (1024 MB cap):
  During engine optimisation TensorRT needs scratch space to try different
  convolution algorithms ("tactics"). On a 4 GB Jetson Nano, requesting more
  than 1024 MB causes OOM during build and makes TensorRT silently fall back
  to slower tactics. 1024 MB is the empirically safe ceiling for this device.

Build time:
  First build takes 5â€“15 minutes (TensorRT is benchmarking convolution tactics).
  Subsequent runs are instant because we load the pre-built .engine file.

Usage (on Jetson):
  cd ~/Desktop/jetson_tracker
  python3 tools/build_engine.py
"""

import argparse
import os
import sys
import time


def main():
    parser = argparse.ArgumentParser(description="Build TensorRT engine from ONNX.")
    parser.add_argument("--onnx", default=None, help="Path to input ONNX file")
    parser.add_argument("--engine", default=None, help="Path for output engine file")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    onnx_path = args.onnx or os.path.join(project_root, "models", "yolov8n.onnx")
    engine_path = args.engine or os.path.join(project_root, "models", "yolov8n_fp16.engine")

    # --- Pre-flight checks ---
    if not os.path.exists(onnx_path):
        print(f"ERROR: ONNX file not found at {onnx_path}")
        print("  Copy it from your Windows PC first:")
        print("  scp <windows-path>/models/yolov8n.onnx <jetson-user>@<JETSON_IP>:~/Desktop/jetson_tracker/models/")
        return 1

    if os.path.exists(engine_path):
        size_mb = os.path.getsize(engine_path) / (1024 * 1024)
        print(f"Engine already exists: {engine_path} ({size_mb:.1f} MB)")
        print("Delete it and re-run to rebuild.")
        return 0

    try:
        import tensorrt as trt
    except ImportError:
        print("ERROR: tensorrt module not found.")
        print("  This script must run on the Jetson Nano with JetPack 4.6.x installed.")
        return 1

    print(f"TensorRT version: {trt.__version__}")
    print(f"Input ONNX:  {onnx_path}")
    print(f"Output engine: {engine_path}")
    print("\nBuilding engine (this takes 5â€“15 minutes on first run)...")
    print("Do not interrupt â€” a partial engine file is unusable.\n")

    t_start = time.time()

    trt_logger = trt.Logger(trt.Logger.INFO)

    # EXPLICIT_BATCH: required for YOLOv8 ONNX models which use a fixed batch dim.
    EXPLICIT_BATCH = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)

    with trt.Builder(trt_logger) as builder, \
         builder.create_network(EXPLICIT_BATCH) as network, \
         trt.OnnxParser(network, trt_logger) as parser, \
         builder.create_builder_config() as config:

        # --- Parse ONNX ---
        with open(onnx_path, "rb") as f:
            onnx_bytes = f.read()

        if not parser.parse(onnx_bytes):
            print("ERROR: ONNX parsing failed. Errors:")
            for i in range(parser.num_errors):
                print(f"  [{i}] {parser.get_error(i)}")
            return 1

        print(f"ONNX parsed OK. Network inputs: {network.num_inputs}, "
              f"outputs: {network.num_outputs}")

        # --- Builder config ---
        # Workspace cap: 1024 MB â€” do not raise this on a 4 GB Jetson Nano.
        workspace_bytes = 1024 * 1024 * 1024
        if hasattr(config, "set_memory_pool_limit"):
            # TensorRT 8.4+
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
        else:
            # TensorRT 8.0.x (JetPack 4.6.x)
            config.max_workspace_size = workspace_bytes

        # Enable FP16 if the Maxwell GPU supports it (it does).
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print("FP16 enabled â€” hardware-accelerated half-precision inference.")
        else:
            print("WARNING: FP16 not supported on this GPU, building FP32 engine.")

        # --- Build ---
        print("Optimising... (benchmarking convolution tactics)")
        serialised = builder.build_serialized_network(network, config)
        if serialised is None:
            print("ERROR: Engine build failed.")
            return 1

        with open(engine_path, "wb") as f:
            f.write(serialised)

    elapsed = time.time() - t_start
    size_mb = os.path.getsize(engine_path) / (1024 * 1024)
    print(f"\nEngine saved: {engine_path} ({size_mb:.1f} MB)")
    print(f"Build time: {elapsed/60:.1f} minutes")
    print("\nNext step â€” test the detector:")
    print("  python3 tools/test_detector.py")

    return 0


if __name__ == "__main__":
    sys.exit(main())
