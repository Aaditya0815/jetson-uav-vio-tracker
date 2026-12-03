"""
build_engine.py â€” Compile ONNX model â†’ TensorRT FP16 or INT8 engine.

Run this on the JETSON ORIN NANO SUPER, not on your Windows PC.
TensorRT engines are hardware-specific: an engine built on Ampere (Orin)
will not run on Maxwell (Jetson Nano) and vice versa.

What this does:
  1. Reads models/yolov8s.onnx (copy it from Windows first â€” see export_onnx.py).
  2. Parses it with TensorRT's ONNX parser.
  3. Compiles it to a GPU-optimised FP16 engine (default) or INT8 (with --int8).
  4. Saves the engine to the specified output path.

FP16 (half precision) on Ampere:
  Ampere GPUs have dedicated FP16 Tensor Cores. FP16 roughly doubles throughput
  vs FP32 with minimal accuracy loss for detection tasks.

INT8 (quarter precision) on Ampere:
  Ampere also supports INT8 via Tensor Cores (67 TOPS peak). INT8 provides ~2Ã—
  speedup over FP16 with very small accuracy loss when properly calibrated.
  For simple use without a calibration dataset, TensorRT uses post-training
  quantization which works well for YOLOv8 detection models.

Workspace memory (4096 MB):
  During engine optimisation TensorRT needs scratch space to try different
  convolution algorithms ("tactics"). The Orin Nano Super has 8 GB RAM,
  so we can safely allocate 4096 MB workspace â€” 4Ã— the Nano's 1024 MB limit.
  More workspace = more tactics benchmarked = potentially faster engine.

Build time:
  First build takes 3â€“10 minutes (TensorRT is benchmarking convolution tactics).
  YOLOv8s at 640Ã—640 is larger than the Nano's YOLOv8n at 416Ã—416, so allow
  a bit more time. Subsequent runs are instant (loads pre-built engine).

Usage (on Orin):
  cd ~/Desktop/orin_tracker

  # FP16 (default, recommended):
  python3 tools/build_engine.py --onnx models/yolov8s_640.onnx --engine models/yolov8s_640_fp16.engine

  # INT8 (experimental â€” faster but may lose slight accuracy):
  python3 tools/build_engine.py --onnx models/yolov8s_640.onnx --engine models/yolov8s_640_int8.engine --int8
"""

import argparse
import os
import sys
import time


def main():
    parser = argparse.ArgumentParser(description="Build TensorRT engine from ONNX.")
    parser.add_argument("--onnx", default=None, help="Path to input ONNX file")
    parser.add_argument("--engine", default=None, help="Path for output engine file")
    parser.add_argument(
        "--int8", action="store_true",
        help="Enable INT8 quantization (Ampere only). ~2Ã— faster than FP16."
    )
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    onnx_path = args.onnx or os.path.join(project_root, "models", "yolov8s.onnx")
    engine_path = args.engine or os.path.join(project_root, "models", "yolov8s_fp16.engine")

    # --- Pre-flight checks ---
    if not os.path.exists(onnx_path):
        print(f"ERROR: ONNX file not found at {onnx_path}")
        print("  Copy it from your Windows PC first:")
        print("  scp <windows-path>/models/yolov8s.onnx <orin-user>@<ORIN_IP>:~/Desktop/orin_tracker/models/")
        return 1

    if os.path.exists(engine_path):
        size_mb = os.path.getsize(engine_path) / (1024 * 1024)
        print(f"Engine already exists: {engine_path} ({size_mb:.1f} MB)")
        print("Delete it and re-run to rebuild.")
        return 0

    try:
        import tensorrt as trt
    except ImportError as e:
        print("ERROR: tensorrt module failed to import.")
        print(f"Details: {e}")
        print("  This script must run on the Jetson Orin with JetPack 6.x installed.")
        return 1

    print(f"TensorRT version: {trt.__version__}")
    print(f"Input ONNX:  {onnx_path}")
    print(f"Output engine: {engine_path}")
    precision = "INT8" if args.int8 else "FP16"
    print(f"Precision: {precision}")
    print("\nBuilding engine (this takes 3â€“10 minutes on first run)...")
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
        # Workspace: 4096 MB â€” the Orin Nano Super has 8 GB LPDDR5.
        # More workspace lets TensorRT benchmark more convolution tactics,
        # potentially finding faster implementations.
        workspace_bytes = 4096 * 1024 * 1024
        if hasattr(config, "set_memory_pool_limit"):
            # TensorRT 8.4+ (JetPack 6.x uses this API)
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
        else:
            config.max_workspace_size = workspace_bytes

        # Enable FP16 â€” Ampere Tensor Cores handle this natively.
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print("FP16 enabled â€” Ampere Tensor Core acceleration.")
        else:
            print("WARNING: FP16 not supported on this GPU, building FP32 engine.")

        # Enable INT8 if requested â€” Ampere supports it for ~2Ã— over FP16.
        if args.int8:
            if builder.platform_has_fast_int8:
                config.set_flag(trt.BuilderFlag.INT8)
                print("INT8 enabled â€” post-training quantization (no calibration dataset).")
                print("  Note: for best INT8 accuracy, provide a calibration dataset.")
                print("  Without calibration, TensorRT estimates ranges automatically.")
            else:
                print("WARNING: INT8 not supported on this GPU, falling back to FP16.")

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
    print(f"Precision: {precision}")
    print("\nNext step â€” test the detector:")
    print("  python3 tools/test_detector.py")

    return 0


if __name__ == "__main__":
    sys.exit(main())
