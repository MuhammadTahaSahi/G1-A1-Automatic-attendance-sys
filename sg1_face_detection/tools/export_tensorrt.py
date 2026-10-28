"""Validate YuNet ONNX and build a fixed-shape TensorRT engine on the target GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from sg1_face_detection.model import DEFAULT_MODEL, MODULE_ROOT


def inspect_model(path):
    try:
        import onnx
    except ImportError as error:
        raise RuntimeError("Install requirements-tensorrt-export.txt to validate the ONNX graph") from error
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    if len(model.graph.input) != 1:
        raise ValueError("Expected one YuNet image input")
    input_node = model.graph.input[0]
    shape = [dimension.dim_value for dimension in input_node.type.tensor_type.shape.dim]
    expected = {f"{head}_{stride}" for head in ("cls", "obj", "bbox", "kps") for stride in (8, 16, 32)}
    if len(shape) != 4 or shape[:2] != [1, 3] or min(shape[2:]) <= 0 or {v.name for v in model.graph.output} != expected:
        raise ValueError("Expected fixed NCHW YuNet input and its 12 prediction heads")
    return {"input_name": input_node.name, "input_shape": shape, "outputs": sorted(expected)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=MODULE_ROOT / "assets" / "yunet_fp16.engine")
    parser.add_argument("--trtexec", default=None)
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--dry-run", action="store_true", help="Validate graph and print command without invoking TensorRT")
    args = parser.parse_args()
    metadata = inspect_model(args.model)
    tool = args.trtexec or shutil.which("trtexec") or "/usr/src/tensorrt/bin/trtexec"
    command = [tool, f"--onnx={args.model.resolve()}", f"--saveEngine={args.output.resolve()}", "--skipInference"]
    if args.precision == "fp16":
        command.append("--fp16")
    report = {"module": "SG1", "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
              "precision": args.precision, **metadata, "command": command,
              "preprocessing": "BGR float32 raw pixel values, NCHW; letterbox to this engine's fixed input size before inference",
              "status": "validated-dry-run" if args.dry_run else "pending-build",
              "runtime_note": "The current SG-1 CLI uses OpenCV ONNX on CPU. TensorRT inference adapter and GPU correctness/performance validation remain pending on Jetson."}
    if args.dry_run:
        print(json.dumps(report, indent=2))
        return
    if not Path(tool).is_file():
        raise FileNotFoundError("trtexec is unavailable. Run this on the Jetson with its TensorRT SDK, or pass --trtexec.")
    supported = subprocess.run([tool, "--help"], text=True, capture_output=True, check=False)
    if args.precision == "fp16" and "--fp16" not in supported.stdout + supported.stderr:
        raise RuntimeError("This trtexec version lacks --fp16. Use --precision fp32 or adapt the export to the installed SDK.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, check=True)
    if not args.output.is_file() or args.output.stat().st_size == 0:
        raise RuntimeError("TensorRT did not produce a usable engine file")
    report["status"] = "engine-built-runtime-unverified"
    args.output.with_suffix(".engine.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
