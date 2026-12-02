"""Prepare/validate SCRFD TensorRT compilation; build only on the target Jetson."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from sg1_face_detection.model import DEFAULT_SCRFD_MODEL, MODULE_ROOT


def inspect_model(path):
    import onnx
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    if len(model.graph.input) != 1 or len(model.graph.output) != 9:
        raise ValueError('Expected one SCRFD image input and nine ordered heads')
    node = model.graph.input[0]
    dims = node.type.tensor_type.shape.dim
    if len(dims) != 4 or [d.dim_value for d in dims[:2]] != [1, 3] or any(d.dim_value for d in dims[2:]):
        raise ValueError('Expected dynamic SCRFD input 1x3xHxW')
    for index, output in enumerate(model.graph.output):
        dims_out = output.type.tensor_type.shape.dim
        expected_width = (1, 4, 10)[index // 3]
        if len(dims_out) != 2 or dims_out[0].dim_value or dims_out[1].dim_value != expected_width:
            raise ValueError('Unexpected SCRFD head shape or unrepaired dynamic metadata')
    return {'input_name': node.name, 'outputs': [v.name for v in model.graph.output],
            'model_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def build_command(model, engine, tool, metadata, height=1088, width=1920, precision='fp16', dynamic=False):
    if any(n < 32 or n > 2560 or n % 32 for n in (height, width)):
        raise ValueError('Engine spatial dimensions must be stride-32 multiples in [32,2560]')
    optimal = f'1x3x{height}x{width}'
    minimum = '1x3x32x32' if dynamic else optimal
    maximum = f'1x3x{max(height,width)}x{max(height,width)}' if dynamic else optimal
    name = metadata['input_name']
    command = [tool, f'--onnx={model.resolve()}', f'--saveEngine={engine.resolve()}',
               f'--minShapes={name}:{minimum}', f'--optShapes={name}:{optimal}',
               f'--maxShapes={name}:{maximum}', '--memPoolSize=workspace:512', '--skipInference']
    if precision == 'fp16':
        command.append('--fp16')
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=DEFAULT_SCRFD_MODEL)
    parser.add_argument('--output', type=Path, default=MODULE_ROOT / 'assets/scrfd_2.5g_fp16.engine')
    parser.add_argument('--trtexec')
    parser.add_argument('--height', type=int, default=1088, help='1080p is padded to stride 32')
    parser.add_argument('--width', type=int, default=1920)
    parser.add_argument('--precision', choices=('fp16', 'fp32'), default='fp16')
    parser.add_argument('--dynamic', action='store_true', help='Enable multiple orientations/crop sizes; uses more memory')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    metadata = inspect_model(args.model)
    tool = args.trtexec or shutil.which('trtexec') or '/usr/src/tensorrt/bin/trtexec'
    command = build_command(args.model, args.output, tool, metadata, args.height, args.width, args.precision, args.dynamic)
    report = {'module': 'SG1', 'detector': 'scrfd', **metadata, 'command': command,
              'precision': args.precision, 'optimal_input': [1, 3, args.height, args.width],
              'preprocessing': 'RGB float32 NCHW, (pixel-127.5)/128, aspect-preserving resize and bottom/right zero-pixel padding',
              'status': 'validated-dry-run',
              'runtime_status': 'run tools/compare_backends.py on the Jetson to verify GPU output against CPU'}
    if not args.dry_run:
        if not Path(tool).is_file():
            raise FileNotFoundError('trtexec unavailable. Compile on the target Jetson, or use --dry-run here.')
        help_result = subprocess.run([tool, '--help'], capture_output=True, text=True, check=False)
        help_text = help_result.stdout + help_result.stderr
        if args.precision == 'fp16' and '--fp16' not in help_text:
            raise RuntimeError('This SDK does not support --fp16. Use --precision fp32 or export a strongly typed FP16 model for that SDK.')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(command, check=True)
        if not args.output.is_file() or args.output.stat().st_size == 0:
            raise RuntimeError('TensorRT did not produce an engine')
        report['status'] = 'engine-built-runtime-unverified'
        report['next_step'] = f'python tools/compare_backends.py --images <test folder> --engine {args.output}'
    report_path = args.report or (args.output.with_suffix('.engine.json') if not args.dry_run else None)
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
