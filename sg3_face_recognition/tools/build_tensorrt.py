"""Inspect recognition ONNX and prepare target-local TensorRT compilation."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from sg3_recognition.model import DEFAULT_MODEL, MODEL_SHA256, digest_file


def build_command(model,engine,trtexec='trtexec',maximum_batch=8,precision='fp16'):
    if type(maximum_batch) is not int or not 1 <= maximum_batch <= 64 or precision not in ('fp16','fp32'):
        raise ValueError('Invalid TensorRT profile')
    import onnx
    graph = onnx.load(model); onnx.checker.check_model(graph)
    if len(graph.graph.input)!=1 or len(graph.graph.output)!=1 or digest_file(model)!=MODEL_SHA256:
        raise ValueError('Use the pinned prepared MobileFaceNet model')
    name = graph.graph.input[0].name
    command = [trtexec,f'--onnx={Path(model).resolve()}',f'--saveEngine={Path(engine).resolve()}',
               f'--minShapes={name}:1x3x112x112',f'--optShapes={name}:{min(4,maximum_batch)}x3x112x112',
               f'--maxShapes={name}:{maximum_batch}x3x112x112','--memPoolSize=workspace:256','--skipInference']
    if precision=='fp16': command.append('--fp16')
    return command


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,default=DEFAULT_MODEL)
    p.add_argument('--engine',type=Path,default=DEFAULT_MODEL.with_suffix('.engine'))
    p.add_argument('--trtexec',default='trtexec')
    p.add_argument('--max-batch',type=int,default=8)
    p.add_argument('--precision',choices=('fp16','fp32'),default='fp16')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--report',type=Path)
    args = p.parse_args()
    command = build_command(args.model,args.engine,args.trtexec,args.max_batch,args.precision)
    report = {'model_sha256':MODEL_SHA256,'command':command,'engine_built':False,'engine_inference_verified':False,
              'required_target':'Build and benchmark on the actual Orin with compatible JetPack/TensorRT'}
    if not args.dry_run:
        binary = shutil.which(args.trtexec)
        if binary is None: raise ValueError('trtexec missing; run this on the Jetson or use --dry-run')
        if args.precision=='fp16' and '--fp16' not in subprocess.run([binary,'--help'],capture_output=True,text=True,check=True).stdout:
            raise ValueError('This strongly typed TensorRT version requires an FP16 graph conversion; use compatible flags/SDK')
        args.engine.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(command,check=True)
        if not args.engine.is_file() or not args.engine.stat().st_size: raise RuntimeError('No engine produced')
        report['engine_built'] = True
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True); args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
