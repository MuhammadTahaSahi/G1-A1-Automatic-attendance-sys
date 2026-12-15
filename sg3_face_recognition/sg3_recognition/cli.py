"""Independent SG-3 enrollment, replay, streaming, evaluation and mock tools."""
import argparse
from collections import Counter, deque
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time
import numpy as np
import zmq
from jsonschema.exceptions import ValidationError
from .config import RecognitionConfig
from .evaluation import evaluate, calibrate
from .gallery import Gallery, enroll, remove_student, valid_id
from .model import DEFAULT_MODEL, MODULE_ROOT, OnnxEmbedder, default_profile, download_model, rgb_tensor
from .pipeline import Pipeline, mock_frame
from .protocol import validate_output
from .storage import shared_root


def parser():
    root = argparse.ArgumentParser(prog='sg3', description=__doc__)
    sub = root.add_subparsers(dest='command',required=True)
    sub.add_parser('download-model')
    for name in ('enroll','evaluate','calibrate','serve','process'):
        p = sub.add_parser(name)
        p.add_argument('--gallery', type=Path, required=True)
        p.add_argument('--model',type=Path,default=DEFAULT_MODEL)
        p.add_argument('--model-profile',type=Path,help='Explicit preprocessing/checksum profile for a replacement model')
        p.add_argument('--config',type=Path)
        if name in ('enroll','evaluate','calibrate'):
            p.add_argument('--manifest',type=Path,required=True,help='JSONL aligned_rgb .npy paths with student_id (null = unknown evaluation probe)')
            p.add_argument('--image-root',type=Path,required=True)
            p.add_argument('--report',type=Path)
        if name in ('evaluate','calibrate'):
            p.add_argument('--allow-enrollment-overlap',action='store_true',help='Explicit demo-only replay; report is marked as overlapping')
        if name == 'calibrate':
            p.add_argument('--target-fpir',type=float,default=.001)
        if name in ('serve','process'):
            io_arguments(p)
            p.add_argument('--artifact-root',type=Path,default=shared_root())
            p.add_argument('--audit',type=Path,help='Diagnostic JSONL; metadata excluded from strict SG-4 wire contract')
        if name == 'serve':
            p.add_argument('--input-endpoint',default='tcp://127.0.0.1:5502')
            p.add_argument('--input-pattern',choices=('sub','pull'),default='sub')
            p.add_argument('--input-role',choices=('connect','bind'),default='connect')
            p.add_argument('--idle-timeout',type=float,default=30.)
        if name == 'process':
            p.add_argument('--input-jsonl',type=Path,required=True)
    p = sub.add_parser('inspect-gallery')
    p.add_argument('--gallery',type=Path,required=True)
    p.add_argument('--model-profile',type=Path)
    p = sub.add_parser('remove-student')
    p.add_argument('--gallery',type=Path,required=True)
    p.add_argument('--student-id',required=True)
    p = sub.add_parser('mock')
    io_arguments(p,maximum=30)
    p.add_argument('--fps',type=float,default=10.)
    p.add_argument('--realtime',action='store_true')
    return root


def io_arguments(p,maximum=0):
    p.add_argument('--publish',action='store_true')
    p.add_argument('--output-endpoint',default='tcp://127.0.0.1:5555')
    p.add_argument('--output-pattern',choices=('pub','push'),default='pub')
    p.add_argument('--output-role',choices=('bind','connect'),help='Default PUB binds; PUSH connects to SG-4 PULL')
    p.add_argument('--warmup',type=float,default=1.)
    p.add_argument('--max-frames',type=int,default=maximum)
    p.add_argument('--output',type=Path)
    p.add_argument('--profile',type=Path)


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def load_profile(args):
    return json.loads(args.model_profile.read_text(encoding='utf-8')) if args.model_profile else default_profile()


def manifest_tensors(args,profile):
    lines = args.manifest.read_text(encoding='utf-8').splitlines()
    if len(lines) > 8192:
        raise ValueError('Manifest exceeds 8192 samples')
    rows,tensors,hashes = [],[],[]
    for line in lines:
        if not line.strip(): continue
        row = json.loads(line)
        if not isinstance(row,dict) or set(row)-{'student_id','aligned_rgb','sample_id'} or 'student_id' not in row or 'aligned_rgb' not in row:
            raise ValueError('Manifest requires student_id and aligned_rgb path; optional sample_id')
        if row['student_id'] is not None: valid_id(row['student_id'])
        if args.command == 'enroll' and row['student_id'] is None:
            raise ValueError('Enrollment requires explicitly labeled student IDs')
        path = Path(row['aligned_rgb'])
        path = path if path.is_absolute() else args.image_root/path
        if not path.resolve().is_relative_to(args.image_root.resolve()) or path.stat().st_size > 3*profile['size']**2+4096:
            raise ValueError('Enrollment image outside root or oversized')
        data = path.read_bytes()
        import io
        rgb = np.load(io.BytesIO(data),allow_pickle=False)
        tensors.append(rgb_tensor(rgb,profile))
        hashes.append(hashlib.sha256(data).hexdigest())
        rows.append(row)
        if len(tensors)*3*profile['size']**2*4 > 128*1024*1024:
            raise ValueError('Manifest exceeds the 128 MiB offline input budget; split it into batches')
    if not rows: raise ValueError('Empty enrollment/probe manifest')
    return rows,tensors,hashes


def embedding_batches(embedder,tensors,batch):
    return np.concatenate([embedder.embed(np.stack(tensors[i:i+batch])) for i in range(0,len(tensors),batch)])


def stream_run(args, config=None, embedder=None, gallery=None):
    if args.max_frames < 0 or not np.isfinite(args.warmup) or args.warmup < 0:
        raise ValueError('Invalid stream limits')
    if args.command == 'serve' and (not np.isfinite(args.idle_timeout) or args.idle_timeout < 0):
        raise ValueError('Invalid idle timeout')
    if args.command == 'mock' and (args.max_frames < 1 or not np.isfinite(args.fps) or not 0 < args.fps <= 120):
        raise ValueError('Mock mode needs bounded frames and FPS')
    pipeline = Pipeline(embedder,gallery,config,args.artifact_root) if embedder else None
    counts = Counter({'frames':0,'faces':0,'known':0,'unknown':0,'skipped':0,'input_gaps':0})
    reasons = Counter()
    totals = Counter()
    times = deque(maxlen=10000)
    started = time.perf_counter()
    with ExitStack() as stack:
        context = stack.enter_context(zmq.Context()) if args.publish or args.command == 'serve' else None
        output = None
        if args.output:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            output = stack.enter_context(args.output.open('w',encoding='utf-8'))
        elif not args.publish:
            output = sys.stdout
        audit_file = None
        if getattr(args,'audit',None):
            args.audit.parent.mkdir(parents=True,exist_ok=True)
            audit_file = stack.enter_context(args.audit.open('w',encoding='utf-8'))
        downstream = None
        if args.publish:
            downstream = stack.enter_context(context.socket(zmq.PUB if args.output_pattern == 'pub' else zmq.PUSH))
            downstream.setsockopt(zmq.LINGER,1000); downstream.setsockopt(zmq.SNDHWM,16); downstream.setsockopt(zmq.SNDTIMEO,5000)
            role = args.output_role or ('bind' if args.output_pattern=='pub' else 'connect')
            getattr(downstream,role)(args.output_endpoint)
            if args.output_pattern == 'pub': time.sleep(args.warmup)
        upstream = None
        source = None
        if args.command == 'serve':
            upstream = stack.enter_context(context.socket(zmq.SUB if args.input_pattern == 'sub' else zmq.PULL))
            upstream.setsockopt(zmq.LINGER,0); upstream.setsockopt(zmq.RCVHWM,16); upstream.setsockopt(zmq.MAXMSGSIZE,4*1024*1024)
            if args.input_pattern == 'sub':
                upstream.setsockopt(zmq.SUBSCRIBE,b'')
            getattr(upstream,args.input_role)(args.input_endpoint)
            print('SG-3 ready',file=sys.stderr,flush=True)
        elif args.command == 'process':
            source = stack.enter_context(args.input_jsonl.open(encoding='utf-8'))
        last_received = time.monotonic()
        loop_start = time.monotonic()
        while not args.max_frames or counts['frames'] < args.max_frames:
            if upstream:
                if not upstream.poll(100):
                    if args.idle_timeout and time.monotonic()-last_received > args.idle_timeout:
                        raise TimeoutError('SG-3 input idle timeout')
                    continue
                parts = upstream.recv_multipart()
                if len(parts) != 1: raise ValueError('Protocol requires single-part JSON')
                line = parts[0]
                last_received = time.monotonic()
            elif source:
                line = source.readline(4*1024*1024+1)
                if not line: break
                if not line.strip(): continue
            else: line = None
            received = time.perf_counter()
            if line is not None:
                if len(line) > 4*1024*1024: raise ValueError('Input exceeds 4 MiB')
                wire,audit = pipeline.process(json.loads(line))
            else:
                wire = mock_frame(counts['frames'],fps=args.fps)
                audit = {'module':'SG3','mode':'mock','input_gap':0,'faces':[
                    {'status':'skipped' if d['student_id'] is None else 'unknown' if d['student_id']=='UNKNOWN' else 'known','reason':'mock_fixture'} for d in wire['detections']]}
            serialized = json.dumps(wire,separators=(',',':'),allow_nan=False)
            if len(serialized.encode('utf-8')) > 4*1024*1024:
                raise ValueError('SG-4 message exceeds 4 MiB; configure a smaller accepted batch/disable appearance')
            if downstream: downstream.send_string(serialized)
            if output: output.write(serialized+'\n'); output.flush()
            elapsed = (time.perf_counter()-received)*1000
            audit['receive_to_publish_ms'] = elapsed
            if audit_file: audit_file.write(json.dumps(audit,separators=(',',':'),allow_nan=False)+'\n'); audit_file.flush()
            counts.update(frames=1,faces=len(wire['detections']),input_gaps=audit['input_gap'])
            for detail in audit['faces']:
                counts[detail['status']] += 1; reasons[detail['reason']] += 1
            for key in ('tensor_load_ms','inference_ms','matching_ms','processing_ms'):
                totals[key] += audit.get(key,0.)
            times.append(elapsed)
            if args.command == 'mock' and args.realtime:
                time.sleep(max(0.,loop_start+counts['frames']/args.fps-time.monotonic()))
    report = {'module':'SG3','mode':'mock' if pipeline is None else 'recognition',
              'counts':dict(counts),'reasons':dict(reasons),'elapsed_seconds':time.perf_counter()-started,
              'mean_ms':{key:value/max(1,counts['frames']) for key,value in totals.items()},
              'receive_to_publish_ms':{'mean':float(np.mean(times)) if times else 0.,'p95':float(np.percentile(times,95)) if times else 0.,'window_frames':len(times)},
              'config':config.as_dict() if config else None, 'model':embedder.profile if embedder else None,
              'provider':embedder.provider if embedder else None,
              'gallery_digest':gallery.digest if gallery else None, 'scope':'SG-3 processing including JSON/IPC on this host'}
    if args.profile: write_json(args.profile,report)
    print(json.dumps(report,allow_nan=False),file=sys.stderr)
    return 0


def run(args):
    if args.command == 'download-model':
        print(download_model()); return 0
    if args.command == 'mock': return stream_run(args)
    if args.command == 'remove-student':
        print(json.dumps({'deleted_samples':remove_student(args.gallery,args.student_id)})); return 0
    profile = load_profile(args)
    if args.command == 'inspect-gallery':
        gallery = Gallery.load(args.gallery,profile)
        print(json.dumps({'students':gallery.sample_counts,'gallery_digest':gallery.digest,'model':profile},indent=2)); return 0
    config = RecognitionConfig.load(args.config)
    embedder = OnnxEmbedder(args.model,profile,config.threads,backend=config.backend)
    print(f"SG-3 backend={config.backend} provider={embedder.provider}", file=sys.stderr)
    if args.command in ('serve','process'):
        return stream_run(args,config,embedder,Gallery.load(args.gallery,profile))
    rows,tensors,hashes = manifest_tensors(args,profile)
    vectors = embedding_batches(embedder,tensors,config.batch_size)
    if args.command == 'enroll':
        samples = [(r['student_id'],r.get('sample_id',sha),v,sha) for r,v,sha in zip(rows,vectors,hashes)]
        enroll(args.gallery,profile,samples)
        gallery = Gallery.load(args.gallery,profile)
        report = {'module':'SG3','enrolled_manifest_samples':len(samples),'students':gallery.sample_counts,'gallery_digest':gallery.digest,'model':profile}
    else:
        gallery = Gallery.load(args.gallery,profile)
        connection = sqlite3.connect(args.gallery)
        try: enrolled_hashes = {r[0] for r in connection.execute('SELECT source_sha256 FROM samples')}
        finally: connection.close()
        overlap = len(set(hashes)&enrolled_hashes)
        if overlap and not args.allow_enrollment_overlap:
            raise ValueError('Evaluation contains enrollment images; use independent probes or explicitly mark demo overlap')
        labels = [r['student_id'] for r in rows]
        report = calibrate(gallery,vectors,labels,args.target_fpir,config.margin,config.threshold) if args.command=='calibrate' else evaluate(gallery,vectors,labels,config.threshold,config.margin)
        report.update(module='SG3',model=profile,manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),probe_sha256=hashes,enrollment_overlap=overlap)
    report.update(backend=config.backend,provider=embedder.provider)
    if args.report: write_json(args.report,report)
    print(json.dumps(report,indent=2,allow_nan=False))
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return run(args)
    except KeyboardInterrupt:
        print('SG-3 stopped',file=sys.stderr); return 130
    except (ValueError,RuntimeError,OSError,TimeoutError,sqlite3.Error,ValidationError,zmq.ZMQError) as error:
        print(f'SG-3 error: {error}',file=sys.stderr); return 1
