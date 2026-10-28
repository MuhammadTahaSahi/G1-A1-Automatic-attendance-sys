"""Real four-process SG-1 -> SG-2 -> SG-3 -> C++ SG-4 contract verification."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import cv2
import numpy as np
from jsonschema import Draft202012Validator
from sg3_recognition.protocol import validate_input, validate_output

WORKSPACE = Path(__file__).resolve().parents[3]


def endpoint():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        return f'tcp://127.0.0.1:{sock.getsockname()[1]}'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--gallery',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--max-frames',type=int,default=100,help='0 = whole file')
    p.add_argument('--tracker',type=Path,default=WORKSPACE/'build'/('attendance_tracker.exe' if sys.platform=='win32' else 'attendance_tracker'))
    p.add_argument('--sg1-mode',choices=('detect','mock'),default='detect')
    p.add_argument('--boxes',type=Path)
    p.add_argument('--sg2-config',type=Path)
    p.add_argument('--sg3-config',type=Path)
    p.add_argument('--sg4-config',type=Path,default=WORKSPACE/'modules/sg4_tracking/config/default.json')
    p.add_argument('--archive-artifacts',action='store_true')
    p.add_argument('--archive-source-frames',action='store_true',help='Retain bounded original frames for pixel verification')
    p.add_argument('--verify-pixels',action='store_true',help='Independently verify original ROIs, RGB alignment and normalization; requires archived artifacts')
    p.add_argument('--expect-known',action='append',default=[],help='Require this demo ID to be confirmed by SG-4 at least once')
    p.add_argument('--expect-unknown',action='store_true')
    args = p.parse_args()
    if args.verify_pixels and not args.archive_artifacts: p.error('--verify-pixels requires --archive-artifacts')
    if args.max_frames < 0 or not args.tracker.is_file(): p.error('Invalid frame count or missing C++ tracker')
    tracker_sha256=hashlib.sha256(args.tracker.read_bytes()).hexdigest()
    out = args.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    cap = cv2.VideoCapture(str(args.source.resolve()))
    if not cap.isOpened(): raise ValueError('Cannot open pipeline source')
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    expected = min(total,args.max_frames) if args.max_frames else total
    if expected < 1: raise ValueError('Source has no declared frames')
    endpoints = []
    while len(endpoints) < 4:
        value = endpoint()
        if value not in endpoints: endpoints.append(value)
    a,b,c,d = endpoints
    frames,faces = out/'sg1_frames',out/'sg2_faces'
    commands = [
        ('sg4',[str(args.tracker.resolve()),'ipc','--input-pattern','pull','--output-pattern','push','--input-endpoint',c,'--output-endpoint',d,'--max-frames',str(expected),'--config',str(args.sg4_config.resolve()),'--output',str(out/'sg4.jsonl')]),
        ('sg3',[sys.executable,'-m','sg3_recognition','serve','--gallery',str(args.gallery.resolve()),'--input-pattern','pull','--input-endpoint',b,'--publish','--output-pattern','push','--output-endpoint',c,'--artifact-root',str(faces),'--max-frames',str(expected),'--output',str(out/'sg3.jsonl'),'--audit',str(out/'sg3_audit.jsonl'),'--profile',str(out/'sg3_profile.json')]),
        ('sg2',[sys.executable,'-m','sg2_face_quality','serve','--input-pattern','pull','--input-endpoint',a,'--publish','--output-pattern','push','--output-endpoint',b,'--frame-root',str(frames),'--artifact-dir',str(faces),'--max-frames',str(expected),'--output',str(out/'sg2.jsonl'),'--profile',str(out/'sg2_profile.json')]),
        ('sg1',[sys.executable,'-m','sg1_face_detection',args.sg1_mode,'--source',str(args.source.resolve()),'--publish','--pattern','push','--endpoint',a,'--frame-dir',str(frames),'--max-frames',str(expected),'--output',str(out/'sg1.jsonl'),'--profile',str(out/'sg1_profile.json')])]
    if args.sg3_config: commands[1][1].extend(['--config',str(args.sg3_config.resolve())])
    if args.sg2_config: commands[2][1].extend(['--config',str(args.sg2_config.resolve())])
    if args.archive_artifacts: commands[2][1].append('--archive-artifacts')
    if args.archive_source_frames:
        bytes_needed=expected*int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))*int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))*3
        if bytes_needed>512*1024*1024: p.error('Source archive verification is limited to 512 MiB; use a shorter run')
        commands[3][1].extend(['--archive-frames','--max-stored-frames',str(expected),'--max-frame-mb',str(bytes_needed//(1024*1024)+2)])
    if args.boxes: commands[3][1].extend(['--boxes',str(args.boxes.resolve())])
    downstream_schema = json.loads((WORKSPACE/'modules/sg4_tracking/schemas/output.schema.json').read_text())
    validate_tracks = Draft202012Validator(downstream_schema).validate
    fps = cap.get(cv2.CAP_PROP_FPS)
    shape = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(str(out/'pipeline.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,shape)
    if not writer.isOpened(): raise ValueError('Cannot create review video')
    workers,logs,results,confirmed = [],[],[],set()
    start = time.perf_counter()
    try:
        import zmq
        with zmq.Context() as context:
            with context.socket(zmq.PULL) as consumer:
                consumer.setsockopt(zmq.LINGER,0); consumer.connect(d)
                for name,command in commands:
                    log = (out/f'{name}_stderr.log').open('w',encoding='utf-8'); logs.append(log)
                    workers.append(subprocess.Popen(command,stdout=subprocess.DEVNULL,stderr=log,
                        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0))
                received = time.monotonic()
                while len(results) < expected:
                    if not consumer.poll(100):
                        if any(w.poll() is not None and w.returncode != 0 for w in workers): raise RuntimeError(f'Worker failed; see {out}')
                        if time.monotonic()-received > 45: raise TimeoutError(f'Pipeline timeout; see {out}')
                        continue
                    value = consumer.recv_json(); validate_tracks(value)
                    received = time.monotonic()
                    assert value['frame_id'] == len(results),'Missing/reordered output frame'
                    ok,image = cap.read(); assert ok
                    for track in value['tracks']:
                        if track['identity_state']=='confirmed': confirmed.add(track['student_id'])
                        box = track['bbox']; x,y,w,h = [round(box[k]) for k in ('x','y','width','height')]
                        color = (60,220,100) if track['student_id'] else (20,180,240)
                        cv2.rectangle(image,(x,y),(x+w,y+h),color,2)
                        cv2.putText(image,f"T{track['track_id']} {track['student_id'] or 'pending'}",(x,max(15,y-5)),cv2.FONT_HERSHEY_SIMPLEX,.4,color,1)
                    cv2.putText(image,f"SG1 > SG2 > SG3 > SG4 | demo enrollment | frame {len(results)}",(10,25),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
                    writer.write(image)
                    if len(results) in (0,expected//2,expected-1): cv2.imwrite(str(out/f'frame_{len(results):04}.jpg'),image)
                    results.append(value)
                for worker in workers:
                    worker.wait(timeout=20)
                    assert worker.returncode == 0,'Worker failed on completion'
        stages = {}
        for name in ('sg1','sg2','sg3','sg4'):
            stages[name] = [json.loads(line) for line in (out/f'{name}.jsonl').read_text().splitlines()]
            assert len(stages[name]) == expected
        audits = [json.loads(line) for line in (out/'sg3_audit.jsonl').read_text().splitlines()]
        counts = Counter({'faces':0,'accepted':0,'known':0,'unknown':0,'skipped':0})
        pixel_counts=Counter({'original_frames':0,'roi_metrics':0,'aligned_rgb':0,'normalized_tensors':0})
        if args.verify_pixels: cap.set(cv2.CAP_PROP_POS_FRAMES,0)
        for first,second,third,fourth,audit in zip(stages['sg1'],stages['sg2'],stages['sg3'],stages['sg4'],audits):
            original=None
            if args.verify_pixels:
                ok,original=cap.read(); assert ok
                if args.archive_source_frames:
                    np.testing.assert_array_equal(np.load(first['frame']['path'],allow_pickle=False),original)
                    pixel_counts['original_frames']+=1
            validate_input(second); validate_output(third)
            for key in ('stream_id','frame_id','timestamp_ms'): assert first[key] == second[key] == third[key] == fourth[key]
            assert len(first['faces']) == len(second['faces']) == len(third['detections'])
            assert sum(t['observed'] for t in fourth['tracks'])==len(third['detections']),'SG-4 dropped or duplicated current observations'
            assert second['input_status'] == 'ok' and second['input_gap'] == audit['input_gap'] == 0
            for source,quality,recognition,detail in zip(first['faces'],second['faces'],third['detections'],audit['faces']):
                assert source['bbox'] == quality['bbox'] == [recognition['bbox'][k] for k in ('x','y','width','height')]
                assert quality['quality'] == recognition['quality']
                assert detail['face_index'] == quality['face_index']
                counts['faces'] += 1; counts['accepted'] += quality['accepted']; counts[detail['status']] += 1
                if not quality['accepted']: assert recognition['student_id'] is None and recognition['similarity'] == 0 and 'appearance' not in recognition
                if detail['reason']=='tensor_unavailable': raise AssertionError('SG-3 fell behind tensor lease')
                if original is not None:
                    x,y,w,h=quality['roi_bbox']; gray=cv2.cvtColor(original[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY)
                    if quality['metrics']:
                        np.testing.assert_allclose(quality['metrics']['mean_intensity'],gray.mean(),rtol=1e-7)
                        np.testing.assert_allclose(quality['metrics']['blur_variance'],cv2.Laplacian(gray,cv2.CV_64F).var(),rtol=1e-7)
                        pixel_counts['roi_metrics']+=1
                    if quality['accepted']:
                        rgb=np.load(quality['aligned_face']['path'],allow_pickle=False)
                        tensor=np.load(quality['tensor']['path'],allow_pickle=False)
                        n=second['normalization']; size=n['size']
                        aligned=cv2.warpAffine(original,np.asarray(quality['alignment']['matrix']),(size,size),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
                        np.testing.assert_array_equal(rgb,cv2.cvtColor(aligned,cv2.COLOR_BGR2RGB))
                        expected_tensor=((rgb.astype(np.float32)-np.asarray(n['mean'],np.float32))/np.asarray(n['std'],np.float32)).transpose(2,0,1)
                        np.testing.assert_allclose(tensor,expected_tensor,atol=1e-6)
                        assert tensor.dtype==np.float32 and rgb.dtype==np.uint8
                        pixel_counts['aligned_rgb']+=1; pixel_counts['normalized_tensors']+=1
        assert set(args.expect_known).issubset(confirmed),(args.expect_known,confirmed)
        if args.expect_unknown: assert counts['unknown'] > 0,'No unknown match rejection observed'
        profile = json.loads((out/'sg3_profile.json').read_text())
        summary = {'status':'passed','pipeline':'SG1 -> SG2 -> SG3 -> C++ SG4','frames':expected,
                   'counts':dict(counts),'confirmed_demo_ids':sorted(confirmed),'artifacts_archived':args.archive_artifacts,
                   'sg3_receive_to_publish_ms':profile['receive_to_publish_ms'],'elapsed_seconds':time.perf_counter()-start,
                   'checks':['four separate processes','all ordered frames','SG-4 C++ schema/processing','every box/quality passed unchanged','rejected faces still tracked without identity votes','source face indexes in audit','no expired SG-3 tensor loads'],
                   'scope':'Demo enrollment and pipeline correctness; no classroom accuracy/Jetson speed claim'}
        summary['pixel_checks']=dict(pixel_counts)
        summary['tracker_sha256']=tracker_sha256
        summary['checks'].append('every current detection has one observed SG-4 track')
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps(summary,indent=2))
    finally:
        cap.release(); writer.release()
        for worker in workers:
            if worker.poll() is None: worker.terminate()
            try: worker.wait(timeout=5)
            except subprocess.TimeoutExpired: worker.kill(); worker.wait(timeout=5)
        for log in logs: log.close()


if __name__ == '__main__': main()
