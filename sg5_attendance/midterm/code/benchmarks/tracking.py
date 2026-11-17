"""SG4 black-box experiments on real pedestrian annotations (never face GT).

Oracle/noisy-oracle detections are controlled association tests, not detector
results. Public detections use the benchmark's supplied detector outputs.
TrackEval handles MOT distractors and computes HOTA, CLEAR and identity metrics.
"""
import argparse
import configparser
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import numpy as np

# This pinned official evaluator predates NumPy 1.24. Restore only its removed
# scalar aliases in this benchmark process; no algorithm/source changes.
vars(np).setdefault('float', float)
vars(np).setdefault('int', int)

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'benchmarks'
sys.path.insert(0, str(HERE / 'vendor/TrackEval'))
import trackeval
from scipy.optimize import linear_sum_assignment


def prediction_error(gt, outputs):
    """Score injected eight-frame gaps against annotations using past ID matches.

No identity is sent to SG4. Ground-truth IDs are used only in this evaluator.
Report both prediction availability and conditional error, because missing
tracks must not make a fragmenting tracker appear more accurate.
"""
    from trackeval.datasets._base_dataset import _BaseDataset
    people = gt[(gt[:,6] != 0) & (gt[:,7] == 1)]
    ownership, errors = {}, []
    eligible = unavailable = uninitialized = unexpectedly_observed = 0
    for frame,output in enumerate(outputs,1):
        truth = people[people[:,0] == frame]
        withheld = np.array([frame > 30 and (frame+int(r[1])*13)%90 < 8 for r in truth],bool)
        indexed = {t['track_id']:t for t in output['tracks']}
        for row in truth[withheld]:
            identity = int(row[1])
            if identity not in ownership:
                uninitialized += 1
                continue
            eligible += 1
            t = indexed.get(ownership[identity])
            if t is None:
                unavailable += 1
                continue
            if t['observed']:
                unexpectedly_observed += 1
                continue
            b = t['bbox']
            error = np.hypot(b['x']+b['width']/2-row[2]-row[4]/2,
                             b['y']+b['height']/2-row[3]-row[5]/2)
            errors.append(float(error / row[5]))
        observed = [t for t in output['tracks'] if t['observed']]
        visible = truth[~withheld]
        if len(visible) and observed:
            boxes = np.array([[t['bbox'][k] for k in ('x','y','width','height')] for t in observed])
            iou = _BaseDataset._calculate_box_ious(visible[:,2:6],boxes,box_format='xywh')
            gi,ti = linear_sum_assignment(-iou)
            for g,t in zip(gi,ti):
                if iou[g,t] >= .5:
                    ownership[int(visible[g,1])] = observed[t]['track_id']
    return dict(eligible_withheld_boxes=eligible,uninitialized_withheld_boxes=uninitialized,
                predictions_available=len(errors),missing_predictions=unavailable,
                unexpectedly_observed=unexpectedly_observed,
                availability=len(errors)/eligible if eligible else None,
                center_error_rmse_in_gt_heights=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                center_error_p95_in_gt_heights=float(np.percentile(errors,95)) if errors else None,
                scope='Injected gaps; past IoU>=0.5 ID mapping; conditional errors with separate availability')


def read_mot(benchmark, sequence):
    with zipfile.ZipFile(HERE / f'data/{benchmark}Labels.zip') as archive:
        candidates = [n for n in archive.namelist() if n.endswith(f'train/{sequence}/seqinfo.ini')]
        if len(candidates) != 1:
            raise ValueError('Sequence metadata missing or ambiguous')
        base = candidates[0].removesuffix('seqinfo.ini')
        config = configparser.ConfigParser()
        config.read_string(archive.read(candidates[0]).decode())
        meta = dict(config['Sequence'])
        def table(name):
            return np.asarray([[float(v) for v in line.split(',')] for line in
                               archive.read(base + name).decode().splitlines() if line.strip()])
        return meta, table('gt/gt.txt'), table('det/det.txt')


def window(rows, start, length):
    result = rows[(rows[:, 0] >= start) & (rows[:, 0] < start + length)].copy()
    result[:, 0] -= start - 1
    return result


def messages(gt, detections, fps, length, scenario, seed=20261004):
    rng = np.random.default_rng(seed)
    rows, omitted = [], 0
    pedestrians = gt[(gt[:, 6] != 0) & (gt[:, 7] == 1)]
    for frame in range(1, length + 1):
        if scenario == 'public':
            observed = detections[detections[:, 0] == frame]
        else:
            observed = pedestrians[pedestrians[:, 0] == frame]
        boxes = []
        for row in observed:
            b = row[2:6].copy()
            if scenario == 'stress':
                # Eight-frame gaps staggered by target; ID is used to inject
                # repeatable test faults only, then discarded before SG4.
                if frame > 30 and (frame + int(row[1]) * 13) % 90 < 8:
                    omitted += 1
                    continue
                b[:2] += rng.normal(0, .02, 2) * b[2:]
                b[2:] = np.maximum(1, b[2:] * (1 + rng.normal(0, .015, 2)))
            boxes.append(dict(bbox=dict(zip(('x','y','width','height'), map(float, b))),
                              quality=1., student_id=None, similarity=0.))
        rng.shuffle(boxes)  # Stable input ordering must not reveal target IDs.
        rows.append(dict(schema_version=1, stream_id='pedestrian-motion-benchmark',
                         frame_id=frame-1, timestamp_ms=round((frame-1)*1000/fps), detections=boxes))
    return rows, omitted


def replay(binary, inputs, directory, config=None):
    directory.mkdir(parents=True, exist_ok=True)
    incoming, outgoing = directory/'input.jsonl', directory/'output.jsonl'
    with incoming.open('w', encoding='utf-8') as f:
        for row in inputs:
            f.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
    command = [str(binary), 'replay', '--input', str(incoming), '--output', str(outgoing)]
    if config:
        config_path = directory/'config.json'
        config_path.write_text(json.dumps(config), encoding='utf-8')
        command += ['--config', str(config_path)]
    started = time.perf_counter()
    run = subprocess.run(command, capture_output=True, text=True, timeout=240,
                         creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0)
    (directory/'stderr.log').write_text(run.stderr, encoding='utf-8')
    if run.returncode:
        raise RuntimeError(run.stderr.strip())
    outputs = [json.loads(line) for line in outgoing.read_text().splitlines()]
    assert len(outputs) == len(inputs)
    deleted = set()
    for source, output in zip(inputs, outputs):
        assert all(source[key] == output[key] for key in ('frame_id','timestamp_ms','stream_id'))
        ids = [t['track_id'] for t in output['tracks']]
        assert len(ids) == len(set(ids)) and not deleted.intersection(ids)
        assert all(t['student_id'] is None and t['confidence'] == 0 for t in output['tracks'])
        assert sum(t['observed'] for t in output['tracks']) == len(source['detections'])
        assert not set(ids).intersection(output['deleted_track_ids'])
        deleted.update(output['deleted_track_ids'])
    return outputs, time.perf_counter()-started


def score(gt, outputs, directory, benchmark):
    sequence = 'local-window'
    gt_dir = directory/'metric_gt'/sequence/'gt'
    tracker_dir = directory/'metric_tracks'/'SG4'/'data'
    gt_dir.mkdir(parents=True, exist_ok=True)
    tracker_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(gt_dir/'gt.txt', gt, delimiter=',', fmt='%.8f')
    records = []
    for frame, output in enumerate(outputs, 1):
        for t in output['tracks']:
            # Lost predictions are NOT counted as observations, just as in SG5.
            if not t['observed']:
                continue
            b = t['bbox']
            records.append([frame,t['track_id'],b['x'],b['y'],b['width'],b['height'],1,-1,-1,-1])
    np.savetxt(tracker_dir/f'{sequence}.txt', np.asarray(records).reshape(-1,10), delimiter=',', fmt='%.8f')
    ds = trackeval.datasets.MotChallenge2DBox(dict(
        GT_FOLDER=str(directory/'metric_gt'), TRACKERS_FOLDER=str(directory/'metric_tracks'),
        TRACKERS_TO_EVAL=['SG4'], BENCHMARK=benchmark, SPLIT_TO_EVAL='train',
        SKIP_SPLIT_FOL=True, SEQ_INFO={sequence:len(outputs)}, PRINT_CONFIG=False, DO_PREPROC=True))
    raw = ds.get_raw_seq_data('SG4', sequence)
    data = ds.get_preprocessed_seq_data(raw, 'pedestrian')
    metrics = {}
    for metric in [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR({'PRINT_CONFIG':False}),
                   trackeval.metrics.Identity({'PRINT_CONFIG':False})]:
        result = metric.eval_sequence(data)
        metrics[metric.get_name()] = {key: value.tolist() if isinstance(value, np.ndarray)
                                    else value.item() if isinstance(value, np.generic) else value
                                    for key,value in result.items()}
    c, i, h = metrics['CLEAR'], metrics['Identity'], metrics['HOTA']
    return dict(HOTA=float(np.mean(h['HOTA'])), MOTA=c['MOTA'], IDF1=i['IDF1'],
                ID_switches=c['IDSW'], fragments=c['Frag'], precision=c['CLR_Pr'], recall=c['CLR_Re'],
                evaluated_gt_boxes=data['num_gt_dets'], raw_metrics=metrics)


CASES = [
    ('MOT16','MOT16-09',1,525,'development'),
    ('MOT20','MOT20-01',1,429,'development'),
    ('MOT16','MOT16-05',1,837,'held_out'),
    ('MOT16','MOT16-11',301,300,'held_out'),
    ('MOT20','MOT20-03',501,300,'held_out'),
    ('MOT20','MOT20-05',1501,180,'capacity_stress'),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=ROOT/'build/attendance_tracker.exe')
    parser.add_argument('--tag', default='baseline')
    parser.add_argument('--scenarios', nargs='+', choices=['oracle','stress','public'], default=['oracle','stress','public'])
    parser.add_argument('--cases', nargs='+', help='Specific sequence names; default runs the full local suite')
    parser.add_argument('--config', type=Path)
    args = parser.parse_args()
    root = HERE/'output'/args.tag/'tracking'
    root.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text()) if args.config else None
    results = []
    for benchmark,seq,start,length,role in CASES:
        if args.cases and seq not in args.cases:
            continue
        meta, gt, det = read_mot(benchmark,seq)
        fps = float(meta['framerate'])
        gt, det = window(gt,start,length), window(det,start,length)
        # DPM scores are logits; MOT20's detector scores are probabilities.
        cutoff = 0. if benchmark == 'MOT16' else .5
        det = det[det[:,6] >= cutoff]
        for scenario in args.scenarios:
            inputs, omitted = messages(gt,det,fps,length,scenario)
            peak = max(len(f['detections']) for f in inputs)
            directory = root/f'{seq}-{scenario}'
            record = dict(dataset=benchmark,sequence=seq,start_frame=start,frames=length,fps=fps,
                          resolution=[int(meta['imwidth']),int(meta['imheight'])], role=role,
                          scenario=scenario, supplied_detector_cutoff=cutoff if scenario=='public' else None,
                          detections=sum(len(f['detections']) for f in inputs),peak_detections=peak,
                          withheld_detections=omitted, identities_and_appearance_supplied=False)
            # Capacity failures are explicit. This optional research profile
            # changes size limits only and is not silently installed in the app.
            effective = dict(config or {})
            if peak > effective.get('max_detections',256):
                record['default_capacity_exceeded'] = True
                effective.update(max_detections=512,max_tracks=768)
            print(f'Running {seq} {scenario}: {length} frames, peak {peak}',flush=True)
            outputs, elapsed = replay(args.binary.resolve(),inputs,directory,effective or None)
            record.update(score(gt,outputs,directory,benchmark))
            if scenario == 'stress':
                record['prediction'] = prediction_error(gt,outputs)
            stage = [f['processing_ms'] for f in outputs]
            record.update(elapsed_seconds=elapsed, native_mean_ms=float(np.mean(stage)),
                          native_p95_ms=float(np.percentile(stage,95)), config=effective)
            results.append(record)
            (root/'report.json').write_text(json.dumps(dict(
                scope='Local pedestrian motion/association experiments; no face detector or student accuracy claim',
                binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(),
                trackeval_commit='12c8791b303e0a0b50f753af204249e622d0281a',results=results),indent=2),encoding='utf-8')
            print(json.dumps({k:record[k] for k in ('sequence','scenario','MOTA','IDF1','ID_switches','native_p95_ms')}),flush=True)


if __name__ == '__main__':
    main()
