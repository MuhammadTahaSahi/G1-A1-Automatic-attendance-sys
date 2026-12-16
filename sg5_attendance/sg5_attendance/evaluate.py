"""Offline SG5 policy replay and independent roll-call scoring."""
import argparse
import csv
import hashlib
import json
import platform
import sqlite3
import time
from dataclasses import asdict
from pathlib import Path
from .engine import AttendanceEngine, Policy, csv_text
from .protocol import parse, roster, MAX_MESSAGE


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "'" + v if isinstance(v, str) and v.lstrip().startswith(('=', '+', '-', '@'))
                             else v for k, v in row.items()})


def read_rows(path, ids, session, scope, manual=False):
    result = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f, strict=True)
        fields = reader.fieldnames or []
        required = {'session_id', 'student_id', 'status'}
        if manual:
            required.add('scope')
        if len(set(fields)) != len(fields) or not required <= set(fields):
            raise ValueError('Invalid or duplicate columns')
        for row in reader:
            key = row['student_id']
            if not manual and key and key.startswith(("'=", "'+", "'-", "'@")) and key[1:] in ids:
                if key in ids:
                    raise ValueError('Ambiguous escaped ID')
                key = key[1:]
            if None in row or None in row.values() or key not in ids or key in result:
                raise ValueError('Malformed row, duplicate or unknown student')
            if row['session_id'] != session or row.get('scope', scope) != scope:
                raise ValueError('Session or scope mismatch')
            if row['status'] not in ('Present', 'Absent') and not (manual and row['status'] == 'Unresolved'):
                raise ValueError('Invalid attendance label')
            result[key] = row
    if set(result) != set(ids):
        raise ValueError('Incomplete roster coverage')
    return result


def compare(auto, truth, out, evidence=None):
    counts = dict(TP=0, TN=0, FP=0, FN=0, excluded=0)
    rows = []
    for key, a in auto.items():
        actual, predicted = truth[key]['status'], a['status']
        code = ('excluded' if actual == 'Unresolved' else
                ('T' if actual == predicted else 'F') + ('P' if predicted == 'Present' else 'N'))
        counts[code] += 1
        rows.append(dict(student_id=key, automatic=predicted, manual=actual, outcome=code,
                         cause='unknown' if code in ('FP', 'FN', 'excluded') else '',
                         **{k: a.get(k, '') for k in ('qualifying_frames','average_confidence',
                            'first_seen_ms','last_seen_ms','track_segments','best_streak_frames',
                            'best_streak_duration_ms','session_state')},
                         diagnostics=json.dumps((evidence or {}).get(key, []))))
    tp, tn, fp, fn = (counts[k] for k in ('TP','TN','FP','FN'))
    n = tp+tn+fp+fn

    def ratio(a, b):
        return a/b if b else None

    counts.update(evaluated=n, accuracy=ratio(tp+tn,n), precision=ratio(tp,tp+fp),
                  recall=ratio(tp,tp+fn), specificity=ratio(tn,tn+fp),
                  F1=ratio(2*tp,2*tp+fp+fn))
    write_csv(out/'comparison.csv', rows)
    return counts


def replay(path, ids, policy, out, sid):
    engine = AttendanceEngine(out/'run.sqlite', ids, policy=policy, session_id=sid)
    resets = dict.fromkeys(ids, 0)
    elapsed = duplicates = frames = 0
    digest = hashlib.sha256()
    try:
        with path.open('rb') as source:
            while line := source.readline(MAX_MESSAGE+1):
                digest.update(line)
                message = parse(line)
                before = {k:v['streak_frames'] for k,v in engine.students.items()}
                start = time.perf_counter_ns()
                changed = engine.ingest(message)
                elapsed += time.perf_counter_ns()-start
                if not changed:
                    duplicates += 1
                    continue
                frames += 1
                for k, old in before.items():
                    if old and engine.students[k]['streak_frames'] <= old:
                        resets[k] += 1
        if not frames:
            raise ValueError('Empty replay')
        engine.finalize()
        snap = engine.snapshot()
    finally:
        engine.close()
    (out/'automatic.csv').write_text(csv_text(snap), encoding='utf-8', newline='')
    rows = [dict(**r, resets=resets[r['student_id']]) for r in snap['attendance']]
    write_csv(out/'evidence.csv', rows)
    return dict(session=sid, frames=frames, retransmissions_ignored=duplicates,
                mean_ingest_ms=elapsed/1e6/(frames+duplicates), policy=asdict(policy),
                stream_sha256=digest.hexdigest(), students=rows,
                unique_rows=len(rows)==len({r['student_id'] for r in rows})==len(ids))


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(65536), b''):
            checksum.update(block)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('roster','manual','primary','backup','output','evidence'):
        parser.add_argument('--'+key, type=Path, required=key in ('roster','output'))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--tracks', type=Path)
    group.add_argument('--automatic', type=Path)
    for key in ('session','scope','kind'):
        parser.add_argument('--'+key, required=True)
    a = parser.parse_args()
    if not all(v.strip() for v in (a.session,a.scope,a.kind)):
        parser.error('Nonempty session, scope and data description required')
    if a.tracks and not (a.primary and a.backup):
        parser.error('Replay requires both policy files')
    ids = roster(parse(a.roster.read_bytes()))
    truth = read_rows(a.manual, ids, a.session, a.scope, True) if a.manual else None
    evidence = parse(a.evidence.read_bytes()) if a.evidence else {}
    if not isinstance(evidence,dict) or set(evidence)-set(ids):
        parser.error('Evidence must be keyed by roster ID')
    report = dict(session=a.session, scope=a.scope, kind=a.kind, platform=platform.platform(),
                  python=platform.python_version(), sqlite=sqlite3.sqlite_version,
                  hashes={k:digest(v)
                          for k,v in vars(a).items() if isinstance(v,Path) and k!='output'})
    out = a.output
    out.mkdir(parents=True, exist_ok=False)
    lines = ['# '+a.kind, '', a.session+' / '+a.scope, '',
             'Ingest wall time includes SQLite commits on CPU. Undefined ratios are null.']
    if a.tracks:
        decisions = []
        for label in ('primary','backup'):
            folder = out/label
            folder.mkdir()
            policy = Policy(**parse(getattr(a,label).read_bytes()))
            run = replay(a.tracks,ids,policy,folder,a.session+'-'+label)
            if run['stream_sha256'] != report['hashes']['tracks']:
                raise ValueError('Replay changed')
            report[label] = run
            automatic = {r['student_id']:r for r in run['students']}
            for row in automatic.values():
                row['session_state'] = 'completed'
            decisions.append(automatic)
            lines += ['', '## '+label, str(sum(r['present'] for r in automatic.values()))+
                      ' Present. Mean ingest %.4f ms. Ignored retransmissions: %d.' %
                      (run['mean_ingest_ms'],run['retransmissions_ignored'])]
            if truth:
                run['metrics'] = compare(automatic,truth,folder,evidence)
        diff = [dict(student_id=k, primary=decisions[0][k]['status'],
                     backup=decisions[1][k]['status']) for k in ids]
        write_csv(out/'policies.csv',diff)
        report['disagreements'] = [r for r in diff if r['primary'] != r['backup']]
        lines += ['', 'Policy disagreements: '+str(len(report['disagreements']))]
    else:
        if not truth:
            parser.error('--automatic requires --manual')
        report['metrics'] = compare(read_rows(a.automatic,ids,a.session,a.scope),truth,out,evidence)
    for label in ('primary','backup','manual'):
        metrics = report.get(label,report if label=='manual' else {}).get('metrics')
        if metrics:
            lines += ['', '## '+label+' comparison', '|Manual / automatic|Present|Absent|',
                      '|---|---:|---:|','|Present|{TP}|{FN}|'.format(**metrics),
                      '|Absent|{FP}|{TN}|'.format(**metrics),'',json.dumps(metrics)]
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
