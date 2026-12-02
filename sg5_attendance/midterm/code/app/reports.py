"""A bounded diagnostic archive with an explicit artifact allowlist."""
import base64
import io
import json
from pathlib import Path
import zipfile
from .common import read_json
from sg5_attendance.engine import csv_text


def test_report(config,attendance):
    root=Path(config['workspace']).resolve()
    buffer=io.BytesIO()
    total=0
    def add(archive,name,data):
        nonlocal total
        total+=len(data)
        if total>64*1024*1024:
            raise ValueError('Test report exceeds 64 MiB; inspect the local session folder')
        archive.writestr(name,data)
    with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ('config.json','status.json','diagnostic_manifest.json','last_snapshot.png','last_snapshot.json',
                     'observations-0.jsonl','observations-1.jsonl','observations-2.jsonl','observations-3.jsonl'):
            path=(root/name).resolve()
            if path.is_relative_to(root) and path.is_file():
                if path.stat().st_size>16*1024*1024:
                    raise ValueError('Diagnostic artifact exceeds the report quota')
                add(archive,name,path.read_bytes())
        if attendance:
            add(archive,'attendance.json',json.dumps(attendance,ensure_ascii=False,allow_nan=False).encode('utf-8'))
            add(archive,'attendance.csv',csv_text(attendance).encode('utf-8-sig'))
        preview=read_json(root/'preview.json')
        if preview:
            pixels=preview.pop('jpeg')
            add(archive,'last-frame.jpg',base64.b64decode(pixels,validate=True))
            add(archive,'last-frame.json',json.dumps(preview,ensure_ascii=False,allow_nan=False).encode('utf-8'))
        add(archive,'README.txt',b'Classroom test report: source timestamps are elapsed milliseconds.\n'
            b'Observation logs rotate at 32 MiB; the manifest lists retained frame ranges.\n'
            b'Frame counts and confidence are pipeline evidence, not measured accuracy.\n'
            b'Compare with your manually counted faces and attendance before judging accuracy.\n'
            b'This archive includes student display names and a recent source image.\n')
    return buffer.getvalue()
