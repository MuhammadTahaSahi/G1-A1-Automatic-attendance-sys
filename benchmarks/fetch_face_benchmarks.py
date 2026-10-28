"""Download checksum-recorded WIDER/LFW and public Kaggle face fixtures.

No account credentials or student data are sent. Archives remain compressed.
LFW's hash is published in scikit-learn's official dataset loader.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tarfile
import urllib.request
import zipfile

DATA = Path(__file__).resolve().parent / 'data'
SOURCES = {
    'WIDER_val.zip': ('https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_val.zip', None),
    'wider_face_split.zip': ('https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/wider_face_split.zip', None),
    'lfw.tgz': ('https://ndownloader.figshare.com/files/5976018', '055f7d9c632d7370e6fb4afc7468d40f970c34a80d4c6f50ffec63f5a8d536c0'),
    'kaggle_attendance.zip': ('https://www.kaggle.com/api/v1/datasets/download/msriram10/face-recognition-attendance', None),
    'kaggle_attendance_metadata.json': ('https://www.kaggle.com/api/v1/datasets/view/msriram10/face-recognition-attendance', None),
    'kaggle_svm.zip': ('https://www.kaggle.com/api/v1/datasets/download/huzaifa10/face-recognition-attendance-system-using-svm', None),
    'kaggle_svm_metadata.json': ('https://www.kaggle.com/api/v1/datasets/view/huzaifa10/face-recognition-attendance-system-using-svm', None),
}


def fetch(item):
    name, (url, expected) = item
    path = DATA / name
    partial = path.with_suffix(path.suffix + '.part')
    try:
        if not path.exists():
            request = urllib.request.Request(url, headers={'User-Agent': 'Attendance-Research-Benchmark/1.0'})
            with urllib.request.urlopen(request, timeout=60) as response, partial.open('wb') as out:
                if 'text/html' in response.headers.get('Content-Type', ''):
                    raise ValueError('Received a login/web page instead of a dataset')
                size = 0
                while block := response.read(1024*1024):
                    size += len(block)
                    if size > 512*1024*1024:
                        raise ValueError('Artifact exceeds 512 MiB limit')
                    out.write(block)
            partial.replace(path)
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if expected and digest != expected:
            raise ValueError('Published checksum mismatch')
        if name.endswith('.zip'):
            with zipfile.ZipFile(path) as archive:
                if archive.testzip() is not None:
                    raise ValueError('Corrupt ZIP member')
        elif name.endswith('.tgz'):
            with tarfile.open(path, 'r:gz') as archive:
                if not archive.getmembers():
                    raise ValueError('Empty TAR archive')
        elif name.endswith('.json'):
            json.loads(path.read_bytes())
        print(f'{name}: {path.stat().st_size:,} bytes, verified', flush=True)
        return dict(file=name,url=url,bytes=path.stat().st_size,sha256=digest,
                    expected_sha256=expected,status='downloaded')
    except Exception as error:
        partial.unlink(missing_ok=True)
        print(f'{name}: unavailable ({error})', flush=True)
        return dict(file=name,url=url,status='unavailable',error=str(error))


if __name__ == '__main__':
    DATA.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(fetch,SOURCES.items()))
    (DATA/'face_sources.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    print('Manifest: '+str(DATA/'face_sources.json'))
