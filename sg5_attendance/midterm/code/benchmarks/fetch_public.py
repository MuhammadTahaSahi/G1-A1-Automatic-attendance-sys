"""Download public benchmark artifacts, never gated SCface or private galleries.

Archives stay compressed. Consumers read only the required members. Every
successful download is recorded with its original URL, size and SHA-256.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request
import ssl
import os
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
TRACKEVAL_COMMIT = '12c8791b303e0a0b50f753af204249e622d0281a'
SOURCES = {
    'MOT16Labels.zip': 'https://motchallenge.net/data/MOT16Labels.zip',
    'MOT20Labels.zip': 'https://motchallenge.net/data/MOT20Labels.zip',
    'TrackEval.zip': f'https://codeload.github.com/JonathonLuiten/TrackEval/zip/{TRACKEVAL_COMMIT}',
    'instances_txt.zip': 'https://www.vision.rwth-aachen.de/media/resource_files/instances_txt.zip',
    'FER2013.zip': 'https://www.kaggle.com/api/v1/datasets/download/msambare/fer2013',
    'mathworks_ball.zip': 'https://www.mathworks.com/matlabcentral/mlc-downloads/downloads/submissions/42257/versions/1/download/zip',
}
for name in ['frontal', 'F', *[f'{d}{i}' for d in 'LR' for i in range(1, 5)],
             *[f'cam{c}_{d}' for c in range(1, 8) for d in range(1, 4)], 'cam8']:
    SOURCES[f'scface_public/001_{name}.jpg'] = f'https://www.scface.org/examples/001_{name}.jpg'


def fetch(item):
    name, url = item
    path = DATA / name
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not path.exists():
            temporary = path.with_suffix('.part')
            context = ssl.create_default_context()
            # Honor Windows trusted intermediates as trust anchors; verification
            # remains enabled. Some academic servers omit part of their chain.
            context.verify_flags |= getattr(ssl, 'VERIFY_X509_PARTIAL_CHAIN', 0)
            request = urllib.request.Request(url, headers={'User-Agent': 'Attendance-Research-Benchmark/1.0'})
            try:
                with urllib.request.urlopen(request, timeout=45, context=context) as response, temporary.open('wb') as out:
                    if 'text/html' in response.headers.get('Content-Type', ''):
                        raise ValueError('Received a web/login page instead of data')
                    total = 0
                    while block := response.read(1024 * 1024):
                        total += len(block)
                        if total > 512 * 1024 * 1024:
                            raise ValueError('Download exceeds the explicit 512 MiB artifact limit')
                        out.write(block)
            except urllib.error.URLError as error:
                if os.name != 'nt' or not isinstance(error.reason,ssl.SSLCertVerificationError):
                    raise
                subprocess.run(['powershell','-NoProfile','-File',str(ROOT/'fetch_verified_windows.ps1'),
                                '-Uri',url,'-OutFile',str(temporary)],check=True,capture_output=True,timeout=100)
                if temporary.stat().st_size > 512 * 1024 * 1024:
                    raise ValueError('Download exceeds the explicit 512 MiB artifact limit')
            if name.endswith('.zip'):
                if not zipfile.is_zipfile(temporary):
                    raise ValueError('Invalid ZIP archive')
            else:
                import cv2
                if cv2.imread(str(temporary)) is None:
                    raise ValueError('Invalid image')
            temporary.replace(path)
        return {'file': name, 'url': url, 'bytes': path.stat().st_size,
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'status': 'downloaded'}
    except Exception as error:
        path.with_suffix('.part').unlink(missing_ok=True)
        return {'file': name, 'url': url, 'status': 'unavailable', 'error': str(error)}


if __name__ == '__main__':
    DATA.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(fetch, SOURCES.items()))
    (DATA / 'sources.json').write_text(json.dumps({'trackeval_commit': TRACKEVAL_COMMIT, 'artifacts': results}, indent=2), encoding='utf-8')
    if (DATA/'TrackEval.zip').exists():
        destination = (ROOT/'vendor/TrackEval').resolve()
        with zipfile.ZipFile(DATA/'TrackEval.zip') as archive:
            prefix = f'TrackEval-{TRACKEVAL_COMMIT}/'
            for info in archive.infolist():
                if info.is_dir():
                    continue
                if not info.filename.startswith(prefix):
                    raise ValueError('Unexpected TrackEval archive root')
                target = (destination/info.filename[len(prefix):]).resolve()
                if not target.is_relative_to(destination):
                    raise ValueError('Unsafe archive member')
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(archive.read(info))
    print(json.dumps({'downloaded':sum(r['status']=='downloaded' for r in results),
                      'unavailable':[r for r in results if r['status']!='downloaded'],
                      'manifest':str(DATA/'sources.json')},indent=2))
