"""Loopback-only testing UI; each model run is a supervised worker process."""
import argparse
import base64
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse, parse_qs
import uuid
from .common import ROOT, DATA, atomic_json, read_json
from .trackers import DEFAULT_TRACKER, validate_tracker, tracker_config
from .models import recognizer_of, tracker_for_recognizer
from .quality_profiles import DEFAULT_QUALITY_PROFILE, quality_config
from sg5_attendance import AttendanceEngine, Policy
from sg5_attendance.engine import csv_text, read_session

FRONTEND = ROOT/'app/frontend/dist'


class Controller:
    def __init__(self):
        self.lock = threading.RLock()
        self.worker = None
        self.worker_finished = threading.Event()
        self.worker_finished.set()
        self.job = None
        self.library = read_json(DATA/'active_library.json')
        self.latest = read_json(DATA/'latest_session.json')
        self.import_status = None
        self.camera_check = None
        DATA.mkdir(parents=True, exist_ok=True)
        if not self.library:
            # New checkouts start without enrollment. Do not silently recreate
            # the retired portrait demo; import labeled student photos instead.
            self.library = dict(source_folder='', gallery='', gallery_digest='',
                                roster={}, students=0, photo_counts={})
        if self.latest:
            workspace = Path(self.latest['workspace'])
            status = read_json(workspace/'status.json', {})
            if status.get('state') in ('starting','running','stopping'):
                self.recover_interrupted(self.latest)
                status.update(state='interrupted', error='The app closed during this session. Start a new session.')
                atomic_json(workspace/'status.json', status)
        # Older galleries already have per-student import counts. Expose those
        # as guidance without rewriting the user's gallery or enrollment data.
        if 'photo_counts' not in self.library and self.library.get('report'):
            counts = read_json(Path(self.library['report']),{}).get('students',{})
            if counts and set(counts)==set(self.library['roster']) and all(type(n) is int and n>0 for n in counts.values()):
                self.library = dict(self.library,photo_counts=counts)

    def recover_interrupted(self, config):
        try:
            engine = AttendanceEngine(config['database'], session_id=config['session_id'], resume=True)
            engine.finalize('interrupted')
            engine.close()
        except ValueError:
            pass

    def busy(self):
        # Gallery/session publication belongs to the job, including the brief
        # interval after the process exits but before its result is published.
        return self.worker is not None and not self.worker_finished.is_set()

    def state(self):
        from .detectors import DEFAULT_DETECTOR
        with self.lock:
            status = read_json(Path(self.latest['workspace'])/'status.json', {}) if self.latest else {}
            attendance = None
            if self.latest and Path(self.latest['database']).exists():
                try:
                    attendance = read_session(self.latest['database'], self.latest['session_id'])
                except ValueError:
                    pass
            imported = read_json(Path(self.job['workspace'])/'status.json', {}) if self.job and self.job['mode'] == 'import' else self.import_status
            camera_check = read_json(Path(self.job['workspace'])/'status.json', {}) if self.job and self.job['mode']=='probe' else self.camera_check
            context = self.preview_context()
            return dict(library=self.library, session=self.latest, status=status, attendance=attendance,
                        busy=self.busy(), job_mode=self.job['mode'] if self.busy() else None,
                        importing=imported, camera_check=camera_check, preview_context=context,
                         defaults=dict(photo_folder='', detector=DEFAULT_DETECTOR,tracker=DEFAULT_TRACKER,quality_profile=DEFAULT_QUALITY_PROFILE,camera_backend='auto',
                        camera_backends=['auto','dshow','msmf'] if os.name=='nt' else ['auto'],
                        policy=dict(min_frames=60,min_duration_ms=3000,min_confidence=.8)),
                        settings=read_json(DATA/'settings.json', {}))

    def preview_context(self):
        if self.job and self.job['mode']=='probe':
            return dict(key=self.job['config']['context'],type='probe',workspace=self.job['workspace'])
        if self.latest:
            return dict(key=self.latest['session_id'],type='session',workspace=self.latest['workspace'])
        return None

    def preview_frame(self,context,after):
        with self.lock:
            selected=self.preview_context()
            if not selected or selected['key']!=context:
                return None
            bundle=read_json(Path(selected['workspace'])/'preview.json')
            if not bundle or bundle.get('context')!=context:
                # Valid current session, waiting for its first coherent frame.
                # Return HTTP 204, not a failed resource on every startup poll.
                return {}
            return {} if bundle['frame_id']==after else bundle

    def settings(self,**values):
        settings=read_json(DATA/'settings.json',{})
        settings.update(values)
        atomic_json(DATA/'settings.json',settings)

    def update_roster(self,value):
        from sg5_attendance.protocol import roster
        with self.lock:
            if self.busy():
                raise ValueError('Stop the active task before editing student names')
            if not isinstance(value,dict) or set(value)!={'roster'}:
                raise ValueError('A roster of student IDs and names is required')
            names=roster(value['roster'])
            if set(names)!=set(self.library['roster']):
                raise ValueError('Names must use exactly the enrolled student IDs')
            library=copy.deepcopy(self.library)
            library['roster']=names
            atomic_json(DATA/'active_library.json',library)
            self.library=library

    def check_camera(self,value):
        with self.lock:
            if self.busy():
                raise ValueError('Stop the active task before checking a camera')
            if not isinstance(value,dict) or not {'camera','camera_resolution'}<=set(value) or set(value)-{'camera','camera_resolution','camera_backend'}:
                raise ValueError('Choose a camera index and resolution')
            self.validate_camera(value)
            value=dict(value,camera_backend=value.get('camera_backend','auto'))
            context=uuid.uuid4().hex
            self.camera_check=dict(state='starting')
            self.spawn('probe',dict(**value,context=context),DATA/'camera_checks'/context)
            self.settings(camera=value['camera'],camera_resolution=value['camera_resolution'],camera_backend=value['camera_backend'])

    @staticmethod
    def validate_camera(value):
        from .capture import validate_backend
        if type(value['camera']) is not int or not 0<=value['camera']<=10:
            raise ValueError('Camera index must be 0..10')
        if value.get('camera_resolution','1920x1080') not in ('1920x1080','1280x720','640x480'):
            raise ValueError('Choose a supported camera resolution')
        validate_backend(value.get('camera_backend','auto'))

    def report(self):
        from .reports import test_report
        with self.lock:
            if self.busy():
                raise ValueError('Stop and save the session before downloading its test report')
            if not self.latest:
                raise ValueError('Run a session first')
            attendance=read_session(self.latest['database'],self.latest['session_id'])
            return test_report(self.latest,attendance)

    def snapshot(self,value):
        from .snapshots import save_snapshot
        with self.lock:
            selected=self.preview_context()
            if not selected:
                raise ValueError('Start a session or check a camera first')
            preview=read_json(Path(selected['workspace'])/'preview.json')
            if not preview:
                raise ValueError('Wait for a preview frame first')
            return save_snapshot(selected['workspace'],value,preview)

    def snapshot_file(self,context):
        with self.lock:
            selected=self.preview_context()
            if not selected or selected['key']!=context:
                raise ValueError('Snapshot source changed; save another snapshot')
            return (Path(selected['workspace'])/'last_snapshot.png').read_bytes()

    def spawn(self, mode, config, workspace):
        workspace.mkdir(parents=True, exist_ok=True)
        config_path = workspace/'config.json'
        atomic_json(config_path, config)
        log = (workspace/'worker.log').open('w', encoding='utf-8')
        try:
            worker = subprocess.Popen([sys.executable, '-m', 'app.worker', mode, '--config', str(config_path), '--workspace', str(workspace)],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        finally:
            log.close()
        self.worker = worker
        self.worker_finished.clear()
        self.job = dict(mode=mode, workspace=str(workspace), config=config)
        threading.Thread(target=self.monitor, args=(worker, dict(self.job)), daemon=True).start()

    def monitor(self, process, job):
        workspace = Path(job['workspace'])
        stop_started = None
        probe_started = time.monotonic()
        while process.poll() is None:
            if job['mode']=='probe' and time.monotonic()-probe_started>15:
                process.kill()
                process.wait()
                atomic_json(workspace/'status.json',dict(state='failed',frames=0,error='Camera check timed out. Check the connection or try another camera index.'))
                break
            if job['mode']=='run' and job['config']['source_type']=='webcam':
                status=read_json(workspace/'status.json',{})
                if status.get('phase')=='opening_camera' and round(time.time()*1000)-status.get('updated_unix_ms',0)>15000:
                    process.kill()
                    process.wait()
                    pid=status.get('tracker_pid')
                    if pid:
                        try:os.kill(pid,15)
                        except OSError:pass
                    status.update(state='interrupted',error='Camera startup timed out. Close Windows Camera/other camera apps and try DirectShow or another camera index.')
                    atomic_json(workspace/'status.json',status)
                    self.recover_interrupted(job['config'])
                    break
            if (workspace/'stop').exists():
                stop_started = stop_started or time.monotonic()
                if time.monotonic()-stop_started > 20:
                    status = read_json(workspace/'status.json', {})
                    process.kill()
                    process.wait()
                    pid = status.get('tracker_pid')
                    if pid:
                        try:
                            os.kill(pid, 15)
                        except OSError:
                            pass
                    break
            threading.Event().wait(.2)
        with self.lock:
            status = read_json(workspace/'status.json', {})
            if job['mode'] == 'import':
                if process.returncode == 0 and status.get('state') == 'completed':
                    self.library = status['library']
                    atomic_json(DATA/'active_library.json', self.library)
                elif status.get('state') != 'failed':
                    status = dict(state='failed', error='Photo import stopped. The previous gallery is retained.')
                self.import_status = status
            elif job['mode']=='probe':
                if status.get('state') not in ('completed','failed'):
                    status=dict(state='failed',frames=0,error='Camera check cancelled')
                    atomic_json(workspace/'status.json',status)
                self.camera_check=status
            elif status.get('state') not in ('completed','stopped','interrupted'):
                self.recover_interrupted(job['config'])
                status.update(state='interrupted', error='Pipeline worker exited unexpectedly; see worker.log')
                atomic_json(workspace/'status.json', status)
            if self.worker is process:
                self.worker_finished.set()

    def import_photos(self, value):
        from .enrollment import inventory
        from .detectors import DEFAULT_DETECTOR, validate_detector
        with self.lock:
            if self.busy():
                raise ValueError('Stop the active task before importing photos')
            if not isinstance(value,dict) or 'folder' not in value or set(value)-{'folder','detector'} or not isinstance(value['folder'], str):
                raise ValueError('A photo folder path is required')
            detector = validate_detector(value.get('detector',DEFAULT_DETECTOR))
            root, _, _ = inventory(value['folder'])
            workspace = DATA/'galleries'/uuid.uuid4().hex
            self.import_status = dict(state='importing', processed=0)
            self.spawn('import', dict(folder=str(root),detector=detector), workspace)
            self.settings(photo_folder=str(root),detector=detector)

    def start(self, value):
        from .detectors import DEFAULT_DETECTOR, validate_detector
        with self.lock:
            if self.busy():
                raise ValueError('A session or photo import is already running')
            required={'label','source_type','source','camera','policy','photo_folder'}
            optional={'camera_resolution','camera_backend','expected_faces','diagnostics','detector','tracker','quality_profile'}
            if not isinstance(value,dict) or not required<=set(value) or set(value)-required-optional:
                raise ValueError('Invalid session fields')
            detector = validate_detector(value.get('detector',DEFAULT_DETECTOR))
            selected_tracker = validate_tracker(value.get('tracker',DEFAULT_TRACKER))
            selected_quality = value.get('quality_profile', DEFAULT_QUALITY_PROFILE)
            effective_quality = quality_config(selected_quality)
            if not self.library.get('gallery') or not self.library.get('roster'):
                raise ValueError('Import labeled student photos before starting a session')
            if not isinstance(value['photo_folder'],str) or Path(value['photo_folder']).expanduser().resolve() != Path(self.library['source_folder']).resolve():
                raise ValueError('Import the selected photo folder before starting a session')
            label = value['label']
            if not isinstance(label,str) or not 1 <= len(label.strip()) <= 128:
                raise ValueError('Enter a session name of 1..128 characters')
            source_type = value['source_type']
            if source_type not in ('video','webcam'):
                raise ValueError('Choose Video or Webcam')
            self.validate_camera(value)
            expected=value.get('expected_faces',None)
            if expected is not None and (type(expected) is not int or not 0<=expected<=256):
                raise ValueError('Expected visible faces must be 0..256 or left blank')
            if type(value.get('diagnostics',True)) is not bool:
                raise ValueError('Diagnostics must be enabled or disabled')
            source = value['source']
            if source_type != 'webcam':
                if not isinstance(source,str) or not Path(source).is_file():
                    raise ValueError('Video file does not exist')
                source = str(Path(source).resolve())
            if not isinstance(value['policy'], dict) or set(value['policy']) != {'min_frames','min_duration_ms','min_confidence'}:
                raise ValueError('Invalid attendance rules')
            policy = Policy(**value['policy'])
            from dataclasses import asdict
            session = uuid.uuid4().hex
            workspace = DATA/'sessions'/session
            config = dict(session_id=session, label=label.strip(), source_type=source_type, source=source,
                          camera=value['camera'], camera_resolution=value.get('camera_resolution','1920x1080'),camera_backend=value.get('camera_backend','auto'),
                           expected_faces=expected,diagnostics=value.get('diagnostics',True),detector=detector,
                           tracker=selected_tracker,tracker_config=tracker_for_recognizer(tracker_config(selected_tracker),recognizer_of(self.library)),
                           quality_profile=selected_quality,quality_config=effective_quality,
                          policy=asdict(policy), library=copy.deepcopy(self.library),
                          database=str(DATA/'attendance.sqlite'), workspace=str(workspace), realtime=True)
            self.latest = config
            self.import_status = None
            self.camera_check = None
            self.settings(label=label.strip(),source_type=source_type,source=source,camera=value['camera'],
                          camera_resolution=config['camera_resolution'],camera_backend=config['camera_backend'],expected_faces=expected,
                           diagnostics=config['diagnostics'],policy=config['policy'],detector=detector,tracker=selected_tracker,
                           quality_profile=selected_quality)
            atomic_json(DATA/'latest_session.json', config)
            atomic_json(workspace/'status.json', dict(state='starting',frames=0))
            self.spawn('run', config, workspace)

    def stop(self):
        with self.lock:
            if self.busy():
                workspace=Path(self.job['workspace'])
                (workspace/'stop').write_text('stop', encoding='utf-8')
                if self.job['mode']=='run':
                    status=read_json(workspace/'status.json',{})
                    if status.get('state') in ('starting','running'):
                        status.update(state='stopping',updated_unix_ms=round(time.time()*1000))
                        atomic_json(workspace/'status.json',status)

    def close(self):
        self.stop()
        if self.worker and self.worker.poll() is None:
            try:
                self.worker.wait(timeout=25)
            except subprocess.TimeoutExpired:
                self.worker.kill()


class Handler(BaseHTTPRequestHandler):
    server_version = 'AttendanceStudio/0.1'

    def log_message(self, fmt, *args):
        pass

    def send(self, data, content_type='application/json; charset=utf-8', status=200, download_name=None):
        if isinstance(data, (dict,list)):
            data = json.dumps(data, allow_nan=False).encode('utf-8')
        elif isinstance(data,str):
            data = data.encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        if download_name:
            self.send_header('Content-Disposition',f'attachment; filename="{download_name}"')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'same-origin')
        self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def allowed_host(self):
        return self.headers.get('Host') in (f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}')

    def do_GET(self):
        if not self.allowed_host():
            return self.send(dict(error='Loopback access only'), status=403)
        path = urlparse(self.path).path
        controller = self.server.controller
        try:
            if path == '/api/health':
                return self.send(dict(app='attendance-studio', ready=True))
            if path == '/api/state':
                return self.send(controller.state())
            if path == '/api/preview-frame':
                query=parse_qs(urlparse(self.path).query)
                bundle=controller.preview_frame(query.get('context',[''])[0],int(query.get('after',['-1'])[0]))
                if bundle is None:
                    return self.send(dict(error='No matching preview yet'),status=404)
                return self.send(bundle) if bundle else self.send(b'',status=204)
            if path == '/api/report':
                return self.send(controller.report(),'application/zip',download_name='classroom-test.zip')
            if path == '/api/snapshot':
                context=parse_qs(urlparse(self.path).query).get('context',[''])[0]
                return self.send(controller.snapshot_file(context),'image/png',download_name='classroom-snapshot.png')
            if path == '/api/preview':
                context=controller.state().get('preview_context')
                bundle=controller.preview_frame(context['key'],-1) if context else None
                if bundle:
                    return self.send(base64.b64decode(bundle['jpeg']),'image/jpeg')
                state = controller.state()
                preview = Path(state['session']['workspace'])/'preview.jpg' if state['session'] else None
                if preview and preview.exists():
                    return self.send(preview.read_bytes(), 'image/jpeg')
                return self.send(dict(error='No preview yet'), status=404)
            if path in ('/api/review', '/api/reviewed.csv'):
                from .review import review, export
                snapshot = controller.state()['attendance']
                journal = review(DATA/'reviews.sqlite', snapshot)
                if path == '/api/review':
                    return self.send(journal)
                if parse_qs(urlparse(self.path).query).get('session') != [journal['session']]:
                    raise ValueError('Session changed')
                return self.send(export(snapshot, journal).encode('utf-8-sig'),
                                 'text/csv; charset=utf-8', download_name='reviewed.csv')
            if path == '/api/export':
                state = controller.state()
                if not state['attendance']:
                    return self.send(dict(error='Run a session first'), status=404)
                return self.send(csv_text(state['attendance']).encode('utf-8-sig'),
                                 'text/csv; charset=utf-8',download_name='attendance.csv')
            candidate = (FRONTEND/('index.html' if path == '/' else path.lstrip('/'))).resolve()
            if not candidate.is_relative_to(FRONTEND.resolve()) or not candidate.is_file():
                return self.send(dict(error='File not found'), status=404)
            return self.send(candidate.read_bytes(), mimetypes.guess_type(candidate.name)[0] or 'application/octet-stream')
        except (ValueError,OSError) as error:
            return self.send(dict(error=str(error)), status=400)

    def do_POST(self):
        origin = self.headers.get('Origin')
        allowed = (f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}')
        if not self.allowed_host() or self.headers.get('X-Attendance-UI') != '1' or origin is not None and origin not in allowed:
            return self.send(dict(error='Same-origin UI request required'), status=403)
        try:
            size = int(self.headers.get('Content-Length','0'))
            path = urlparse(self.path).path
            limit=12*1024*1024 if path=='/api/snapshot' else 4*1024*1024 if path=='/api/roster' else 16384
            if not 0 <= size <= limit:
                raise ValueError('Request too large')
            data = json.loads(self.rfile.read(size)) if size else {}
            if path == '/api/review':
                from .review import review
                if not isinstance(data, dict):
                    raise ValueError('Expected review object')
                with self.server.controller.lock:
                    snapshot = self.server.controller.state()['attendance']
                    return self.send(review(DATA/'reviews.sqlite', snapshot, data))
            if path == '/api/start':
                self.server.controller.start(data)
            elif path == '/api/import':
                self.server.controller.import_photos(data)
            elif path == '/api/stop':
                self.server.controller.stop()
            elif path == '/api/roster':
                self.server.controller.update_roster(data)
            elif path == '/api/check-camera':
                self.server.controller.check_camera(data)
            elif path == '/api/snapshot':
                return self.send(self.server.controller.snapshot(data))
            else:
                return self.send(dict(error='Unknown action'), status=404)
            return self.send(dict(ok=True))
        except (ValueError,TypeError,OSError) as error:
            return self.send(dict(error=str(error)), status=400)


def main():
    parser = argparse.ArgumentParser(description='Local Attendance Studio')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--open-browser', action='store_true')
    args = parser.parse_args()
    if not FRONTEND.is_dir():
        raise SystemExit('UI build missing. Run npm install and npm run build inside app/frontend.')
    controller = Controller()
    server = ThreadingHTTPServer(('127.0.0.1',args.port), Handler)
    server.controller = controller
    print(f'Attendance Studio: http://127.0.0.1:{args.port}', flush=True)
    if args.open_browser:
        import webbrowser
        webbrowser.open(f'http://127.0.0.1:{args.port}')
    try:
        server.serve_forever(poll_interval=.2)
    except KeyboardInterrupt:
        pass
    finally:
        controller.close()
        server.server_close()


if __name__ == '__main__':
    main()
