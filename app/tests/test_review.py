import csv
import tempfile
import unittest
from pathlib import Path
from app.review import review, export
from sg5_attendance import AttendanceEngine, Policy
from sg5_attendance.mock import frame, track
from sg5_attendance.engine import csv_text


class ReviewTest(unittest.TestCase):
    def test_review_api(self):
        import json
        import threading
        from http.client import HTTPConnection
        from http.server import ThreadingHTTPServer
        from unittest.mock import Mock, patch
        from app import server

        with tempfile.TemporaryDirectory() as tmp, patch.object(server, 'DATA', Path(tmp)), \
                ThreadingHTTPServer(('127.0.0.1', 0), server.Handler) as http:
            engine = AttendanceEngine(Path(tmp)/'original.sqlite', {'A': 'One'}, session_id='sample')
            try:
                engine.finalize()
                snapshot = engine.snapshot()
            finally:
                engine.close()
            http.controller = Mock(lock=threading.RLock())
            http.controller.state.return_value = {'attendance': snapshot}
            thread = threading.Thread(target=http.serve_forever)
            thread.start()

            def call(data=None, status=200, path='/api/review', origin=None):
                client = HTTPConnection(*http.server_address, timeout=5)
                try:
                    headers = {'X-Attendance-UI': '1', 'Origin': origin or f'http://127.0.0.1:{http.server_port}'}
                    client.request('POST' if data else 'GET', path, json.dumps(data) if data else None, headers)
                    result = client.getresponse()
                    self.assertEqual(result.status, status)
                    return result.read()
                finally:
                    client.close()

            try:
                base = dict(session='sample', reviewer='test', revision=0)
                call(base, 403, origin='https://example.org')
                call(dict(base, student='A', decision='Present', reason='Roll call', comment=''))
                base['revision'] = json.loads(call())['revision']
                call(dict(base, confirm=True))
                self.assertIn(b'Absent,Present', call(path='/api/reviewed.csv?session=sample'))
            finally:
                http.shutdown()
                thread.join()

    def test_existing_database(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        tmp = directory.name
        path = Path(tmp)/'journal.sqlite'
        engine = AttendanceEngine(Path(tmp)/'old.sqlite',{'A':'One','B':'Two'},
                                  policy=Policy(min_frames=1,min_duration_ms=0))
        self.addCleanup(engine.close)
        engine.ingest(frame(0,[track(1,'A',1,0)]))
        with self.assertRaises(ValueError):
            review(path,engine.snapshot())
        engine.finalize('interrupted')
        snap = engine.snapshot()
        original = csv_text(snap)
        def read():
            return review(path,snap)
        def save(**changes):
            payload = dict(session=snap['session_id'],reviewer='Teacher',revision=read()['revision'])
            return review(path,snap,{**payload,**changes})
        self.assertTrue(all(read()['flags'].values()))
        with self.assertRaises(ValueError):
            export(snap,read())
        with self.assertRaises(ValueError):
            save(confirm=True)
        entry = dict(student='A',decision='Absent',reason='Roll call',comment='=unsafe')
        for bad in (dict(student='X'),dict(reason=''),dict(decision='yes'),dict(reviewer=' '),
                    dict(session='wrong'),dict(revision=12),dict(comment=4)):
            with self.assertRaises(ValueError):
                save(**{**entry,**bad})
        save(**entry)
        save(**{**entry,'student':'B','decision':'Present'})
        save(confirm=True)
        self.assertEqual(len(read()['history']),3)
        rows = list(csv.DictReader(export(snap,read()).splitlines()))
        self.assertEqual([r['reviewed'] for r in rows],['Absent','Present'])
        self.assertEqual(rows[0]['comment'],"'=unsafe")
        self.assertEqual(csv_text(engine.snapshot()),original)
        with self.assertRaises(ValueError):
            save(**entry)
