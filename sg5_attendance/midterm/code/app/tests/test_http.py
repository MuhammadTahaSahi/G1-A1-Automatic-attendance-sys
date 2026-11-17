from http.server import ThreadingHTTPServer
import json
import threading
from urllib.error import HTTPError
from urllib.request import Request,urlopen
import unittest
from unittest.mock import patch
from app.server import Handler


class FakeController:
    def state(self):return dict(busy=False)
    def start(self,value):raise ValueError('Expected test rejection')
    def stop(self):pass
    def preview_frame(self,context,after):
        if context!='current':return None
        return {} if after==4 else dict(context=context,frame_id=4,jpeg='test')


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        cls.server.controller=FakeController()
        cls.origin=f'http://127.0.0.1:{cls.server.server_port}'
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.thread.join()

    def request(self,path,method='GET',headers=None):
        request=Request(self.origin+path,method=method,headers=headers or {},data=b'{}' if method=='POST' else None)
        try:
            with urlopen(request,timeout=2) as response:return response.status,response.read(),response.headers
        except HTTPError as error:return error.code,error.read(),error.headers

    def test_health_and_no_cors(self):
        status,body,headers=self.request('/api/health')
        self.assertEqual(status,200);self.assertTrue(json.loads(body)['ready'])
        self.assertIsNone(headers.get('Access-Control-Allow-Origin'))

    def test_foreign_origin_and_missing_header_cannot_control_camera(self):
        for headers in ({},{'X-Attendance-UI':'1','Origin':'https://foreign.example'}):
            self.assertEqual(self.request('/api/stop','POST',headers)[0],403)

    def test_expected_ui_request_and_bad_input(self):
        headers={'X-Attendance-UI':'1','Origin':self.origin}
        self.assertEqual(self.request('/api/stop','POST',headers)[0],200)
        self.assertEqual(self.request('/api/start','POST',headers)[0],400)

    def test_host_and_traversal_rejected(self):
        self.assertEqual(self.request('/api/state',headers={'Host':'foreign.example'})[0],403)
        self.assertEqual(self.request('/../../README.md')[0],404)

    def test_preview_update_and_no_update_statuses(self):
        self.assertEqual(self.request('/api/preview-frame?context=old&after=-1')[0],404)
        status,body,_=self.request('/api/preview-frame?context=current&after=-1')
        self.assertEqual(status,200);self.assertEqual(json.loads(body)['frame_id'],4)
        status,body,_=self.request('/api/preview-frame?context=current&after=4')
        self.assertEqual((status,body),(204,b''))

    def test_csv_download_preserves_unicode_and_has_a_filename(self):
        attendance=dict(session_id='test',state='completed',gallery_digest='test',
                        attendance=[dict(student_id='A',name='آمنہ',status='Present')])
        with patch.object(self.server.controller,'state',return_value=dict(attendance=attendance)):
            status,body,headers=self.request('/api/export')
        self.assertEqual(status,200)
        self.assertTrue(body.startswith(b'\xef\xbb\xbf'))
        self.assertIn('آمنہ',body.decode('utf-8-sig'))
        self.assertIn('attendance.csv',headers['Content-Disposition'])
