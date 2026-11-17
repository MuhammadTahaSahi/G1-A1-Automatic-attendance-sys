"""A single latest-frame slot for live capture; videos still process every frame."""
import threading
import time
import sys


def validate_backend(backend):
    if not isinstance(backend,str) or backend not in ('auto','dshow','msmf'):
        raise ValueError('Choose Auto, DirectShow or Media Foundation as the camera driver')
    if sys.platform!='win32' and backend!='auto':
        raise ValueError('DirectShow and Media Foundation are Windows camera drivers')
    return backend


def open_camera(index,resolution,backend='auto'):
    """Same device/driver/format negotiation for checks and live sessions."""
    import cv2
    validate_backend(backend)
    selected='dshow' if backend=='auto' and sys.platform=='win32' else backend
    api={'auto':cv2.CAP_ANY,'dshow':cv2.CAP_DSHOW,'msmf':cv2.CAP_MSMF}[selected]
    capture=cv2.VideoCapture(index,api)
    try:
        if not capture.isOpened():
            raise RuntimeError('Camera did not open. Close Windows Camera/other camera apps, check the index and try another camera driver.')
        # USB webcams commonly expose high-resolution modes through MJPEG.
        # Unsupported properties are allowed: the driver selects its actual mode.
        if selected in ('dshow','msmf'):
            capture.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
        width,height=map(int,resolution.split('x'))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH,width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT,height)
        # DirectShow resolution changes can reset the selected subtype to YUY2.
        # Reapply MJPEG after dimensions to avoid a slow raw USB mode.
        if selected in ('dshow','msmf'):
            capture.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
        actual_backend=capture.getBackendName() if hasattr(capture,'getBackendName') else selected.upper()
        fourcc=int(capture.get(cv2.CAP_PROP_FOURCC))
        return capture,dict(camera_index=index,backend=actual_backend,requested_backend=backend,
                            requested_resolution=resolution,
                            capture_format=''.join(chr((fourcc>>(8*i))&255) for i in range(4)).strip('\x00'))
    except Exception:
        capture.release()
        raise


class LatestCamera:
    def __init__(self,capture,*,startup_seconds=8.,gap_seconds=1.):
        self.capture=capture
        self.condition=threading.Condition()
        self.closed=threading.Event()
        self.sequence=0
        self.latest=None
        self.failed=False
        self.error=None
        self.startup_seconds=startup_seconds
        self.gap_seconds=gap_seconds
        self.thread=threading.Thread(target=self._read,daemon=True)
        self.thread.start()

    def _read(self):
        deadline=time.monotonic()+self.startup_seconds
        try:
            while not self.closed.is_set():
                okay,image=self.capture.read()
                timestamp=time.monotonic()
                if not okay or image is None:
                    if timestamp<deadline and not self.closed.wait(.03):
                        continue
                    self.error='Camera stopped delivering frames. Close other camera apps or try another index/driver.'
                    break
                deadline=timestamp+self.gap_seconds
                with self.condition:
                    self.sequence+=1
                    self.latest=(self.sequence,image,timestamp)
                    self.condition.notify_all()
        except Exception as error:
            self.error='Camera read failed: '+str(error)
        finally:
            with self.condition:
                self.failed=True
                self.condition.notify_all()

    def next(self,after,timeout=2.):
        with self.condition:
            ready=self.condition.wait_for(lambda:self.sequence>after or self.failed or self.closed.is_set(),timeout)
            if ready and self.sequence>after:
                return self.latest
            return None

    def close(self):
        self.closed.set()
        with self.condition:
            self.condition.notify_all()
        self.thread.join(timeout=2)
        # Release only after the read thread stops. A hung driver is terminated
        # by the worker supervisor, rather than releasing concurrently with read.
        if not self.thread.is_alive():
            self.capture.release()
