"""One attendance writer per database; OS releases the lease after a crash."""
import os
from pathlib import Path


class WriterLease:
    def __init__(self, database):
        path=Path(str(database)+'.writer.lock')
        path.parent.mkdir(parents=True,exist_ok=True)
        self.file=path.open('a+b')
        if path.stat().st_size==0:
            self.file.write(b'1');self.file.flush()
        self.file.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.file.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as error:
            self.file.close()
            raise ValueError('Attendance database already has an active writer; stop it before resuming or starting another session') from error

    def close(self):
        if not self.file.closed:
            self.file.seek(0)
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.file.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(self.file.fileno(),fcntl.LOCK_UN)
            self.file.close()
