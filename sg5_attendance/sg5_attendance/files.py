"""Atomic status files, including transient Windows read/delete sharing races."""
import json
from pathlib import Path
import time
import uuid


def replace_file(temporary, destination):
    temporary, destination = Path(temporary), Path(destination)
    for attempt in range(21):
        try:
            temporary.replace(destination)
            return
        except PermissionError:
            if attempt == 20:
                raise
            time.sleep(.01+min(attempt,5)*.01)


def atomic_json(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.part')
    try:
        temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        replace_file(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)
