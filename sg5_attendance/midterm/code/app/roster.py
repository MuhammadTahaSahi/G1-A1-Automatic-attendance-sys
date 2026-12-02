"""Display names are explicit metadata, independent of recognition IDs/weights."""
import csv
import io
from pathlib import Path
from sg5_attendance.protocol import roster


def photo_names(folder, identities):
    names={identity:('Demo student' if identity=='DEMO001' else identity) for identity in identities}
    path=Path(folder)/'students.csv'
    if not path.exists():
        return names
    if path.stat().st_size > 1024*1024:
        raise ValueError('students.csv exceeds 1 MiB')
    reader=csv.DictReader(io.StringIO(path.read_text(encoding='utf-8-sig'),newline=''))
    if reader.fieldnames != ['student_id','name']:
        raise ValueError('students.csv needs the columns student_id,name')
    rows=list(reader)
    if not rows:
        raise ValueError('students.csv is empty')
    provided=roster(rows)
    extra=set(provided)-set(names)
    if extra:
        raise ValueError('students.csv has IDs without photo folders: '+', '.join(sorted(extra)[:5]))
    names.update(provided)
    return names
