"""Extract a downloaded dataset ZIP with path, link and size validation."""
import argparse
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import stat
import zipfile


def extract(source, destination, max_files=5000, max_bytes=1024*1024*1024):
    root = Path(destination).resolve()
    with zipfile.ZipFile(source) as archive:
        entries = archive.infolist()
        if len(entries)>max_files or sum(e.file_size for e in entries)>max_bytes:
            raise ValueError('Dataset ZIP exceeds extraction limits')
        paths = []; seen = set()
        for entry in entries:
            name = entry.filename
            parts = PurePosixPath(name).parts
            mode = entry.external_attr>>16
            if ('\\' in name or PureWindowsPath(name).drive or PureWindowsPath(name).is_reserved()
                    or any(':' in part for part in parts) or PurePosixPath(name).is_absolute()
                    or '..' in parts or not parts or stat.S_ISLNK(mode)):
                raise ValueError('Unsafe dataset ZIP path or link')
            target = (root/name).resolve()
            if not target.is_relative_to(root) or target==root:
                raise ValueError('Dataset ZIP path escapes destination')
            normalized = str(target).casefold()
            if normalized in seen or (target.exists() and not entry.is_dir()):
                raise ValueError('Duplicate ZIP destination or existing file')
            seen.add(normalized)
            paths.append((entry,target))
        # All members are validated before the first file is written.
        for entry,target in paths:
            if entry.is_dir():
                target.mkdir(parents=True,exist_ok=True)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                with archive.open(entry) as incoming,target.open('xb') as outgoing:
                    shutil.copyfileobj(incoming,outgoing)
    return len(paths)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    args = parser.parse_args()
    print('Validated and extracted entries:',extract(args.source,args.destination))
