"""Repository-root import bridge for the SG1 package.

The project directory and import package now share a name. Point package
resolution at the implementation directory so root-level scripts behave the
same as an editable installation launched from another working directory.
"""
from pathlib import Path as _Path

__path__ = [str(_Path(__file__).resolve().parent / "sg1_face_detection")]
__version__ = "0.1.0"
