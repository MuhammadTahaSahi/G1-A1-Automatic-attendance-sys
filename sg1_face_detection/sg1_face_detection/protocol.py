"""SG-1 -> SG-2 contract; detector confidence is independent of quality/identity."""
from functools import lru_cache
import json
import math
from pathlib import Path
from jsonschema import Draft202012Validator


@lru_cache(maxsize=1)
def output_validator():
    schema = json.loads((Path(__file__).parent / "schemas" / "output.schema.json").read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def validate_message(message: dict):
    output_validator().validate(message)
    if not math.isfinite(message["inference_ms"]):
        raise ValueError("inference_ms must be finite")
    width, height = message["frame"]["width"], message["frame"]["height"]
    if not Path(message["frame"]["path"]).is_absolute():
        raise ValueError("frame path must be absolute")
    for face in message["faces"]:
        x, y, w, h = face["bbox"]
        if not all(math.isfinite(value) for value in (x, y, w, h, face["confidence"])):
            raise ValueError("face coordinates and confidence must be finite")
        if x + w > width + 1e-5 or y + h > height + 1e-5:
            raise ValueError("face box extends beyond original frame")


def make_message(*, stream_id, frame_id, timestamp_ms, frame, faces, detector, inference_ms):
    message = {"schema_version": 1, "module": "SG1", "stream_id": stream_id, "frame_id": frame_id,
               "timestamp_ms": timestamp_ms, "frame": frame.to_dict(), "faces": [f.to_dict() for f in faces],
               "detector": detector, "inference_ms": inference_ms}
    validate_message(message)
    return message
