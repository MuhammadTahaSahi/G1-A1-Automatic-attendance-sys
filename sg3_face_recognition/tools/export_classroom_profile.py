"""Export classroom_live_v1 for existing stage CLIs. No camera or DB writes.

Run with --output-dir <new folder>. stage_args.json contains argument lists
to append to SG1 detect, SG2 serve/process, SG3 serve/process and SG4 ipc/replay.
Supply the source, model paths and transport separately. SG5 retains its policy.
"""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
for module in ("sg2_face_quality", "sg3_face_recognition"):
    sys.path.insert(0, str(ROOT / module))

from sg2_face_quality.recovery import RECOVERY_VERSION, classroom_config
from sg3_recognition.config import RecognitionConfig


def export_profile(output):
    preset = ROOT / "sg3_face_recognition/configs/classroom_live_v1.json"
    settings = json.loads(preset.read_text(encoding="utf-8"))
    detector = settings["sg1"]
    quality = settings["sg2"].copy()
    if quality.pop("profile") != RECOVERY_VERSION:
        raise ValueError("SG2 recovery version differs from the classroom preset")
    # SG2 --config replaces all recovery defaults, so materialize them first.
    sg2 = replace(classroom_config(), **quality).validate()
    recognition = settings["sg3"].copy()
    gallery = ROOT / recognition.pop("gallery")
    if not gallery.is_file():
        raise FileNotFoundError(f"Prepare the aligned gallery first: {gallery}")
    sg3 = RecognitionConfig(**recognition)
    overrides = settings["sg4"].copy()
    sg4 = json.loads((ROOT / overrides.pop("base")).read_text(encoding="utf-8"))
    sg4.update(overrides)
    if sg4["min_vote_similarity"] != sg3.threshold:
        raise ValueError("SG3 threshold and SG4 vote floor must agree for this preset")
    output = output.resolve()
    args = {
        "sg1": ["--detector", detector["detector"], "--max-input-width",
                str(detector["max_input_width"]), "--tile-size", str(detector["tile_size"])],
        "sg2": ["--camera-recovery", "--config", str(output / "sg2.json")],
        "sg3": ["--gallery", str(gallery), "--config", str(output / "sg3.json")],
        "sg4": ["--config", str(output / "sg4.json")],
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, data in (("sg2", asdict(sg2)), ("sg3", asdict(sg3)),
                       ("sg4", sg4), ("stage_args", args)):
        (output / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return output / "stage_args.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    print(export_profile(parser.parse_args().output_dir))
