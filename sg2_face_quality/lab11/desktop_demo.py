"""Run SG2 quality processing and display the actual results in OpenCV windows.

No HTTP server, browser, recognition model, gallery or attendance code is used.
The private manifest supplies SG1-style boxes; this runner does not execute SG1.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import sys
import textwrap
import time

import cv2
import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter import source_message
from sg2_face_quality.config import QualityConfig
from sg2_face_quality.geometry import roi_bounds
from sg2_face_quality.model import DEFAULT_MODEL, MODEL_SHA256
from sg2_face_quality.pipeline import Pipeline
from sg2_face_quality.protocol import validate_output
from sg2_face_quality.quality import QualityProcessor, basic_metrics, hard_reasons
from sg2_face_quality.recovery import RecoveryProcessor, classroom_config, gamma_lut
from sg2_face_quality.storage import ArtifactStore, load_artifact

WINDOW = "SG2 - Running quality results (desktop)"
WIDTH, HEIGHT = 1280, 760
INK, MUTED = (225, 232, 238), (170, 183, 195)
GREEN, RED = (100, 220, 125), (110, 115, 255)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


class ObservedRecovery(RecoveryProcessor):
    def process_face(self, *args, **kwargs):
        result, pair, roi = super().process_face(*args, **kwargs)
        self.observations[result["face_index"]] = copy.deepcopy(self.last_diagnostics)
        return result, pair, roi


def text(canvas, value, x, y, scale=.49, color=INK):
    cv2.putText(canvas, str(value), (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 1, cv2.LINE_AA)


def fit_image(canvas, image, x, y, width, height):
    if image is None:
        return
    scale = min(width / image.shape[1], height / image.shape[0])
    scaled = cv2.resize(image, (max(1, round(image.shape[1] * scale)),
                                max(1, round(image.shape[0] * scale))))
    left = x + (width - scaled.shape[1]) // 2
    top = y + (height - scaled.shape[0]) // 2
    canvas[top:top + scaled.shape[0], left:left + scaled.shape[1]] = scaled


class DesktopSession:
    def __init__(self, manifest, input_root, output):
        self.input_root = input_root.resolve()
        self.cases = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(self.cases, list) or not self.cases:
            raise ValueError("Manifest must contain a nonempty list of image cases.")
        ids = [case["id"] for case in self.cases]
        if len(set(ids)) != len(ids) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", i) for i in ids):
            raise ValueError("Case IDs must be unique safe file-name components.")
        if hashlib.sha256(DEFAULT_MODEL.read_bytes()).hexdigest() != MODEL_SHA256:
            raise ValueError("Pinned YuNet checksum does not match.")
        stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
        self.run = "desktop-" + stamp
        self.directory = output.resolve() / self.run
        self.directory.mkdir(parents=True, exist_ok=False)
        self.runtime = self.directory / "technical"
        self.configs = {"standard": QualityConfig(), "recovery": classroom_config()}
        self.processors = {"standard": QualityProcessor(), "recovery": ObservedRecovery()}
        self.stores = {method: ArtifactStore(self.runtime / method, archive=True,
                        max_files=4096, max_bytes=256*1024*1024) for method in self.processors}
        self.pipelines = {method: Pipeline(processor, self.stores[method], self.runtime / "frames")
                          for method, processor in self.processors.items()}
        self.records, self.sources, self.messages = {}, {}, {"standard": {}, "recovery": {}}
        self.started = time.perf_counter()

    def save_image(self, path, image):
        target = self.directory / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(target), image):
            raise OSError(f"Could not write {target}")
        return str(target)

    def process_case(self, index):
        case = self.cases[index]
        image_path = self.input_root / case["input"]
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Unreadable input: {image_path}")
        original_hash = hashlib.sha256(image.tobytes()).hexdigest()
        source = source_message(image, case["faces"], index,
                                self.runtime / "frames" / (case["id"] + ".npy"),
                                stream="sg2-desktop-supplied-boxes")
        self.sources[index] = source
        record = {"id": case["id"], "input": str(image_path), "faces": [], "results": {}}
        for face_index, face in enumerate(case["faces"]):
            bounds = roi_bounds(face["bbox"], image.shape[1], image.shape[0])
            if bounds is None:
                raise ValueError(f"Invalid source box {case['id']}:{face_index}")
            x, y, width, height = bounds
            crop = image[y:y+height, x:x+width]
            record["faces"].append({"face_index": face_index, "bbox": face["bbox"],
                "input_crop": self.save_image(f"{case['id']}/face-{face_index:03d}-original.png", crop),
                "results": {}})
        for method, pipeline in self.pipelines.items():
            if method == "recovery":
                self.processors[method].observations = {}
            before = time.perf_counter()
            message = pipeline.process(source)
            validate_output(message)
            self.messages[method][index] = message
            record["results"][method] = {"accepted": sum(face["accepted"] for face in message["faces"]),
                "rejected": sum(not face["accepted"] for face in message["faces"]),
                "elapsed_ms": (time.perf_counter() - before) * 1000}
            for result in message["faces"]:
                detail = copy.deepcopy(result)
                gamma = 1.
                if method == "recovery":
                    detail["recovery_diagnostics"] = self.processors[method].observations[result["face_index"]]
                    gamma = detail["recovery_diagnostics"]["gamma"]
                if result["accepted"]:
                    rgb = load_artifact(result["aligned_face"], self.stores[method].root)
                    tensor = load_artifact(result["tensor"], self.stores[method].root)
                    assert rgb.shape == (112, 112, 3) and rgb.dtype == np.uint8
                    assert tensor.shape == (3, 112, 112) and tensor.dtype == np.float32
                    expected = np.ascontiguousarray(((rgb.astype(np.float32)-127.5)/127.5).transpose(2, 0, 1))
                    np.testing.assert_array_equal(tensor, expected)
                    warp = cv2.cvtColor(cv2.warpAffine(image, np.asarray(result["alignment"]["matrix"]),
                        (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT), cv2.COLOR_BGR2RGB)
                    if gamma != 1.:
                        warp = cv2.LUT(warp, gamma_lut(gamma))
                    np.testing.assert_array_equal(rgb, warp)
                    detail["viewable_output"] = self.save_image(
                        f"{case['id']}/face-{result['face_index']:03d}-{method}.png",
                        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                else:
                    assert result["aligned_face"] is None and result["tensor"] is None
                    assert result["rejection_reasons"]
                record["faces"][result["face_index"]]["results"][method] = detail
        for face, observation in zip(case["faces"], record["faces"]):
            crop = cv2.imread(observation["input_crop"])
            metrics = basic_metrics(crop)
            reasons = hard_reasons(metrics, face["bbox"], self.configs["standard"])
            backup = {"accepted": not reasons, "rejection_reasons": reasons, "metrics": metrics}
            if not reasons:
                backup["viewable_output"] = self.save_image(
                    f"{case['id']}/face-{observation['face_index']:03d}-backup.png", cv2.resize(crop, (112, 112)))
            observation["results"]["backup"] = backup
        assert hashlib.sha256(image.tobytes()).hexdigest() == original_hash
        if case.get("kind") == "control":
            for method in self.processors:
                assert case["expected_reason"] in record["faces"][0]["results"][method]["rejection_reasons"]
        self.records[index] = record
        std, rec = record["results"]["standard"], record["results"]["recovery"]
        print(f"[{index+1}/{len(self.cases)}] {case['id']}: Standard {std['accepted']} pass/{std['rejected']} reject; "
              f"Recovery {rec['accepted']} pass/{rec['rejected']} reject", flush=True)
        for observation in record["faces"]:
            print("  observation", observation["face_index"], "|", " | ".join(
                method + ": " + ("PASS" if result["accepted"] else "REJECT " + ",".join(result["rejection_reasons"]))
                for method, result in observation["results"].items()), flush=True)
        return record

    def snapshot(self):
        records = [self.records[index] for index in sorted(self.records)]
        totals = {method: {"accepted": sum(face["results"][method]["accepted"] for case in records for face in case["faces"]),
                           "rejected": sum(not face["results"][method]["accepted"] for case in records for face in case["faces"])}
                  for method in ("standard", "recovery", "backup")}
        summary = {"run": self.run, "date": datetime.now().astimezone().isoformat(), "status": "passed",
            "input_images": len(records), "face_observations": sum(len(c["faces"]) for c in records), "totals": totals,
            "accepted_tensor_pairs_verified": {m: totals[m]["accepted"] for m in self.processors},
            "controls_verified": sum(self.cases[i].get("kind") == "control" for i in self.records),
            "configs": {m: asdict(c) for m, c in self.configs.items()},
            "environment": {"python": platform.python_version(), "opencv": cv2.__version__,
                            "numpy": np.__version__, "model_sha256": MODEL_SHA256, "platform": platform.platform()},
            "runtime_root": str(self.runtime), "elapsed_seconds": round(time.perf_counter()-self.started, 3),
            "scope": "Actual SG2 CPU processing of private saved inputs and supplied boxes. No identity inference, attendance or Jetson timing. "
                     "Recovery has explicitly wider pose limits; backup is resize only."}
        write_json(self.directory / "Summary.json", summary)
        write_json(self.directory / "Results.json", {"summary": summary, "cases": records})
        write_json(self.directory.parent / "latest.json", {"summary": summary, "run_directory": str(self.directory)})
        self.runtime.mkdir(exist_ok=True)
        for name, items in [("sg01-inputs", self.sources), *[(m+"-sg02", v) for m, v in self.messages.items()]]:
            (self.runtime / (name + ".jsonl")).write_text("".join(json.dumps(items[i], allow_nan=False)+"\n" for i in sorted(items)), encoding="utf-8")
        with (self.directory / "Metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["input", "face_index", "method", "accepted", "reasons", "quality"])
            for case in records:
                for face in case["faces"]:
                    for method, result in face["results"].items():
                        writer.writerow([case["id"], face["face_index"], method, result["accepted"],
                                         ";".join(result["rejection_reasons"]), result.get("quality", "")])
        return summary

    def render(self, index, face_index=0, method="recovery"):
        canvas = np.full((HEIGHT, WIDTH, 3), (28, 34, 43), np.uint8)
        text(canvas, "SG2 QUALITY PROCESSING - ACTUAL RUN OUTPUT", 18, 25, .68)
        text(canvas, self.run + f" | Case {index+1}/{len(self.cases)} | {self.cases[index]['id']} | {method.upper()}", 18, 50)
        record = self.records.get(index)
        if record is None:
            text(canvas, "Processing source pixels and validating output...", 25, 150, .7)
            return canvas
        image = cv2.imread(record["input"])
        annotated = image.copy()
        for face in record["faces"]:
            x, y, width, height = map(round, face["bbox"])
            color = GREEN if face["results"][method]["accepted"] else RED
            cv2.rectangle(annotated, (x, y), (x+width, y+height), color, 2)
            cv2.putText(annotated, str(face["face_index"]), (x, max(16, y)), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
        text(canvas, "ORIGINAL INPUT", 18, 75)
        text(canvas, "PROCESSED: green=quality pass, red=quality reject", 658, 75)
        fit_image(canvas, image, 15, 83, 615, 250)
        fit_image(canvas, annotated, 650, 83, 615, 250)
        if not record["faces"]:
            text(canvas, "No supplied face observations.", 18, 380)
        else:
            face_index %= len(record["faces"])
            face = record["faces"][face_index]
            std, rec = record["results"]["standard"], record["results"]["recovery"]
            text(canvas, f"{len(record['faces'])} observations | Standard {std['accepted']} pass/{std['rejected']} reject | "
                 f"Recovery {rec['accepted']} pass/{rec['rejected']} reject | Selected observation {face_index}", 18, 359)
            panels = [("ORIGINAL CROP", {"viewable_output": face["input_crop"]}),
                      ("STANDARD", face["results"]["standard"]), ("RECOVERY", face["results"]["recovery"]),
                      ("BACKUP: RESIZE ONLY", face["results"]["backup"])]
            for column, (label, result) in enumerate(panels):
                left = 16 + column * 318
                text(canvas, label, left, 387, .53)
                path = result.get("viewable_output")
                if path:
                    fit_image(canvas, cv2.imread(path), left, 399, 300, 180)
                else:
                    text(canvas, "REJECTED: no accepted output", left+8, 480, .45, RED)
                status = "Source pixels; display enlarged" if column == 0 else (
                    "PASS" if result["accepted"] else "REJECT " + ", ".join(result["rejection_reasons"]))
                for line_no, line in enumerate(textwrap.wrap(status, 38)):
                    text(canvas, line, left, 602+line_no*19, .43, INK if column == 0 else GREEN if result["accepted"] else RED)
                if column in (1, 2):
                    m = result["metrics"]
                    text(canvas, f"Quality {result['quality']:.3f} | Blur {m['blur_variance']:.1f}", left, 665, .42)
                    text(canvas, f"Native {m['width']:.0f}x{m['height']:.0f} | Mean {m['mean_intensity']:.1f}", left, 685, .42)
        text(canvas, "N/P: next/previous case   J/K: next/previous observation   1/2: Standard/Recovery overlay   R: rerun case   Q: quit", 18, 720, .45)
        text(canvas, "Supplied SG1-style boxes. Quality passes are not identity matches. No browser or camera is opened.", 18, 744, .43, MUTED)
        return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation/results/desktop"))
    parser.add_argument("--initial-case", default="classroom")
    parser.add_argument("--no-gui", action="store_true", help="Process and save PNG/CSV/JSON only.")
    parser.add_argument("--break-after-run", action="store_true", help="Pause in an attached VS Code debugger after showing the results.")
    parser.add_argument("--exit-after", type=float, help="Close native display after this many seconds; useful for a GUI smoke check.")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    session = DesktopSession(args.manifest.resolve(), args.input_root, args.output_dir)
    index = next((i for i, case in enumerate(session.cases) if case["id"] == args.initial_case), 0)
    if not args.no_gui:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, WIDTH, HEIGHT)
    try:
        for processing_index in range(len(session.cases)):
            if not args.no_gui:
                cv2.imshow(WINDOW, session.render(processing_index))
                cv2.waitKey(1)
            session.process_case(processing_index)
        summary = session.snapshot()
        print(json.dumps(summary, indent=2), flush=True)
        print("Saved actual outputs to", session.directory, flush=True)
        canvas = session.render(index)
        session.save_image("Desktop_View.png", canvas)
        if args.no_gui:
            return 0
        cv2.imshow(WINDOW, canvas)
        cv2.waitKey(100)
        try:
            import debugpy
            connected = debugpy.is_client_connected()
        except ImportError:
            connected = False
        write_json(session.directory / "Debug_Session.json", {"debugger_connected": connected, "pid": os.getpid(), "run": session.run})
        if args.break_after_run and connected:
            print("VS Code pause: inspect summary, session.records and the saved PNG outputs. F5 continues the desktop window.", flush=True)
            debugpy.breakpoint()
        face_index, method, shown_at = 0, "recovery", time.monotonic()
        while cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1:
            cv2.imshow(WINDOW, session.render(index, face_index, method))
            key = cv2.waitKeyEx(50)
            if key in (ord("q"), 27):
                break
            if args.exit_after is not None and time.monotonic()-shown_at >= args.exit_after:
                break
            if key in (ord("n"), ord("p")):
                index = (index + (1 if key == ord("n") else -1)) % len(session.cases)
                face_index = 0
            elif key in (ord("j"), ord("k")):
                count = len(session.records[index]["faces"])
                face_index = (face_index + (1 if key == ord("j") else -1)) % max(1, count)
            elif key in (ord("1"), ord("2")):
                method = "standard" if key == ord("1") else "recovery"
            elif key == ord("r"):
                # Use fresh pipelines/paths: replay frame IDs are never reused in a live Pipeline.
                print("Rerun requested: starting a fresh archived session.", flush=True)
                session = DesktopSession(args.manifest.resolve(), args.input_root, args.output_dir)
                for i in range(len(session.cases)):
                    session.process_case(i)
                summary = session.snapshot()
            if key != -1:
                session.save_image("Desktop_View.png", session.render(index, face_index, method))
    finally:
        if not args.no_gui:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
