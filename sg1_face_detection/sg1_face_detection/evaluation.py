"""Single-class face AP@.50:.95 and size recall on externally supplied boxes."""
from __future__ import annotations
import math
import numpy as np


def iou(a, b):
    x = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    y = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    intersection = x * y
    union = a[2] * a[3] + b[2] * b[3] - intersection
    return intersection / union if union > 0 else 0.0


def valid_box(box):
    return len(box) == 4 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in box) and min(box[2:]) > 0


def evaluate(annotations: list[dict], predictions: list[dict]) -> dict:
    ground_truth = {}
    ignored = {}
    for entry in annotations:
        identity = entry["image_id"]
        if not isinstance(identity, str) or not identity or identity in ground_truth:
            raise ValueError("annotation image IDs must be unique nonempty strings")
        boxes = entry["boxes"]
        ignore = entry.get("ignore_boxes", [])
        if not all(valid_box(b) for b in boxes + ignore):
            raise ValueError("invalid annotation box")
        ground_truth[identity], ignored[identity] = boxes, ignore
    seen = set()
    flattened = []
    for entry in predictions:
        identity = entry["image_id"]
        if identity not in ground_truth or identity in seen:
            raise ValueError("prediction IDs must be unique and appear in annotations")
        seen.add(identity)
        for index, face in enumerate(entry["faces"]):
            if not valid_box(face["bbox"]) or not isinstance(face["confidence"], (float, int)) or isinstance(face["confidence"], bool) or not math.isfinite(face["confidence"]) or not 0 <= face["confidence"] <= 1:
                raise ValueError("invalid prediction")
            flattened.append((face["confidence"], identity, index, face["bbox"]))
    if seen != set(ground_truth):
        raise ValueError("every annotated image needs a prediction entry, including zero-face results")
    flattened.sort(key=lambda item: (-item[0], item[1], item[2]))
    total_gt = sum(len(boxes) for boxes in ground_truth.values())
    ap = {}
    counts = None
    size_counts = {"small_under_32px": [0, 0], "medium_32_to_96px": [0, 0], "large_96px_and_above": [0, 0]}
    def size_group(box):
        size = min(box[2:])
        return "small_under_32px" if size < 32 else ("medium_32_to_96px" if size < 96 else "large_96px_and_above")
    for boxes in ground_truth.values():
        for box in boxes:
            size_counts[size_group(box)][1] += 1
    for threshold in np.arange(.5, .96, .05):
        matched = {key: set() for key in ground_truth}
        tp, fp = [], []
        ignored_predictions = 0
        for _, identity, _, box in flattened:
            candidates = [(iou(box, b), index) for index, b in enumerate(ground_truth[identity]) if index not in matched[identity]]
            overlap, match = max(candidates, default=(0, -1), key=lambda item: (item[0], -item[1]))
            if overlap >= threshold:
                matched[identity].add(match)
                tp.append(1)
                fp.append(0)
                if abs(threshold - .5) < 1e-8:
                    size_counts[size_group(ground_truth[identity][match])][0] += 1
            elif any(iou(box, b) >= threshold for b in ignored[identity]):
                ignored_predictions += 1
            else:
                tp.append(0)
                fp.append(1)
        cumulative_tp, cumulative_fp = np.cumsum(tp), np.cumsum(fp)
        precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1)
        recall = cumulative_tp / max(total_gt, 1)
        # Interpolated 101-point AP, with an explicit zero value for missed recall.
        interpolated = [float(np.max(precision[recall >= level])) if np.any(recall >= level) else 0.0 for level in np.linspace(0, 1, 101)]
        ap[f"{threshold:.2f}"] = float(np.mean(interpolated)) if total_gt else None
        if abs(threshold - .5) < 1e-8:
            true_positive, false_positive = sum(tp), sum(fp)
            counts = {"true_positives": true_positive, "false_positives": false_positive,
                      "false_negatives": total_gt - true_positive, "ignored_predictions": ignored_predictions,
                      "precision": true_positive / max(true_positive + false_positive, 1),
                      "recall": true_positive / total_gt if total_gt else None}
    return {"images": len(ground_truth), "ground_truth_faces": total_gt, "detections": len(flattened),
            "AP50": ap["0.50"], "AP75": ap["0.75"], "mAP50_95": float(np.mean(list(ap.values()))) if total_gt else None,
            "AP_by_iou": ap, "counts_at_50": counts,
            "recall_by_face_size_at_50": {key: {"matched": values[0], "ground_truth": values[1], "recall": values[0] / values[1] if values[1] else None} for key, values in size_counts.items()},
            "method": "One face class; greedy confidence matching, ignored boxes, interpolated 101-point AP; no COCO max-detections limit."}
