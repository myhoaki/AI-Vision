"""ONNX model benchmarking, detection metrics, and visual error analysis."""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from threading import Event
from typing import Any, Callable

from app import inference_pipeline

_RUN_ID_RE = re.compile(r"^[a-f0-9]{32}$")
_IOU_THRESHOLDS = [round(0.5 + 0.05 * step, 2) for step in range(10)]


class BenchmarkCancelled(RuntimeError):
    """Raised when a running ONNX comparison benchmark is cancelled."""


def yolo_norm_to_xyxy(box: tuple[float, float, float, float] | list[float], width: int, height: int) -> dict[str, float]:
    """Convert normalized YOLO (cx, cy, w, h) into pixel xyxy dict."""
    cx, cy, bw, bh = (float(v) for v in box)
    x1 = max(0.0, min(float(width), (cx - bw / 2.0) * width))
    y1 = max(0.0, min(float(height), (cy - bh / 2.0) * height))
    x2 = max(0.0, min(float(width), (cx + bw / 2.0) * width))
    y2 = max(0.0, min(float(height), (cy + bh / 2.0) * height))
    return {"x1": x1, "y1": y1, "x2": max(x1, x2), "y2": max(y1, y2)}


def compute_iou(box_a: dict[str, float], box_b: dict[str, float]) -> float:
    """Compute intersection-over-union between two xyxy bounding boxes."""
    ix1 = max(float(box_a["x1"]), float(box_b["x1"]))
    iy1 = max(float(box_a["y1"]), float(box_b["y1"]))
    ix2 = min(float(box_a["x2"]), float(box_b["x2"]))
    iy2 = min(float(box_a["y2"]), float(box_b["y2"]))
    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a["x2"]) - float(box_a["x1"])) * max(0.0, float(box_a["y2"]) - float(box_a["y1"]))
    area_b = max(0.0, float(box_b["x2"]) - float(box_b["x1"])) * max(0.0, float(box_b["y2"]) - float(box_b["y1"]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _average_precision_at_iou(
    gt_by_image: dict[str, list[dict[str, float]]],
    all_preds: list[tuple[str, dict[str, Any]]],
    total_gt: int,
    iou_threshold: float,
) -> float:
    if total_gt == 0:
        return 1.0 if not all_preds else 0.0
    if not all_preds:
        return 0.0

    matched_gt: dict[str, set[int]] = {path: set() for path in gt_by_image}
    tp_flags: list[int] = []
    fp_flags: list[int] = []

    for path, pred in all_preds:
        gt_boxes = gt_by_image.get(path) or []
        used = matched_gt.setdefault(path, set())
        best_iou = 0.0
        best_idx = -1
        for idx, gt_box in enumerate(gt_boxes):
            if idx in used:
                continue
            iou = compute_iou(pred, gt_box)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0:
            used.add(best_idx)
            tp_flags.append(1)
            fp_flags.append(0)
        else:
            tp_flags.append(0)
            fp_flags.append(1)

    cum_tp = 0
    cum_fp = 0
    precisions: list[float] = []
    recalls: list[float] = []
    for tp, fp in zip(tp_flags, fp_flags):
        cum_tp += tp
        cum_fp += fp
        denom = cum_tp + cum_fp
        precisions.append(cum_tp / denom if denom > 0 else 0.0)
        recalls.append(cum_tp / total_gt)

    # 101-point COCO interpolation
    ap = 0.0
    for r_step in range(101):
        r_thresh = r_step / 100.0
        p_max = max((p for p, r in zip(precisions, recalls) if r >= r_thresh), default=0.0)
        ap += p_max
    return ap / 101.0


def evaluate_model_predictions(
    gt_by_image: dict[str, list[dict[str, float]]],
    preds_by_image: dict[str, list[dict[str, Any]]],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute detection metrics and per-image TP/FP/FN matches."""
    total_gt = sum(len(boxes) for boxes in gt_by_image.values())
    tp_count = 0
    fp_count = 0
    fn_count = 0
    per_image: dict[str, dict[str, Any]] = {}

    for path, gt_boxes in gt_by_image.items():
        raw_preds = preds_by_image.get(path) or []
        active_preds = sorted(
            [p for p in raw_preds if float(p.get("confidence", 0.0)) >= conf_threshold],
            key=lambda item: float(item.get("confidence", 0.0)),
            reverse=True,
        )
        matched_gt: set[int] = set()
        annotated_preds: list[dict[str, Any]] = []
        img_tp = 0
        img_fp = 0

        for pred in active_preds:
            best_iou = 0.0
            best_idx = -1
            for idx, gt_box in enumerate(gt_boxes):
                if idx in matched_gt:
                    continue
                iou = compute_iou(pred, gt_box)
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx >= 0:
                matched_gt.add(best_idx)
                img_tp += 1
                annotated_preds.append({**pred, "match": "tp", "matchedGtIndex": best_idx, "iou": round(best_iou, 4)})
            else:
                img_fp += 1
                annotated_preds.append({**pred, "match": "fp", "matchedGtIndex": None, "iou": round(best_iou, 4)})

        missed = [idx for idx in range(len(gt_boxes)) if idx not in matched_gt]
        img_fn = len(missed)
        tp_count += img_tp
        fp_count += img_fp
        fn_count += img_fn
        per_image[path] = {
            "predictions": annotated_preds,
            "missedGtIndices": missed,
            "tp": img_tp,
            "fp": img_fp,
            "fn": img_fn,
        }

    precision = tp_count / (tp_count + fp_count) if (tp_count + fp_count) > 0 else 0.0
    recall = tp_count / total_gt if total_gt > 0 else (1.0 if fp_count == 0 else 0.0)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Pool all predictions for PR curves / mAP
    pooled: list[tuple[str, dict[str, Any]]] = [
        (path, pred)
        for path in gt_by_image
        for pred in (preds_by_image.get(path) or [])
    ]
    pooled.sort(key=lambda pair: float(pair[1].get("confidence", 0.0)), reverse=True)

    ap_values = [_average_precision_at_iou(gt_by_image, pooled, total_gt, thresh) for thresh in _IOU_THRESHOLDS]
    map50 = ap_values[0] if ap_values else 0.0
    map50_95 = sum(ap_values) / len(ap_values) if ap_values else 0.0

    return {
        "metrics": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "map50": round(map50, 4),
            "map50_95": round(map50_95, 4),
            "tp": tp_count,
            "fp": fp_count,
            "fn": fn_count,
            "totalGt": total_gt,
            "totalPred": tp_count + fp_count,
        },
        "perImage": per_image,
    }


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, math.ceil(pct * len(sorted_values)) - 1))
    return float(sorted_values[idx])


def benchmark_onnx_model(
    image_items: list[dict[str, Any]],
    session: Any,
    descriptor: dict[str, Any],
    conf_threshold: float = 0.25,
    max_det: int = 100,
    eval_conf_threshold: float = 0.05,
    cancel_event: Event | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Run an ONNX model over all test images, measuring accuracy and latency."""
    import cv2

    input_meta = session.get_inputs()[0]
    input_shape = getattr(input_meta, "shape", ())
    dataset_source = str(descriptor.get("datasetSource") or "container_detector")
    target_size = inference_pipeline.resolve_stage_image_size(
        dataset_source,
        model_image_size=descriptor.get("imageSize"),
        dynamic=bool(descriptor.get("dynamic")),
    )
    decode_conf = min(float(conf_threshold), float(eval_conf_threshold))

    gt_by_image: dict[str, list[dict[str, float]]] = {}
    preds_by_image: dict[str, list[dict[str, Any]]] = {}
    raw_latencies: list[float] = []
    total_latencies: list[float] = []
    total_count = len(image_items)

    for index, item in enumerate(image_items, start=1):
        if cancel_event is not None and cancel_event.is_set():
            raise BenchmarkCancelled("Comparison benchmark cancelled by user")

        path = str(item["path"])
        file_path = Path(item["filePath"])
        bgr = cv2.imread(str(file_path))
        if bgr is None:
            raise ValueError(f"Could not read test image: {path}")
        height, width = bgr.shape[:2]

        gt_boxes = [
            yolo_norm_to_xyxy(box, width, height)
            for box in (item.get("gtBoxes") or [])
        ]
        gt_by_image[path] = gt_boxes

        t_total_start = time.perf_counter()
        tensor, scale, pad_x, pad_y = inference_pipeline.prepare_onnx_input(
            bgr,
            input_shape,
            target_size,
        )
        t_raw_start = time.perf_counter()
        raw_output = session.run(None, {input_meta.name: tensor})[0]
        t_raw_end = time.perf_counter()

        decoded = inference_pipeline.decode_onnx_output(
            raw_output,
            scale,
            width,
            height,
            decode_conf,
            max_det,
            pad_x=pad_x,
            pad_y=pad_y,
        )
        t_total_end = time.perf_counter()

        raw_latencies.append((t_raw_end - t_raw_start) * 1000.0)
        total_latencies.append((t_total_end - t_total_start) * 1000.0)

        preds_by_image[path] = [
            {
                "x1": round(float(box[0]), 2),
                "y1": round(float(box[1]), 2),
                "x2": round(float(box[2]), 2),
                "y2": round(float(box[3]), 2),
                "confidence": round(float(box[4]), 4),
                "className": "container",
            }
            for box in decoded
        ]

        if progress_callback is not None:
            progress_callback(index, total_count)

    evaluation = evaluate_model_predictions(
        gt_by_image,
        preds_by_image,
        conf_threshold=conf_threshold,
        iou_threshold=0.50,
    )

    sorted_raw = sorted(raw_latencies)
    sorted_total = sorted(total_latencies)
    avg_raw = sum(raw_latencies) / len(raw_latencies) if raw_latencies else 0.0
    avg_total = sum(total_latencies) / len(total_latencies) if total_latencies else 0.0

    fixed_hw = (
        len(input_shape) == 4
        and isinstance(input_shape[2], int)
        and isinstance(input_shape[3], int)
        and input_shape[2] > 0
        and input_shape[3] > 0
    )
    resolved_res = int(input_shape[2]) if fixed_hw else int(target_size)

    return {
        "model": {
            "id": descriptor["id"],
            "name": descriptor["name"],
            "architecture": descriptor.get("architecture") or "YOLO",
            "inputResolution": resolved_res,
            "dynamic": bool(descriptor.get("dynamic")),
            "sizeBytes": int(descriptor.get("sizeBytes") or 0),
        },
        "metrics": {
            **evaluation["metrics"],
            "avgRawMs": round(avg_raw, 2),
            "p95RawMs": round(_percentile(sorted_raw, 0.95), 2),
            "rawFps": round(1000.0 / avg_raw, 2) if avg_raw > 0 else 0.0,
            "avgTotalMs": round(avg_total, 2),
            "p95TotalMs": round(_percentile(sorted_total, 0.95), 2),
            "totalFps": round(1000.0 / avg_total, 2) if avg_total > 0 else 0.0,
            "sizeBytes": int(descriptor.get("sizeBytes") or 0),
        },
        "perImage": evaluation["perImage"],
        "gtByImage": gt_by_image,
    }


def comparison_dir(runs_dir: Path) -> Path:
    path = runs_dir / "comparisons"
    path.mkdir(parents=True, exist_ok=True)
    return path


def comparison_file(runs_dir: Path, run_id: str) -> Path:
    if not _RUN_ID_RE.fullmatch(run_id):
        raise ValueError("Invalid comparison run ID")
    return comparison_dir(runs_dir) / f"{run_id}.json"


def save_comparison_run(runs_dir: Path, payload: dict[str, Any]) -> None:
    target = comparison_file(runs_dir, str(payload["id"]))
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(target)


def load_comparison_run(runs_dir: Path, run_id: str) -> dict[str, Any] | None:
    target = comparison_file(runs_dir, run_id)
    if not target.is_file():
        return None
    return json.loads(target.read_text(encoding="utf-8"))


def list_comparison_runs(runs_dir: Path) -> list[dict[str, Any]]:
    directory = comparison_dir(runs_dir)
    rows: list[dict[str, Any]] = []
    for file_path in sorted(directory.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        if not _RUN_ID_RE.fullmatch(file_path.stem):
            continue
        try:
            data = json.loads(file_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rows.append({
            "id": data.get("id"),
            "status": data.get("status"),
            "datasetId": data.get("datasetId"),
            "datasetName": data.get("datasetName"),
            "confidence": data.get("confidence"),
            "imageCount": data.get("imageCount"),
            "annotatedCount": data.get("annotatedCount"),
            "negativeCount": data.get("negativeCount"),
            "createdAt": data.get("createdAt"),
            "finishedAt": data.get("finishedAt"),
            "models": [entry.get("model") for entry in (data.get("results") or [])],
            "progress": data.get("progress"),
            "error": data.get("error"),
        })
    return rows
