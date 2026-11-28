"""Shared multi-stage inference resolution, cropping, ONNX preprocessing, and decoding."""
from __future__ import annotations

import math
from typing import Any

from app import training_config


def resolve_stage_image_size(
    dataset_source: str,
    override_size: int | None = None,
    model_image_size: int | None = None,
    dynamic: bool = False,
) -> int:
    """Resolve the inference resolution for a specific detection stage.

    Stage defaults are independent:
    - container_detector -> 640
    - casting_holes -> 1280
    """
    normalized = training_config.normalize_dataset_source(dataset_source)
    stage_default = int(training_config.task_defaults(normalized)["defaultInferenceImageSize"])
    if override_size is not None and int(override_size) > 0:
        return int(override_size)
    if model_image_size is not None and int(model_image_size) > 0:
        # Never let a generic 640px placeholder silently downscale a dynamic casting-hole model.
        if normalized == "casting_holes" and dynamic and int(model_image_size) < stage_default:
            return stage_default
        return int(model_image_size)
    return stage_default


def crop_container_region(
    image_width: int,
    image_height: int,
    box: dict[str, Any],
    crop_padding: float,
) -> tuple[int, int, int, int] | None:
    """Compute a padded crop box clipped safely to original-image bounds."""
    if image_width <= 0 or image_height <= 0:
        return None
    x1 = float(box["x1"])
    y1 = float(box["y1"])
    x2 = float(box["x2"])
    y2 = float(box["y2"])
    pad_x = max(0.0, x2 - x1) * crop_padding
    pad_y = max(0.0, y2 - y1) * crop_padding
    cx1 = max(0, math.floor(x1 - pad_x))
    cy1 = max(0, math.floor(y1 - pad_y))
    cx2 = min(image_width, math.ceil(x2 + pad_x))
    cy2 = min(image_height, math.ceil(y2 + pad_y))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return cx1, cy1, cx2, cy2


def prepare_onnx_input(
    bgr: Any,
    input_shape: list[Any] | tuple[Any, ...],
    fallback_size: int = 640,
) -> tuple[Any, float, int, int]:
    """Preprocess BGR image with Ultralytics-compatible centered letterboxing.

    Returns `(tensor_nchw_float32, scale, pad_x, pad_y)`.
    """
    import cv2
    import numpy as np

    h, w = bgr.shape[:2]
    fixed_hw = (
        len(input_shape) == 4
        and isinstance(input_shape[2], int)
        and isinstance(input_shape[3], int)
        and input_shape[2] > 0
        and input_shape[3] > 0
    )
    if fixed_hw:
        in_h, in_w = int(input_shape[2]), int(input_shape[3])
        scale = min(in_w / w, in_h / h)
        nw = max(1, min(in_w, int(round(w * scale))))
        nh = max(1, min(in_h, int(round(h * scale))))
        canvas = np.full((in_h, in_w, 3), 114, dtype=np.uint8)
    else:
        target_size = int(fallback_size or 640)
        scale = target_size / max(h, w)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        nw32 = (nw + 31) // 32 * 32
        nh32 = (nh + 31) // 32 * 32
        canvas = np.full((nh32, nw32, 3), 114, dtype=np.uint8)

    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x = (canvas.shape[1] - nw) // 2
    pad_y = (canvas.shape[0] - nh) // 2
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]), scale, pad_x, pad_y


def decode_onnx_output(
    raw_output: Any,
    scale: float,
    width: int,
    height: int,
    confidence: float,
    max_det: int = 10,
    pad_x: int = 0,
    pad_y: int = 0,
):
    """Decode end-to-end (1, N, 6) or raw (1, 5, anchors) ONNX YOLO outputs."""
    import numpy as np

    arr = np.asarray(raw_output)
    inv_scale = 1.0 / scale if scale > 0 else 1.0

    if arr.ndim == 3 and arr.shape[2] == 6:
        rows = arr[0]
        if rows.size == 0:
            return np.zeros((0, 5), dtype=np.float32)
        valid = np.isfinite(rows[:, :5]).all(axis=1) & (rows[:, 4] >= confidence)
        rows = rows[valid]
        if len(rows) == 0:
            return np.zeros((0, 5), dtype=np.float32)
        boxes = rows[:, :4].astype(np.float32).copy()
        if pad_x:
            boxes[:, [0, 2]] -= float(pad_x)
        if pad_y:
            boxes[:, [1, 3]] -= float(pad_y)
        boxes *= inv_scale
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, max(0, width - 1))
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, max(0, height - 1))
        scores = rows[:, 4].astype(np.float32)
        keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        if not np.any(keep):
            return np.zeros((0, 5), dtype=np.float32)
        detections = np.column_stack([boxes[keep], scores[keep]])
        return detections[np.argsort(-detections[:, 4])][:max_det]

    from sliding_inference_final import decode

    detections = decode(arr, scale, width, height, confidence)
    if len(detections) == 0:
        return detections
    if pad_x or pad_y:
        detections = detections.copy()
        detections[:, [0, 2]] -= float(pad_x) * inv_scale
        detections[:, [1, 3]] -= float(pad_y) * inv_scale
        detections[:, [0, 2]] = np.clip(detections[:, [0, 2]], 0, max(0, width - 1))
        detections[:, [1, 3]] = np.clip(detections[:, [1, 3]], 0, max(0, height - 1))
        keep = (detections[:, 2] > detections[:, 0]) & (detections[:, 3] > detections[:, 1])
        detections = detections[keep]
        if len(detections) == 0:
            return detections
    return detections[np.argsort(-detections[:, 4])][:max_det]


def run_onnx_on_bgr(
    bgr: Any,
    session: Any,
    descriptor: dict[str, Any],
    confidence: float,
    max_det: int,
    offset: tuple[int, int] = (0, 0),
    class_name: str = "container",
    target_size: int | None = None,
) -> list[dict[str, Any]]:
    """Run ONNX inference on a BGR image or crop and map coordinates by `offset`."""
    input_meta = session.get_inputs()[0]
    dataset_source = str(descriptor.get("datasetSource") or "container_detector")
    fallback = resolve_stage_image_size(
        dataset_source,
        override_size=target_size,
        model_image_size=descriptor.get("imageSize"),
        dynamic=bool(descriptor.get("dynamic")),
    )
    tensor, scale, pad_x, pad_y = prepare_onnx_input(
        bgr,
        getattr(input_meta, "shape", ()),
        fallback,
    )
    raw_output = session.run(None, {input_meta.name: tensor})[0]
    crop_h, crop_w = bgr.shape[:2]
    detections = decode_onnx_output(
        raw_output,
        scale,
        crop_w,
        crop_h,
        confidence,
        max_det,
        pad_x=pad_x,
        pad_y=pad_y,
    )
    ox, oy = offset
    return [
        {
            "x1": float(box[0]) + ox,
            "y1": float(box[1]) + oy,
            "x2": float(box[2]) + ox,
            "y2": float(box[3]) + oy,
            "confidence": float(box[4]),
            "className": class_name,
        }
        for box in detections
    ]
