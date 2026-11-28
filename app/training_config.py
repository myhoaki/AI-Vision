"""Independent task-specific training defaults and metadata helpers."""
from __future__ import annotations

from copy import deepcopy
from typing import Any

TASK_TRAINING_DEFAULTS: dict[str, dict[str, Any]] = {
    "container_detector": {
        "taskType": "container_detector",
        "datasetSource": "container_detector",
        "label": "Container Detection",
        "classNames": ["container"],
        "defaultImageSize": 640,
        "defaultBatch": 4,
        "defaultEpochs": 50,
        "defaultBaseModel": "yolo26n.pt",
        "defaultInferenceImageSize": 640,
        "allowedImageSizes": [320, 416, 512, 640, 960, 1280],
    },
    "casting_holes": {
        "taskType": "casting_holes",
        "datasetSource": "casting_holes",
        "label": "Casting Hole Detection",
        "classNames": ["casting_hole"],
        "defaultImageSize": 1280,
        "defaultBatch": 2,
        "defaultEpochs": 50,
        "defaultBaseModel": "yolo26n.pt",
        "defaultInferenceImageSize": 1280,
        "allowedImageSizes": [320, 416, 512, 640, 960, 1280],
    },
}


def normalize_dataset_source(raw: str | None) -> str:
    """Return canonical datasetSource ('container_detector' or 'casting_holes')."""
    if raw and "casting" in str(raw).strip().lower():
        return "casting_holes"
    return "container_detector"


def task_defaults(dataset_source: str | None) -> dict[str, Any]:
    """Return a copy of the independent training defaults for a task."""
    key = normalize_dataset_source(dataset_source)
    return deepcopy(TASK_TRAINING_DEFAULTS[key])


def resolve_training_image_size(job: dict[str, Any] | None, dataset_source: str | None = None) -> int:
    """Resolve training image size from job metadata or task-specific fallback."""
    data = job if isinstance(job, dict) else {}
    src = normalize_dataset_source(
        dataset_source
        or data.get("datasetSource")
        or (data.get("request") or {}).get("datasetSource")
        or data.get("taskType")
    )
    config = data.get("config") if isinstance(data.get("config"), dict) else {}
    request = data.get("request") if isinstance(data.get("request"), dict) else {}
    for candidate in (
        data.get("imageSize"),
        config.get("imgsz"),
        config.get("imageSize"),
        request.get("imageSize"),
    ):
        if isinstance(candidate, (int, float)) and int(candidate) > 0:
            return int(candidate)
    return int(TASK_TRAINING_DEFAULTS[src]["defaultImageSize"])


def format_training_error(error: Exception, image_size: int, batch: int) -> str:
    """Format training exceptions with actionable OOM guidance without shrinking imageSize."""
    message = str(error).strip() or error.__class__.__name__
    lowered = message.lower()
    if isinstance(error, MemoryError) or any(
        token in lowered for token in ("out of memory", "cuda error: out of memory", "not enough memory", "can't allocate memory")
    ):
        suggested_batch = max(1, batch // 2)
        hint = (
            f"Insufficient memory at {image_size}px with batch={batch}. "
            + (
                f"Reduce batch size (for example, to {suggested_batch}) rather than shrinking image size."
                if batch > 1
                else "Close other memory-intensive processes or use a device with more RAM/VRAM."
            )
        )
        return f"{hint} Details: {message[:600]}"
    return message[:1200]
