from __future__ import annotations

import hashlib
import csv
import json
import math
import os
import platform
import random
import re
import resource as resource_usage
import shutil
import sqlite3
import tempfile
import threading
import time
import traceback
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from app import dataset_catalog
from app import job_queue

ROOT = Path(__file__).parent
DATASET_ROOT = Path(os.getenv("DATASET_ROOT", "/dataset")).resolve()
RUNS_DIR = Path(os.getenv("RUNS_DIR", "/runs")).resolve()
SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
_lock = threading.RLock()
_catalog_lock = threading.RLock()
_active_training: str | None = None
_model_lock = threading.Lock()
_loaded_model: tuple[str, Any] | None = None
_onnx_model_lock = threading.Lock()
_onnx_sessions: dict[str, tuple[int, Any]] = {}
_explorer_lock = threading.Lock()
_explorer_cache: dict[str, Any] | None = None
_EXPLORER_CACHE_TTL = 300.0
_THUMB_CACHE_DIR = Path(tempfile.gettempdir()) / "ai-vision-dataset-thumbs"
_export_lock = threading.Lock()
_active_export: str | None = None
OBSERVABILITY_ONLY = os.getenv("OBSERVABILITY_ONLY", "0").lower() in {"1", "true", "yes"}
LABELER_DB = Path(os.getenv("LABELER_DB", "/labeler-data/container-labeler.sqlite3"))
app = FastAPI(title="AI Vision Demo", version="1.0.0")


def inference_model_path() -> Path:
    configured = os.getenv("INFERENCE_MODEL_PATH")
    if configured:
        return Path(configured).expanduser().resolve()
    return (ROOT.parent.parent / "Container-Inference" / "best.onnx").resolve()


def list_onnx_models() -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    default_path = inference_model_path()
    if default_path.is_file():
        models.append({
            "id": "default",
            "name": f"{default_path.name} · Container-Inference",
            "filename": default_path.name,
            "source": "container-inference",
            "checkpointId": None,
            "datasetSource": "container_detector",
            "imageSize": 1280,
            "dynamic": True,
            "opset": 17,
            "sizeBytes": default_path.stat().st_size,
            "createdAt": checkpoint_timestamp(default_path),
            "path": str(default_path),
        })

    checkpoint_lookup = {item["id"]: item for item in list_checkpoints()}
    exports_dir = (RUNS_DIR / "exports").resolve()
    for export in list_exports()["exports"]:
        if export.get("status") != "completed":
            continue
        export_id = str(export.get("id", ""))
        if not re.fullmatch(r"[a-f0-9]{32}", export_id):
            continue
        export_dir = (exports_dir / export_id).resolve()
        onnx_path = (export_dir / "model.onnx").resolve()
        if not onnx_path.is_relative_to(export_dir) or not onnx_path.is_file():
            continue
        checkpoint_id = str(export.get("checkpointId", ""))
        cp = checkpoint_lookup.get(checkpoint_id)
        dataset_source = export.get("datasetSource") or (cp.get("datasetSource") if cp else None)
        checkpoint_label = export.get("checkpointName") or (cp["name"] if cp else None)
        match = re.fullmatch(r"([a-f0-9]{32})-(best|last)", checkpoint_id)
        if match and (not dataset_source or not checkpoint_label):
            try:
                source_job = read_job(match.group(1))
                dataset_source = dataset_source or source_job.get("datasetSource") or (source_job.get("request") or {}).get("datasetSource")
                if not checkpoint_label:
                    base_label = Path(str(source_job.get("baseModel", "yolo"))).stem.upper()
                    checkpoint_label = f"{base_label} {match.group(2)}.pt · {match.group(1)[:8]}"
            except HTTPException:
                pass
        dataset_source = dataset_source or "container_detector"
        checkpoint_label = checkpoint_label or (checkpoint_id[:8] if checkpoint_id else "Exported ONNX")
        prefix = "Casting holes · " if dataset_source == "casting_holes" else ""
        image_size = int(export.get("imageSize") or 640)
        models.append({
            "id": export_id,
            "name": f"{prefix}{checkpoint_label} · {image_size}px · {export_id[:8]}",
            "filename": onnx_path.name,
            "source": "training-export",
            "checkpointId": checkpoint_id or None,
            "datasetSource": dataset_source,
            "imageSize": image_size,
            "dynamic": bool(export.get("dynamic")),
            "opset": export.get("opset"),
            "sizeBytes": onnx_path.stat().st_size,
            "createdAt": export.get("updatedAt") or export.get("createdAt"),
            "path": str(onnx_path),
        })
    return models


def load_inference_session(model_id: str | None = None) -> tuple[Path, Any, dict[str, Any]]:
    models = list_onnx_models()
    if model_id:
        descriptor = next((item for item in models if item["id"] == model_id), None)
        if not descriptor:
            raise HTTPException(404, "Selected ONNX model not found")
    else:
        if not models:
            raise HTTPException(503, "No ONNX inference model is available")
        descriptor = models[0]
    path = Path(descriptor["path"])
    if not path.is_file():
        raise HTTPException(503, f"ONNX inference model is unavailable: {path.name}")
    modified = path.stat().st_mtime_ns
    key = str(path)
    with _onnx_model_lock:
        cached = _onnx_sessions.get(key)
        if cached is None or cached[0] != modified:
            try:
                import onnxruntime as ort
                session = ort.InferenceSession(key, providers=["CPUExecutionProvider"])
            except Exception as error:
                raise HTTPException(503, f"Could not load ONNX inference model: {str(error)[:300]}") from error
            if len(_onnx_sessions) >= 4 and key not in _onnx_sessions:
                _onnx_sessions.pop(next(iter(_onnx_sessions)))
            _onnx_sessions[key] = (modified, session)
        return path, _onnx_sessions[key][1], descriptor


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


IGNORED_DATASET_DIRS = {".container-labeler", "_rejected", "_annotation_backups"}


def is_derived_crop_path(path: Path) -> bool:
    return ".__container_box_" in path.name or any(part in IGNORED_DATASET_DIRS for part in path.parts)


def dataset_image_root() -> Path:
    image_root = DATASET_ROOT / "images"
    return image_root if image_root.is_dir() else DATASET_ROOT


def list_images() -> list[Path]:
    image_root = dataset_image_root()
    if not image_root.is_dir():
        return []
    return sorted(
        (
            path
            for path in image_root.rglob("*")
            if path.is_file()
            and path.suffix.lower() in SUPPORTED
            and not is_derived_crop_path(path.relative_to(DATASET_ROOT))
        ),
        key=lambda path: path.relative_to(image_root).as_posix().casefold(),
    )


def safe_dataset_path(relative: str) -> Path:
    candidate = (DATASET_ROOT / relative).resolve()
    if not candidate.is_relative_to(DATASET_ROOT) or not candidate.is_file():
        raise HTTPException(404, "Dataset image not found")
    if candidate.suffix.lower() not in SUPPORTED:
        raise HTTPException(400, "Unsupported image type")
    return candidate


def job_path(job_id: str) -> Path:
    if not job_id.isalnum():
        raise HTTPException(400, "Invalid training job id")
    return RUNS_DIR / "jobs" / job_id / "job.json"


def read_job(job_id: str) -> dict[str, Any]:
    path = job_path(job_id)
    if not path.is_file():
        raise HTTPException(404, "Training job not found")
    job = json.loads(path.read_text(encoding="utf-8"))
    if job_queue.cancel_requested(path.parent):
        job["stopRequested"] = True
    return job


def save_job(job: dict[str, Any]) -> None:
    path = job_path(job["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with _lock:
        if path.is_file():
            try:
                if json.loads(path.read_text(encoding="utf-8")).get("stopRequested"):
                    job["stopRequested"] = True
            except (OSError, ValueError):
                pass
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(job, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass


def csv_epoch_metrics(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    points: list[dict[str, Any]] = []
    previous_elapsed = 0.0
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                values: dict[str, float] = {}
                for key, raw in row.items():
                    if key is None or raw is None:
                        continue
                    try:
                        value = float(raw.strip())
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(value):
                        values[key.strip()] = value
                epoch_value = values.get("epoch")
                if epoch_value is None:
                    continue
                epoch = int(epoch_value)
                elapsed = values.get("time")
                point: dict[str, Any] = {"epoch": epoch, "metrics": {k: v for k, v in values.items() if k not in {"epoch", "time"}}}
                if elapsed is not None:
                    point["elapsedTrainingSeconds"] = elapsed
                    point["epochDurationSeconds"] = max(0.0, elapsed - previous_elapsed)
                    previous_elapsed = elapsed
                points.append(point)
    except (OSError, csv.Error, UnicodeError):
        return []
    return points


def merge_epoch_metrics(job: dict[str, Any], rows: list[dict[str, Any]], recorded_at: str | None = None) -> list[dict[str, Any]]:
    existing = {int(point["epoch"]): point for point in job.get("epochMetrics", []) if isinstance(point, dict) and str(point.get("epoch", "")).isdigit()}
    inherited_through = int(job.get("resumeParentEpoch") or 0)
    inherited_from = job.get("parentRunId")
    for row in rows:
        epoch = int(row["epoch"])
        old = existing.get(epoch, {})
        point = {**old, **row}
        point.setdefault("recordedAt", recorded_at or utc_now())
        if inherited_from and epoch <= inherited_through:
            point["inherited"] = True
            point["inheritedFromRunId"] = inherited_from
        existing[epoch] = point
    return [existing[epoch] for epoch in sorted(existing)]


def append_job_event(job: dict[str, Any], level: str, message: str, source: str = "app") -> None:
    events = job.setdefault("events", [])
    events.append({"timestamp": utc_now(), "level": level.upper(), "source": source, "message": str(message)[:2000]})
    job["events"] = events[-200:]


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return str(value)


def resource_sample(previous: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any] | None]:
    try:
        cpu = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0].split()
        current = {"total": sum(map(int, cpu[1:])), "idle": int(cpu[4]) + (int(cpu[5]) if len(cpu) > 5 else 0)}
        cpu_percent = None
        if previous and current["total"] > previous["total"]:
            total_delta = current["total"] - previous["total"]
            idle_delta = current["idle"] - previous["idle"]
            cpu_percent = round(max(0.0, min(100.0, 100 * (1 - idle_delta / total_delta))), 1)
        memory = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition(":")
            if key in {"MemTotal", "MemAvailable"}:
                memory[key] = int(value.strip().split()[0]) * 1024
        total_memory = memory.get("MemTotal")
        memory_used = total_memory - memory["MemAvailable"] if total_memory and "MemAvailable" in memory else None
        try:
            cgroup_used = int(Path("/sys/fs/cgroup/memory.current").read_text().strip())
            cgroup_limit_raw = Path("/sys/fs/cgroup/memory.max").read_text().strip()
            cgroup_limit = int(cgroup_limit_raw) if cgroup_limit_raw != "max" else None
            if cgroup_limit:
                memory_used, total_memory = cgroup_used, cgroup_limit
        except (OSError, ValueError):
            pass
        process_cpu = resource_usage.getrusage(resource_usage.RUSAGE_SELF)
        cpu_seconds = process_cpu.ru_utime + process_cpu.ru_stime
        sampled_monotonic = time.monotonic()
        process_cpu_percent = None
        if previous and sampled_monotonic > previous.get("sampledMonotonic", sampled_monotonic):
            process_cpu_percent = round(max(0.0, (cpu_seconds - previous.get("processCpuSeconds", cpu_seconds)) / (sampled_monotonic - previous["sampledMonotonic"]) * 100), 1)
        current.update(processCpuSeconds=cpu_seconds, sampledMonotonic=sampled_monotonic)
        return {"cpuPercent": cpu_percent, "processCpuPercent": process_cpu_percent, "memoryTotalBytes": total_memory, "memoryAvailableBytes": memory.get("MemAvailable"), "memoryUsedBytes": memory_used, "memoryScope": "container cgroup limit/current" if Path("/sys/fs/cgroup/memory.current").is_file() else "host-visible /proc/meminfo"}, current
    except (OSError, IndexError, ValueError):
        return {}, previous


def results_csv_path(metadata: Path, job: dict[str, Any]) -> Path:
    return checkpoint_weight_dir(metadata, job).parent / "results.csv"


def metric_history(job_id: str) -> dict[str, Any]:
    metadata = job_path(job_id)
    if not metadata.is_file():
        raise HTTPException(404, "Training job not found")
    job = json.loads(metadata.read_text(encoding="utf-8"))
    history_job = dict(job)
    if not history_job.get("parentRunId") and history_job.get("initMode") == "resume":
        match = re.fullmatch(r"([a-f0-9]{32})-last", str(history_job.get("checkpointId", "")))
        if match:
            parent_id = match.group(1)
            parent_meta = RUNS_DIR / "jobs" / parent_id / "job.json"
            if parent_meta.is_file():
                parent_job = json.loads(parent_meta.read_text(encoding="utf-8"))
                parent_rows = csv_epoch_metrics(results_csv_path(parent_meta, parent_job))
                history_job["parentRunId"] = parent_id
                history_job["resumeParentEpoch"] = int(parent_job.get("epoch") or max((int(row["epoch"]) for row in parent_rows), default=0))
    points = merge_epoch_metrics(history_job, csv_epoch_metrics(results_csv_path(metadata, job)))
    if not points:
        points = job.get("epochMetrics", [])
    return {"runId": job_id, "metrics": points, "recordedAt": job.get("metricsUpdatedAt"), "source": "Ultralytics results.csv" if results_csv_path(metadata, job).is_file() else "job record"}


def backfill_job_metrics() -> None:
    jobs_dir = RUNS_DIR / "jobs"
    if not jobs_dir.is_dir():
        return
    for metadata in jobs_dir.glob("*/job.json"):
        try:
            job = json.loads(metadata.read_text(encoding="utf-8"))
            rows = csv_epoch_metrics(results_csv_path(metadata, job))
            if job.get("status") not in ACTIVE_TRAINING_STATUSES and rows and len(job.get("epochMetrics", [])) < len(rows):
                job["epochMetrics"] = merge_epoch_metrics(job, rows)
                job["metricsUpdatedAt"] = utc_now()
                save_job(job)
        except (OSError, ValueError, KeyError, TypeError):
            continue


def checkpoint_models() -> list[dict[str, Any]]:
    models = []
    jobs_dir = RUNS_DIR / "jobs"
    if not jobs_dir.is_dir():
        return models
    for metadata in jobs_dir.glob("*/job.json"):
        try:
            job = json.loads(metadata.read_text(encoding="utf-8"))
            if job.get("resumedBy"):
                continue
            best = checkpoint_weight_dir(metadata, job) / "best.pt"
            if best.is_file() and job.get("status") == "completed":
                source = job.get("datasetSource") or (job.get("request") or {}).get("datasetSource") or "container_detector"
                label = "Casting holes" if source == "casting_holes" else "Container"
                models.append({"id": job["id"], "datasetSource": source, "name": f"{label} {Path(job.get('baseModel', 'yolo26n.pt')).stem.upper()} · {job['id'][:8]}", "path": str(best), "createdAt": job.get("updatedAt"), "epochs": job.get("epochs"), "metrics": job.get("metrics", {})})
        except (OSError, ValueError, KeyError):
            continue
    return sorted(models, key=lambda model: model.get("createdAt") or "", reverse=True)


ACTIVE_TRAINING_STATUSES = {"queued", "preparing", "running", "evaluating"}
FINAL_TRAINING_STATUSES = {"completed", "failed", "cancelled", "canceled", "interrupted", "stopped"}


def checkpoint_weight_dir(metadata: Path, job: dict[str, Any]) -> Path:
    configured = job.get("checkpointOutputDir")
    if configured:
        candidate = Path(configured)
        candidate = candidate if candidate.is_absolute() else RUNS_DIR / candidate
        candidate = candidate.resolve()
        if candidate.is_relative_to(RUNS_DIR):
            return candidate

    if job.get("initMode") == "resume":
        source_id = re.fullmatch(r"([a-f0-9]{32})-last", str(job.get("checkpointId", "")))
        if source_id:
            source_job = RUNS_DIR / "jobs" / source_id.group(1)
            return source_job / "results" / "container" / "weights"

    return metadata.parent / "results" / "container" / "weights"


def checkpoint_timestamp(path: Path) -> str | None:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
    except OSError:
        return None


def is_stale_job(job: dict[str, Any], status: str | None = None) -> bool:
    if (status or str(job.get("status", ""))).lower() not in ACTIVE_TRAINING_STATUSES or not job.get("updatedAt"):
        return False
    try:
        updated = datetime.fromisoformat(str(job["updatedAt"]).replace("Z", "+00:00"))
        return (datetime.now(timezone.utc) - updated.astimezone(timezone.utc)).total_seconds() > 120
    except (ValueError, TypeError):
        return False


def recorded_training_config(metadata: Path, job: dict[str, Any]) -> dict[str, Any]:
    if isinstance(job.get("config"), dict) and job["config"]:
        return job["config"]
    args_path = results_csv_path(metadata, job).parent / "args.yaml"
    if args_path.is_file():
        try:
            import yaml
            value = yaml.safe_load(args_path.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                value["source"] = "Ultralytics args.yaml"
                return json_safe(value)
        except (OSError, ValueError, ImportError):
            pass
    keys = ("initMode", "initialModel", "baseModel", "epochs", "totalEpochs", "imageSize", "batch", "datasetFingerprint")
    return {key: job[key] for key in keys if job.get(key) is not None}


def inherited_checkpoint_metadata(metadata: Path, job: dict[str, Any]) -> dict[str, Any]:
    recorded = job.get("inheritedCheckpoint")
    if isinstance(recorded, dict) and recorded:
        return recorded
    if job.get("initMode") != "resume" or not job.get("startedAt"):
        return {}
    weight = checkpoint_weight_dir(metadata, job) / "last.pt"
    try:
        modified = datetime.fromtimestamp(weight.stat().st_mtime, timezone.utc)
        started = datetime.fromisoformat(str(job["startedAt"]).replace("Z", "+00:00"))
        if modified <= started:
            match = re.fullmatch(r"([a-f0-9]{32})-last", str(job.get("checkpointId", "")))
            return {"runId": match.group(1) if match else job.get("resumedFromJobId"), "path": str(weight), "sizeBytes": weight.stat().st_size, "modifiedAt": modified.isoformat(), "source": "inferred from checkpoint file mtime before resume start"}
    except (OSError, ValueError, TypeError):
        return {}
    return {}


def resumed_parent(metadata: Path, job: dict[str, Any]) -> tuple[str | None, int | None]:
    parent_id = job.get("parentRunId") or job.get("resumedFromJobId")
    if not parent_id:
        match = re.fullmatch(r"([a-f0-9]{32})-last", str(job.get("checkpointId", "")))
        parent_id = match.group(1) if match else None
    if not parent_id:
        return None, None
    parent_path = RUNS_DIR / "jobs" / str(parent_id) / "job.json"
    try:
        parent_job = json.loads(parent_path.read_text(encoding="utf-8"))
        epoch = parent_job.get("epoch")
        if isinstance(epoch, int):
            return str(parent_id), epoch
        rows = csv_epoch_metrics(results_csv_path(parent_path, parent_job))
        return str(parent_id), max((int(row["epoch"]) for row in rows), default=0)
    except (OSError, ValueError, KeyError, TypeError):
        return str(parent_id), None


def training_runs() -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    jobs_dir = RUNS_DIR / "jobs"
    if not jobs_dir.is_dir():
        return runs

    ready_model_ids = {model["id"] for model in checkpoint_models()}
    for metadata in jobs_dir.glob("*/job.json"):
        try:
            job = json.loads(metadata.read_text(encoding="utf-8"))
            job_id = str(job["id"])
            status = str(job.get("status", "unknown")).lower()
            status_label = (
                "TRAINING" if status in ACTIVE_TRAINING_STATUSES else
                "COMPLETED" if status == "completed" else
                "CANCELLED" if status in {"cancelled", "canceled", "interrupted", "stopped"} else
                "FAILED" if status == "failed" else
                "FAILED"
            )
            weight_dir = checkpoint_weight_dir(metadata, job)
            checkpoints = []
            for kind in (() if job.get("resumedBy") else ("best", "last")):
                path = weight_dir / f"{kind}.pt"
                if not path.is_file():
                    continue
                ready = kind == "best" and status == "completed" and job_id in ready_model_ids
                checkpoints.append({
                    "id": f"{job_id}-{kind}",
                    "ownerRunId": job_id,
                    "kind": kind,
                    "filename": path.name,
                    "sizeBytes": path.stat().st_size,
                    "lastModifiedAt": checkpoint_timestamp(path),
                    "epoch": job.get("bestEpoch") if kind == "best" else job.get("epoch"),
                    "metrics": job.get("bestMetrics", {}) if kind == "best" else job.get("metrics", {}),
                    "selectionMetric": job.get("selectionMetric") if kind == "best" else None,
                    "inheritedCheckpointAt": inherited_checkpoint_metadata(metadata, job).get("modifiedAt") if kind == "last" else None,
                    "downloadUrl": f"/api/checkpoints/{job_id}-{kind}/download",
                    "downloadAllowed": status in FINAL_TRAINING_STATUSES,
                    "interim": status in ACTIVE_TRAINING_STATUSES,
                    "readyForDetection": ready,
                    "description": "Highest validation score so far; used for detection when the run passes readiness checks." if kind == "best" else "Most recent training state; useful for continuing an interrupted run.",
                })
            last_checkpoint_update = max((item["lastModifiedAt"] for item in checkpoints if item["lastModifiedAt"]), default=None)
            created_at = job.get("createdAt")
            display_time = job.get("startedAt") or created_at
            model_name = Path(str(job.get("baseModel", "yolo26n.pt"))).stem
            model_label = f"YOLO{model_name[4:]}" if model_name.lower().startswith("yolo") else model_name
            try:
                parsed_time = datetime.fromisoformat(str(display_time).replace("Z", "+00:00")) if display_time else None
                readable_time = parsed_time.astimezone().strftime("%b %d, %Y, %H:%M") if parsed_time else None
            except (ValueError, TypeError):
                readable_time = None
            runs.append({
                "id": job_id,
                "shortId": job_id[:8],
                "name": f"{model_label} Training — {readable_time}" if readable_time else f"{model_label} Training run",
                "baseModel": model_label,
                "datasetSource": job.get("datasetSource") or (job.get("request") or {}).get("datasetSource") or "container_detector",
                "status": status,
                "statusLabel": status_label,
                "message": job.get("message"),
                "createdAt": created_at,
                "startedAt": job.get("startedAt"),
                "completedAt": job.get("completedAt") or (job.get("updatedAt") if status == "completed" else None),
                "finishedAt": job.get("finishedAt") or (job.get("updatedAt") if status in {"completed", "failed", "cancelled", "canceled", "interrupted"} else None),
                "updatedAt": job.get("updatedAt"),
                "epoch": job.get("epoch"),
                "totalEpochs": job.get("totalEpochs") or job.get("epochs"),
                "lastCheckpointUpdatedAt": last_checkpoint_update,
                "elapsedSeconds": job.get("elapsedSeconds"),
                "resources": job.get("resources", {}),
                "resourceSampledAt": job.get("resourceSampledAt"),
                "stale": is_stale_job(job, status),
                "bestMetrics": job.get("bestMetrics", {}),
                "latestMetrics": job.get("metrics", {}),
                "checkpointLineage": {"parentRunId": resumed_parent(metadata, job)[0], "resumedFrom": job.get("checkpointId"), "resumeParentEpoch": job.get("resumeParentEpoch") if job.get("resumeParentEpoch") is not None else resumed_parent(metadata, job)[1]},
                "resumedBy": job.get("resumedBy"),
                "inheritedCheckpoint": inherited_checkpoint_metadata(metadata, job),
                "bestEpoch": job.get("bestEpoch"),
                "selectionMetric": job.get("selectionMetric"),
                "testMetrics": job.get("testMetrics", {}),
                "averageEpochDurationSeconds": job.get("averageEpochDurationSeconds"),
                "recentEpochDurationSeconds": job.get("recentEpochDurationSeconds"),
                "estimatedRemainingSeconds": job.get("estimatedRemainingSeconds"),
                "recentTrainingSpeed": job.get("recentTrainingSpeed", {}),
                "environment": job.get("environment", {}),
                "config": recorded_training_config(metadata, job),
                "datasetFingerprint": job.get("datasetFingerprint"),
                "datasetDiagnostics": job.get("datasetDiagnostics", {}),
                "failureReason": job.get("failureReason"),
                "checkpoints": checkpoints,
            })
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(runs, key=lambda run: run.get("startedAt") or run.get("createdAt") or "", reverse=True)


def list_checkpoints() -> list[dict[str, Any]]:
    checkpoints: list[dict[str, Any]] = []
    jobs_dir = RUNS_DIR / "jobs"
    if jobs_dir.is_dir():
        for metadata in jobs_dir.glob("*/job.json"):
            try:
                job = json.loads(metadata.read_text(encoding="utf-8"))
                job_id = str(job["id"])
                if job.get("resumedBy"):
                    continue
                weight_dir = checkpoint_weight_dir(metadata, job)
                for kind in ("best", "last"):
                    path = weight_dir / f"{kind}.pt"
                    if not path.is_file():
                        continue
                    checkpoints.append({
                        "id": f"{job_id}-{kind}",
                        "name": f"{Path(job.get('baseModel', 'YOLO')).stem.upper()} {kind}.pt · {job_id[:8]}",
                        "filename": path.name,
                        "kind": kind,
                        "source": "training run",
                        "datasetSource": job.get("datasetSource") or (job.get("request") or {}).get("datasetSource") or "container_detector",
                        "jobStatus": job.get("status"),
                        "fineTuneAllowed": job.get("status") in FINAL_TRAINING_STATUSES,
                        "resumeAllowed": kind == "last" and job.get("status") in {"failed", "interrupted", "stopped", "cancelled"},
                        "createdAt": job.get("updatedAt"),
                        "sizeBytes": path.stat().st_size,
                        "lastModifiedAt": checkpoint_timestamp(path),
                        "downloadAllowed": job.get("status") in FINAL_TRAINING_STATUSES,
                        "interim": job.get("status") in ACTIVE_TRAINING_STATUSES,
                        "downloadUrl": f"/api/checkpoints/{job_id}-{kind}/download",
                    })
            except (OSError, ValueError, KeyError):
                continue
    uploads_dir = RUNS_DIR / "checkpoints"
    if uploads_dir.is_dir():
        for metadata in uploads_dir.glob("upload-*.json"):
            try:
                saved = json.loads(metadata.read_text(encoding="utf-8"))
                path = uploads_dir / f"{metadata.stem}.pt"
                if path.is_file():
                    checkpoints.append({
                        "id": metadata.stem,
                        "name": saved.get("name", path.name),
                        "filename": path.name,
                        "kind": "uploaded",
                        "source": "uploaded checkpoint",
                        "fineTuneAllowed": True,
                        "resumeAllowed": False,
                        "createdAt": saved.get("createdAt"),
                        "sizeBytes": path.stat().st_size,
                        "lastModifiedAt": checkpoint_timestamp(path),
                        "downloadAllowed": True,
                        "interim": False,
                        "downloadUrl": f"/api/checkpoints/{metadata.stem}/download",
                    })
            except (OSError, ValueError):
                continue
    return sorted(checkpoints, key=lambda item: item.get("createdAt") or "", reverse=True)


def resolve_checkpoint(checkpoint_id: str) -> tuple[Path, dict[str, Any]]:
    upload_match = re.fullmatch(r"upload-[a-f0-9]{32}", checkpoint_id)
    if upload_match:
        directory = RUNS_DIR / "checkpoints"
        path = directory / f"{checkpoint_id}.pt"
        metadata_path = directory / f"{checkpoint_id}.json"
        if not path.is_file() or not metadata_path.is_file():
            raise HTTPException(404, "Uploaded checkpoint not found")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        return path, {"id": checkpoint_id, **metadata, "kind": "uploaded", "resumeAllowed": False}
    match = re.fullmatch(r"([a-f0-9]{32})-(best|last)", checkpoint_id)
    if not match:
        raise HTTPException(400, "Invalid checkpoint id")
    job_id, kind = match.groups()
    job = read_job(job_id)
    successor_id = job.get("resumedBy")
    if successor_id:
        try:
            successor = read_job(str(successor_id))
        except HTTPException:
            successor = {}
        if successor.get("status") in ACTIVE_TRAINING_STATUSES:
            raise HTTPException(409, "This checkpoint is being updated by a resumed training run. Use its current run checkpoint after training stops.")
    if job.get("status") not in FINAL_TRAINING_STATUSES:
        raise HTTPException(409, "This checkpoint is not finalized yet and may still be changing. Download it after the training run stops.")
    path = checkpoint_weight_dir(job_path(job_id), job) / f"{kind}.pt"
    if not path.is_file():
        raise HTTPException(404, "Training checkpoint not found")
    descriptor = {"id": checkpoint_id, "jobId": job_id, "kind": kind, "jobStatus": job.get("status"), "resumeAllowed": kind == "last" and job.get("status") in {"failed", "interrupted", "stopped", "cancelled"} and not job.get("resumedBy")}
    return path, descriptor


def export_job_path(export_id: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{32}", export_id):
        raise HTTPException(400, "Invalid export id")
    return RUNS_DIR / "exports" / f"{export_id}.json"


def save_export(job: dict[str, Any]) -> None:
    path = export_job_path(job["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(job, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def selected_model(model_id: str | None = None, dataset_source: str = "container_detector") -> tuple[str, Any]:
    global _loaded_model
    models = [m for m in checkpoint_models() if m.get("datasetSource", "container_detector") == dataset_source]
    match = next((model for model in models if model["id"] == model_id), None) if model_id else (models[0] if models else None)
    if not match:
        raise HTTPException(409 if not models else 404, ("Train a casting-hole detector before running inference" if dataset_source == "casting_holes" else "Train a container detector before running inference") if not models else "Trained model not found")
    path = match["path"]
    with _model_lock:
        if _loaded_model and _loaded_model[0] == path:
            return path, _loaded_model[1]
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise HTTPException(503, "Ultralytics is unavailable in this runtime") from error
        model = YOLO(path)
        _loaded_model = (path, model)
        return path, model


class TrainRequest(BaseModel):
    epochs: int = Field(default=50, ge=1, le=300)
    imageSize: int = Field(default=640, ge=320, le=1280)
    batch: int = Field(default=4, ge=1, le=32)
    baseModel: str = Field(default="yolo26n.pt", pattern=r"^yolo26[nsmlx]\.pt$")
    initMode: str = Field(default="base", pattern=r"^(base|finetune|resume)$")
    checkpointId: str | None = None
    datasetSource: str = Field(default="container_detector", pattern=r"^(container_detector|casting_holes)$")


def label_for(image: Path, image_root: Path, labels_root: Path) -> Path:
    relative = image.relative_to(image_root)
    label = (labels_root / relative).with_suffix(".txt")
    if not label.is_file():
        label = labels_root / f"{image.stem}.txt"
    return label


def validated_boxes(path: Path) -> list[tuple[float, float, float, float]]:
    if not path.is_file():
        return []
    boxes: list[tuple[float, float, float, float]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        try:
            class_id, cx, cy, width, height = map(float, fields)
        except ValueError:
            raise ValueError(f"Invalid YOLO label at {path.name}:{number}") from None
        if len(fields) != 5 or class_id != 0 or not class_id.is_integer():
            raise ValueError(f"Expected class 0 and five YOLO values at {path.name}:{number}")
        if width <= 0 or height <= 0 or min(cx - width / 2, cy - height / 2) < 0 or max(cx + width / 2, cy + height / 2) > 1:
            raise ValueError(f"Out-of-range YOLO box at {path.name}:{number}")
        boxes.append((cx, cy, width, height))
    return boxes


def dataset_catalog_path() -> Path:
    return RUNS_DIR / "datasets" / "catalog.sqlite3"


def open_dataset_catalog(read_only: bool = False) -> sqlite3.Connection:
    path=dataset_catalog_path()
    if read_only:
        connection=sqlite3.connect(f"file:{path}?mode=ro",uri=True,timeout=30)
        connection.row_factory=sqlite3.Row
        return connection
    return dataset_catalog.connect(path)


def migrate_legacy_training_records(db: sqlite3.Connection) -> None:
    """Keep old JSON jobs addressable while marking unrecoverable manifests explicitly."""
    candidates = [("container_detector", RUNS_DIR / "jobs")]
    for model_key, root in candidates:
        if not root.is_dir():
            continue
        for job_file in root.glob("*/job.json"):
            try:
                job = json.loads(job_file.read_text(encoding="utf-8"))
                run_id = str(job.get("id") or job_file.parent.name)
                if str(job.get("status", "")).lower() in ACTIVE_TRAINING_STATUSES:
                    continue
                if db.execute("SELECT 1 FROM training_runs WHERE run_id=?", (run_id,)).fetchone():
                    continue
                counts = job.get("splitCounts") or {}
                train = int(counts.get("train", 0) or 0)
                validation = int(counts.get("validation", counts.get("val", 0)) or 0)
                test = int(counts.get("test", 0) or 0)
                version_id = f"legacy-{run_id}"
                dataset_id = f"legacy:{job.get('datasetId') or 'unknown'}:{run_id}"
                manifest = {"legacy": True, "reconciled": False,
                            "reason": "This run predates immutable dataset manifests; its exact source images or annotation revisions cannot be proven from the saved job record.",
                            "oldDatasetPath": job.get("datasetPath"), "splitCounts": counts}
                db.execute("INSERT OR IGNORE INTO dataset_versions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (version_id, dataset_id, 1, model_key, job.get("createdAt") or utc_now(), "{}", train, validation, test, 0,
                     0, json.dumps(manifest, sort_keys=True)))
                db.execute("INSERT OR IGNORE INTO training_runs(run_id,model_key,dataset_version_id,legacy_dataset_id,started_at) VALUES (?,?,?,?,?)",
                    (run_id, model_key, version_id, str(job.get("datasetId") or "legacy"), job.get("startedAt")))
            except (OSError, ValueError, TypeError):
                continue
    db.execute("INSERT OR IGNORE INTO schema_migrations VALUES (2,?)", (utc_now(),))
    db.commit()


def sync_dataset_catalog() -> dict[str, Any]:
    with _catalog_lock:
        return _sync_dataset_catalog()


def _sync_dataset_catalog() -> dict[str, Any]:
    """Index the read-only original dataset; binaries remain in their source location."""
    image_root = dataset_image_root()
    labels_root = DATASET_ROOT / "labels"
    now = utc_now()
    db = dataset_catalog.connect(dataset_catalog_path())
    path_ids: dict[str, str] = {}
    image_hashes: dict[str, str] = {}
    try:
        db.execute("UPDATE image_sources SET active=0 WHERE dataset_source='server dataset'")
        for image in list_images():
            relative = image.relative_to(DATASET_ROOT).as_posix()
            stat = image.stat()
            known = db.execute("SELECT s.image_id,s.mtime_ns,i.byte_size FROM image_sources s JOIN source_images i USING(image_id) WHERE s.source_path=?", (relative,)).fetchone()
            if known and known["mtime_ns"] == stat.st_mtime_ns and known["byte_size"] == stat.st_size:
                image_id = known["image_id"]
                db.execute("UPDATE image_sources SET active=1 WHERE source_path=?",(relative,))
            else:
                digest = dataset_catalog.hash_file(image)
                image_id = dataset_catalog.stable_image_id(digest)
                width=height=None; embedded={}
                try:
                    from PIL import Image
                    with Image.open(image) as source_image:
                        width,height=source_image.size
                        embedded={str(key):str(value)[:1000] for key,value in source_image.info.items() if isinstance(value,(str,int,float))}
                except Exception:
                    pass
                metadata={"originalFilename":image.name,"sourcePath":relative,"fileMtimeNs":stat.st_mtime_ns,"embeddedMetadata":embedded}
                db.execute("INSERT OR IGNORE INTO source_images(image_id,sha256,byte_size,width,height,format,first_imported_at,metadata_json) VALUES (?,?,?,?,?,?,?,?)",
                           (image_id, digest, stat.st_size, width, height, image.suffix.lower().lstrip("."), now, json.dumps(metadata)))
                group_key = image.stem.removesuffix("_cropped").casefold()
                db.execute("INSERT INTO image_sources(image_id,source_path,original_filename,dataset_source,imported_at,mtime_ns,group_key,active) VALUES (?,?,?,?,?,?,?,1) "
                           "ON CONFLICT(source_path) DO UPDATE SET image_id=excluded.image_id,original_filename=excluded.original_filename,mtime_ns=excluded.mtime_ns,group_key=excluded.group_key,active=1",
                           (image_id, relative, image.name, "server dataset", now, stat.st_mtime_ns, group_key))
            label = label_for(image, image_root, labels_root)
            try:
                payload = validated_boxes(label) if label.is_file() else []
                annotation = json.dumps({"boxes": payload, "labelPath": label.relative_to(DATASET_ROOT).as_posix() if label.is_file() else None}, sort_keys=True)
                previous = db.execute("SELECT version,payload_json FROM annotations WHERE image_id=? AND task='detection' AND model_key='container_detector' ORDER BY version DESC LIMIT 1", (image_id,)).fetchone()
                if not previous or previous["payload_json"] != annotation:
                    version = (previous["version"] if previous else 0) + 1
                    db.execute("INSERT INTO annotations(image_id,task,model_key,version,payload_json,source_path,created_at) VALUES (?,?,?,?,?,?,?)",
                               (image_id, "detection", "container_detector", version, annotation, label.relative_to(DATASET_ROOT).as_posix() if label.is_file() else None, now))
            except (OSError, UnicodeError, ValueError):
                pass
            path_ids[relative] = image_id
            image_hashes[relative] = db.execute("SELECT sha256 FROM source_images WHERE image_id=?", (image_id,)).fetchone()[0]
        group_keys = [row[0] for row in db.execute("SELECT DISTINCT group_key FROM image_sources WHERE active=1")]
        dataset_catalog.assign_group_splits(db, group_keys, now)
        db.commit()
        image_count = db.execute("SELECT COUNT(DISTINCT image_id) FROM image_sources WHERE active=1").fetchone()[0]
        duplicate_count = db.execute("SELECT COUNT(*) FROM image_sources s WHERE active=1 AND EXISTS (SELECT 1 FROM image_sources other WHERE other.image_id=s.image_id AND other.active=1 AND other.source_id<s.source_id)").fetchone()[0]
        return {"pathIds": path_ids, "hashes": image_hashes, "uniqueOriginalImages": image_count, "duplicatePaths": duplicate_count}
    finally:
        db.close()


def validate_label(path: Path) -> int:
    return len(validated_boxes(path))


def advance_batch_count(current: int, total: int) -> int:
    return min(max(0, current) + 1, max(0, total))


def histogram(values: list[float], edges: list[float]) -> list[dict[str, Any]]:
    result = []
    for index, lower in enumerate(edges[:-1]):
        upper = edges[index + 1]
        result.append({"range": f"{lower:g}–{upper:g}", "count": sum(lower <= value < upper for value in values)})
    result.append({"range": f"≥{edges[-1]:g}", "count": sum(value >= edges[-1] for value in values)})
    return result


def update_epoch_timing(job: dict[str, Any], points: list[dict[str, Any]], total_epochs: int) -> None:
    durations = [float(point["epochDurationSeconds"]) for point in points if isinstance(point.get("epochDurationSeconds"), (int, float)) and point["epochDurationSeconds"] > 0]
    if not durations:
        return
    recent = durations[-5:]
    average = sum(durations) / len(durations)
    recent_average = sum(recent) / len(recent)
    remaining_epochs = max(0, total_epochs - int(job.get("epoch") or 0))
    job["averageEpochDurationSeconds"] = average
    job["recentEpochDurationSeconds"] = recent_average
    job["estimatedRemainingSeconds"] = round(remaining_epochs * recent_average)
    job["recentTrainingSpeed"] = {"completedEpochsPerHour": round(3600 / recent_average, 3), "windowEpochs": len(recent), "imagesPerSecond": None, "note": "Epoch wall time includes validation; image throughput is not estimated."}


def build_training_dataset(job_id: str) -> tuple[Path, dict[str, int], str, int, dict[str, Any]]:
    image_root, labels_root = DATASET_ROOT / "images", DATASET_ROOT / "labels"
    if not image_root.is_dir() or not labels_root.is_dir():
        raise ValueError("Expected a YOLO dataset with images/ and labels/ folders.")
    images = list_images()
    if len(images) < 3:
        raise ValueError("At least three supported images are required to create train/validation/test splits.")
    catalog = sync_dataset_catalog()
    groups: dict[str, list[Path]] = {}
    boxes, skipped, fingerprint = 0, 0, hashlib.sha256()
    content_annotations: dict[str, list[tuple[float, float, float, float]]] = {}
    excluded_samples: list[dict[str, str]] = []
    label_summary: dict[str, Any] = {"sourceImageCount": len(images), "missingLabelFiles": 0, "invalidLabelFiles": 0, "emptyLabelFiles": 0, "validLabelFiles": 0, "widths": [], "heights": [], "areas": [], "boxesPerImage": [], "invalidSamples": []}
    for image in images:
        label = label_for(image, image_root, labels_root)
        if not label.is_file():
            skipped += 1
            label_summary["missingLabelFiles"] += 1
            excluded_samples.append({"imageId": catalog["pathIds"].get(image.relative_to(DATASET_ROOT).as_posix(), ""), "path": image.relative_to(DATASET_ROOT).as_posix(), "reason": "missing detection label"})
            continue
        try:
            image_box_rows = validated_boxes(label)
        except (OSError, ValueError) as error:
            skipped += 1
            label_summary["invalidLabelFiles"] += 1
            if len(label_summary["invalidSamples"]) < 30:
                label_summary["invalidSamples"].append({"image": image.relative_to(image_root).as_posix(), "reason": str(error)[:240]})
            excluded_samples.append({"imageId": catalog["pathIds"].get(image.relative_to(DATASET_ROOT).as_posix(), ""), "path": image.relative_to(DATASET_ROOT).as_posix(), "reason": f"invalid detection label: {str(error)[:180]}"})
            continue
        image_boxes = len(image_box_rows)
        relative_path = image.relative_to(DATASET_ROOT).as_posix()
        image_id = catalog["pathIds"].get(relative_path)
        if image_id in content_annotations:
            if content_annotations[image_id] != image_box_rows:
                raise ValueError(f"Exact duplicate image has conflicting labels and needs manual reconciliation: {image.name}")
            skipped += 1
            excluded_samples.append({"imageId": image_id, "path": relative_path, "reason": "exact duplicate source image; represented by its canonical image ID"})
            continue
        if image_id:
            content_annotations[image_id] = image_box_rows
        label_summary["validLabelFiles"] += 1
        if image_boxes == 0:
            label_summary["emptyLabelFiles"] += 1
        label_summary["boxesPerImage"].append({"image": image.relative_to(image_root).as_posix(), "count": image_boxes})
        for _, _, width, height in image_box_rows:
            label_summary["widths"].append(width)
            label_summary["heights"].append(height)
            label_summary["areas"].append(width * height)
        boxes += image_boxes
        fingerprint.update(f"{image.relative_to(image_root).as_posix()}\0{catalog['hashes'].get(relative_path,'')}\n".encode())
        if label.is_file():
            fingerprint.update(label.read_bytes())
        groups.setdefault(image.stem.removesuffix("_cropped").casefold(), []).append(image)
    if boxes == 0:
        raise ValueError("No valid container bounding boxes were found in the YOLO labels.")
    group_names = sorted(groups)
    if len(group_names) < 3:
        raise ValueError("At least three distinct source-image groups are required for leakage-safe splits.")
    db = dataset_catalog.connect(dataset_catalog_path())
    try:
        assignment = {row["group_key"]: row["split"] for row in db.execute("SELECT group_key,split FROM split_assignments")}
        group_splits = {name: assignment.get(name, "train") for name in group_names}
        splits = {"train": {name for name, split in group_splits.items() if split == "train"},
                  "val": {name for name, split in group_splits.items() if split == "validation"},
                  "test": {name for name, split in group_splits.items() if split == "test"}}
        cross_split_groups = set()
    finally:
        db.close()
    dataset_dir = RUNS_DIR / "jobs" / job_id / "dataset"
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    counts = {"train": 0, "val": 0, "test": 0}
    for split, split_groups in splits.items():
        image_out, label_out = dataset_dir / "images" / split, dataset_dir / "labels" / split
        image_out.mkdir(parents=True, exist_ok=True)
        label_out.mkdir(parents=True, exist_ok=True)
        names_seen = set()
        for group in split_groups:
            for image in groups[group]:
                if image.name.casefold() in names_seen:
                    raise ValueError(f"Repeated image filename in dataset split: {image.name}")
                names_seen.add(image.name.casefold())
                label = label_for(image, image_root, labels_root)
                (image_out / image.name).symlink_to(image.resolve())
                destination_label = label_out / f"{image.stem}.txt"
                shutil.copyfile(label, destination_label) if label.is_file() else destination_label.write_text("", encoding="utf-8")
                counts[split] += 1
    yaml_path = dataset_dir / "data.yaml"
    # Ultralytics resolves a relative `path: .` against its configured global
    # datasets_dir (often /app/datasets), not against this YAML's directory.
    # An explicit mounted snapshot path keeps training independent of that setting.
    yaml_path.write_text(f"path: {json.dumps(str(dataset_dir.resolve()))}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: container\n", encoding="utf-8")
    per_image = sorted((item["count"] for item in label_summary["boxesPerImage"]))
    median_boxes = per_image[len(per_image) // 2] if per_image else 0
    deviations = sorted(abs(count - median_boxes) for count in per_image)
    mad = deviations[len(deviations) // 2] if deviations else 0
    many_threshold = max(10, median_boxes + 3 * max(1, mad))
    few_threshold = max(0, median_boxes - 3 * max(1, mad))
    normalized_widths, normalized_heights, normalized_areas = label_summary.pop("widths"), label_summary.pop("heights"), label_summary.pop("areas")
    label_summary["boxCount"] = len(normalized_areas)
    label_summary["boxesPerImage"] = {"minimum": min(per_image, default=0), "median": median_boxes, "maximum": max(per_image, default=0), "imagesWithNoBoxes": sum(count == 0 for count in per_image), "imagesWithOneBox": sum(count == 1 for count in per_image), "unusuallyFewThreshold": few_threshold, "unusuallyFewImages": [item["image"] for item in label_summary["boxesPerImage"] if item["count"] <= few_threshold][:30], "unusuallyManyThreshold": many_threshold, "unusuallyManyImages": [item["image"] for item in label_summary["boxesPerImage"] if item["count"] >= many_threshold][:30]}
    label_summary["normalizedBoxWidthDistribution"] = histogram(normalized_widths, [0, 0.05, 0.1, 0.25, 0.5, 1])
    label_summary["normalizedBoxHeightDistribution"] = histogram(normalized_heights, [0, 0.05, 0.1, 0.25, 0.5, 1])
    label_summary["normalizedBoxAreaDistribution"] = {"small_lt_1_percent": sum(value < 0.01 for value in normalized_areas), "medium_1_to_10_percent": sum(0.01 <= value < 0.1 for value in normalized_areas), "large_gte_10_percent": sum(value >= 0.1 for value in normalized_areas), "definition": "Bounding-box area as a fraction of image area; small <1%, medium 1–10%, large ≥10%."}
    label_summary["duplicateImageCheck"] = {"performed": True, "uniqueOriginalImages": catalog["uniqueOriginalImages"], "duplicatePaths": catalog["duplicatePaths"]}
    label_summary["splitLeakageCheck"] = {"grouping": "Persistent source-image filename groups; terminal _cropped suffix removed.", "groupCount": len(group_names), "groupsInMultipleSplits": len(cross_split_groups), "passed": not cross_split_groups}
    label_summary["fingerprintAlgorithm"] = "SHA-256 of source image bytes and annotation contents."
    dataset_id = hashlib.sha256(f"container_detector\0{DATASET_ROOT}".encode()).hexdigest()[:32]
    version_db = dataset_catalog.connect(dataset_catalog_path())
    members = []
    seen_ids = set()
    for group, images_in_group in groups.items():
        for image in images_in_group:
            relative = image.relative_to(DATASET_ROOT).as_posix()
            image_id = catalog["pathIds"].get(relative)
            if not image_id or image_id in seen_ids:
                continue
            seen_ids.add(image_id)
            ann = version_db.execute("SELECT MAX(version) FROM annotations WHERE image_id=? AND task='detection' AND model_key='container_detector'", (image_id,)).fetchone()[0]
            split = "validation" if group_splits[group] == "validation" else group_splits[group]
            members.append({"image_id": image_id, "split": split, "annotation_version": ann})
    dataset_version_id = dataset_catalog.next_dataset_version(version_db, dataset_id, "container_detector", utc_now(), members,
        {"container_detector": max((row["annotation_version"] or 0 for row in members), default=0)}, excluded=excluded_samples, derived_count=0)
    version_db.executemany("INSERT OR IGNORE INTO derived_samples(sample_id,dataset_version_id,image_id,model_key,sample_type,label_json,preprocessing_version,created_at) VALUES (?,?,?,?,?,?,?,?)",
        [(hashlib.sha256(f"{dataset_version_id}:{row['image_id']}".encode()).hexdigest(),dataset_version_id,row["image_id"],"container_detector","original-image-input",json.dumps({"annotationVersion":row.get("annotation_version")}),"yolo-original-image-v1",utc_now()) for row in members])
    version_db.execute("INSERT OR REPLACE INTO training_runs(run_id,model_key,dataset_version_id,started_at) VALUES (?,?,?,?)", (job_id, "container_detector", dataset_version_id, utc_now()))
    version_db.commit(); version_db.close()
    diagnostics = {"labelValidation": label_summary, "splitStrategy": "Persistent 80/10/10 grouped assignment created once for the shared source dataset.", "splitCounts": counts, "fingerprintAlgorithm": label_summary["fingerprintAlgorithm"], "datasetVersionId": dataset_version_id}
    return yaml_path, counts, fingerprint.hexdigest(), skipped, diagnostics


def _validate_yolo_text(text: str, label_ref: str) -> list[tuple[float, float, float, float]]:
    """Parse and validate single-class (0) normalized YOLO bounding boxes."""
    boxes: list[tuple[float, float, float, float]] = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        try:
            class_id, cx, cy, width, height = map(float, fields)
        except ValueError:
            raise ValueError(f"Invalid YOLO label at {label_ref}:{number}") from None
        if len(fields) != 5 or class_id != 0 or not class_id.is_integer():
            raise ValueError(f"Expected class 0 and five YOLO values at {label_ref}:{number}")
        if width <= 0 or height <= 0 or min(cx - width / 2, cy - height / 2) < 0 or max(cx + width / 2, cy + height / 2) > 1:
            raise ValueError(f"Out-of-range YOLO box at {label_ref}:{number}")
        boxes.append((cx, cy, width, height))
    return boxes


def build_casting_hole_dataset(job_id: str) -> tuple[Path, dict[str, int], str, int, dict[str, Any]]:
    """Build a leakage-safe YOLO dataset from container-labeler casting_hole_annotations."""
    if not LABELER_DB.is_file():
        raise ValueError(f"Labeler database not found at {LABELER_DB}")
    conn = sqlite3.connect(f"file:{LABELER_DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT path, source_path, cached_crop_path, yolo_labels FROM casting_hole_annotations WHERE status='annotated' ORDER BY path"
        ).fetchall()
    finally:
        conn.close()
    if len(rows) < 3:
        raise ValueError("At least three annotated casting-hole crops are required.")
    groups: dict[str, list[tuple[Path, str, str]]] = {}
    skipped, box_count = 0, 0
    fingerprint = hashlib.sha256()
    for row in rows:
        crop_rel = (row["cached_crop_path"] or "").strip()
        yolo_text = (row["yolo_labels"] or "").strip()
        if not crop_rel or not yolo_text:
            skipped += 1
            continue
        crop_path = (DATASET_ROOT / crop_rel).resolve()
        if not crop_path.is_file() or not crop_path.is_relative_to(DATASET_ROOT.resolve()):
            skipped += 1
            continue
        try:
            boxes = _validate_yolo_text(yolo_text, row["path"])
        except ValueError:
            skipped += 1
            continue
        if not boxes:
            skipped += 1
            continue
        box_count += len(boxes)
        group_key = Path(row["source_path"] or row["path"]).stem.removesuffix("_cropped").casefold()
        groups.setdefault(group_key, []).append((crop_path, yolo_text, row["path"]))
        fingerprint.update(f"{crop_rel}\0{yolo_text}\n".encode())
    if box_count == 0 or len(groups) < 3:
        raise ValueError("At least three valid source-image groups with casting-hole boxes are required.")
    splits: dict[str, list[tuple[Path, str, str]]] = {"train": [], "val": [], "test": []}
    for group_key in sorted(groups):
        bucket = int(hashlib.sha256(group_key.encode()).hexdigest()[:8], 16) % 10
        split = "train" if bucket < 8 else ("val" if bucket == 8 else "test")
        splits[split].extend(groups[group_key])
    dataset_dir = RUNS_DIR / "jobs" / job_id / "dataset"
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    counts = {"train": 0, "val": 0, "test": 0}
    for split, items in splits.items():
        image_out, label_out = dataset_dir / "images" / split, dataset_dir / "labels" / split
        image_out.mkdir(parents=True, exist_ok=True)
        label_out.mkdir(parents=True, exist_ok=True)
        for idx, (crop_path, yolo_text, _) in enumerate(items):
            stem = f"{crop_path.stem}_{idx}"
            (image_out / f"{stem}{crop_path.suffix}").symlink_to(crop_path)
            (label_out / f"{stem}.txt").write_text(yolo_text + "\n", encoding="utf-8")
            counts[split] += 1
    yaml_path = dataset_dir / "data.yaml"
    yaml_path.write_text(
        f"path: {json.dumps(str(dataset_dir.resolve()))}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: casting_hole\n",
        encoding="utf-8",
    )
    diagnostics = {
        "datasetSource": "casting_holes",
        "splitStrategy": "Deterministic 80/10/10 grouped by source_path.",
        "splitCounts": counts,
        "boxCount": box_count,
        "skipped": skipped,
    }
    return yaml_path, counts, fingerprint.hexdigest(), skipped, diagnostics


def training_stop_requested(job_id: str) -> bool:
    if job_queue.cancel_requested(RUNS_DIR / "jobs" / job_id):
        return True
    try:
        return bool(json.loads(job_path(job_id).read_text(encoding="utf-8")).get("stopRequested"))
    except (OSError, ValueError, HTTPException):
        return False


def train_worker(job_id: str, request: TrainRequest) -> None:
    global _active_training
    job = read_job(job_id)
    try:
        job.update(status="preparing", startedAt=job.get("startedAt") or utc_now(), updatedAt=utc_now(), message="Validating labels and creating leakage-aware dataset splits.")
        save_job(job)
        if request.datasetSource == "casting_holes":
            yaml_path, split_counts, fingerprint, skipped_images, dataset_diagnostics = build_casting_hole_dataset(job_id)
        else:
            yaml_path, split_counts, fingerprint, skipped_images, dataset_diagnostics = build_training_dataset(job_id)
        job.update(status="running", updatedAt=utc_now(), message=f"Training on CPU. {skipped_images} images with missing or invalid labels were excluded. The first run downloads YOLO26n weights.", splitCounts=split_counts, skippedImages=skipped_images, datasetFingerprint=fingerprint, datasetVersionId=dataset_diagnostics.get("datasetVersionId"), datasetDiagnostics=dataset_diagnostics)
        save_job(job)
        from ultralytics import YOLO
        checkpoint_path = None
        checkpoint = None
        if request.initMode in {"finetune", "resume"}:
            if not request.checkpointId:
                raise ValueError("Choose a saved or uploaded .pt checkpoint first.")
            checkpoint_path, checkpoint = resolve_checkpoint(request.checkpointId)
            if request.initMode == "resume" and not checkpoint.get("resumeAllowed"):
                raise ValueError("Resume is available only for a saved last.pt checkpoint from an interrupted or failed training run. Choose Fine-tune to start a new run from other .pt files.")
            if request.initMode == "resume":
                job["resumedFromJobId"] = checkpoint.get("jobId")
                source_stat = checkpoint_path.stat()
                job["inheritedCheckpoint"] = {"runId": checkpoint.get("jobId"), "path": str(checkpoint_path), "sizeBytes": source_stat.st_size, "modifiedAt": datetime.fromtimestamp(source_stat.st_mtime, timezone.utc).isoformat(), "capturedAt": utc_now()}
        job_dir = RUNS_DIR / "jobs" / job_id
        if request.initMode == "resume" and checkpoint_path:
            from .yolo_resume import prepare_resume_checkpoint
            resumed_checkpoint = job_dir / "results" / "container" / "weights" / "last.pt"
            prepare_resume_checkpoint(checkpoint_path, resumed_checkpoint, job_dir / "results", "container")
            job["checkpointOutputDir"] = str(resumed_checkpoint.parent)
            initial_model = str(resumed_checkpoint)
        else:
            initial_model = str(checkpoint_path) if checkpoint_path else request.baseModel
        model = YOLO(initial_model)
        try:
            import torch
            import ultralytics
            environment = {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__, "ultralytics": ultralytics.__version__, "application": app.version}
        except Exception:
            environment = {"python": platform.python_version(), "platform": platform.platform(), "application": app.version}
        if request.initMode == "base":
            start_message = f"Starting from {request.baseModel}; its weights download if they are not cached."
        elif request.initMode == "resume":
            start_message = f"Resuming optimizer and epoch state from {checkpoint_path.name}."
        else:
            start_message = f"Fine-tuning weights from {checkpoint_path.name} as a new training run."
        job["message"] = start_message
        job["initialModel"] = str(checkpoint_path) if checkpoint_path else request.baseModel
        job["parentRunId"] = checkpoint.get("jobId") if request.initMode == "resume" and checkpoint else None
        if request.initMode == "resume" and checkpoint:
            parent_csv = results_csv_path(RUNS_DIR / "jobs" / str(checkpoint.get("jobId")) / "job.json", json.loads((RUNS_DIR / "jobs" / str(checkpoint.get("jobId")) / "job.json").read_text(encoding="utf-8")))
            parent_rows = csv_epoch_metrics(parent_csv)
            parent_job = json.loads((RUNS_DIR / "jobs" / str(checkpoint.get("jobId")) / "job.json").read_text(encoding="utf-8"))
            job["resumeParentEpoch"] = int(parent_job.get("epoch") or max((int(row["epoch"]) for row in parent_rows), default=int(checkpoint.get("epoch") or 0)))
        job["environment"] = environment
        job["config"] = {"mode": request.initMode, "initialModel": str(checkpoint_path) if checkpoint_path else request.baseModel, "datasetYaml": str(yaml_path), "epochs": request.epochs, "imageSize": request.imageSize, "batch": request.batch, "device": "cpu", "workers": 0, "cache": False, "amp": False, "patience": 20, "seed": 42, "deterministic": True, "optimizer": "Ultralytics default (actual runtime optimizer is recorded after trainer initialization)"}
        job.setdefault("events", [])
        append_job_event(job, "info", start_message, "training")
        save_job(job)

        last_progress_save = 0.0
        last_resource_sample = 0.0
        train_batches_seen = 0
        previous_cpu_sample: dict[str, Any] | None = None

        def update_phase(phase: str, current: int, total: int, epoch: int | None = None, force: bool = False) -> None:
            nonlocal last_progress_save, last_resource_sample, previous_cpu_sample
            now = time.monotonic()
            phases = job.setdefault("phaseProgress", {})
            entry = phases.setdefault(phase, {"epoch": epoch or 0, "current": 0, "total": max(0, total), "status": "waiting"})
            if epoch is not None and entry.get("epoch") != epoch:
                entry.update(epoch=epoch, current=0, total=max(0, total), status="running")
            entry.update(current=max(0, current), total=max(0, total))
            if total > 0 and current >= total:
                entry["status"] = "completed"
            elif entry.get("status") == "waiting":
                entry["status"] = "running"
            job["currentStage"] = phase
            job["updatedAt"] = utc_now()
            if force or now - last_resource_sample >= 10.0:
                resources, previous_cpu_sample = resource_sample(previous_cpu_sample)
                if resources:
                    job["resources"] = resources
                    job["resourceSampledAt"] = utc_now()
                last_resource_sample = now
            if job.get("startedAt"):
                try:
                    start = datetime.fromisoformat(str(job["startedAt"]).replace("Z", "+00:00"))
                    job["elapsedSeconds"] = max(0, int((datetime.now(timezone.utc) - start).total_seconds()))
                except ValueError:
                    pass
            if force or now - last_progress_save >= 3.0 or (total > 0 and current >= total):
                save_job(job)
                last_progress_save = now

        def on_train_epoch_start(trainer: Any) -> None:
            nonlocal train_batches_seen
            train_batches_seen = 0
            epoch = int(getattr(trainer, "epoch", 0)) + 1
            job.update(epoch=epoch, currentStage="train")
            phases = job.setdefault("phaseProgress", {})
            phases["train"] = {"epoch": epoch, "current": 0, "total": len(getattr(trainer, "train_loader", [])), "status": "running"}
            phases["validation"] = {"epoch": epoch, "current": 0, "total": 0, "status": "waiting"}
            phases.setdefault("test", {"epoch": 0, "current": 0, "total": 0, "status": "waiting"})
            update_phase("train", 0, len(getattr(trainer, "train_loader", [])), epoch, force=True)

        def on_train_batch_end(trainer: Any) -> None:
            nonlocal train_batches_seen
            total = len(getattr(trainer, "train_loader", []))
            train_batches_seen = advance_batch_count(train_batches_seen, total)
            update_phase("train", train_batches_seen, total, int(getattr(trainer, "epoch", 0)) + 1)

        def on_train_epoch_end(trainer: Any) -> None:
            total = len(getattr(trainer, "train_loader", []))
            update_phase("train", total, total, int(getattr(trainer, "epoch", 0)) + 1, force=True)
            if training_stop_requested(job_id):
                trainer.stop = True

        def on_val_start(validator: Any) -> None:
            phase = "test" if job.get("evaluatingTest") else "validation"
            update_phase(phase, 0, len(getattr(validator, "dataloader", [])), int(job.get("epoch", 0)), force=True)

        def on_val_batch_end(validator: Any) -> None:
            phase = "test" if job.get("evaluatingTest") else "validation"
            total = len(getattr(validator, "dataloader", []))
            update_phase(phase, int(getattr(validator, "batch_i", -1)) + 1, total, int(job.get("epoch", 0)))

        def on_val_end(validator: Any) -> None:
            phase = "test" if job.get("evaluatingTest") else "validation"
            total = len(getattr(validator, "dataloader", []))
            update_phase(phase, total, total, int(job.get("epoch", 0)), force=True)

        def on_epoch_end(trainer: Any) -> None:
            metrics = json_safe({str(k): float(v) for k, v in getattr(trainer, "metrics", {}).items() if isinstance(v, (int, float))})
            metadata = job_path(job_id)
            epoch_rows = csv_epoch_metrics(results_csv_path(metadata, job))
            if epoch_rows:
                job["epochMetrics"] = merge_epoch_metrics(job, epoch_rows, utc_now())
                job["metricsUpdatedAt"] = utc_now()
            trainer_args = getattr(trainer, "args", None)
            if trainer_args is not None:
                job["config"] = json_safe(vars(trainer_args))
            current_epoch = int(getattr(trainer, "epoch", -1)) + 1
            job.update(epoch=current_epoch, totalEpochs=request.epochs, metrics=metrics, updatedAt=utc_now())
            update_epoch_timing(job, job.get("epochMetrics", []), request.epochs)
            append_job_event(job, "info", f"Epoch {current_epoch} completed.", "training")
            fitness = getattr(trainer, "fitness", None)
            best_fitness = getattr(trainer, "best_fitness", None)
            if fitness is not None:
                job["latestFitness"] = json_safe(fitness)
            if best_fitness is not None:
                job["bestFitness"] = json_safe(best_fitness)
                if fitness is not None and math.isclose(float(fitness), float(best_fitness), rel_tol=1e-9, abs_tol=1e-12):
                    job["bestMetrics"] = (job.get("epochMetrics") or [{}])[-1].get("metrics", metrics).copy()
                    job["bestEpoch"] = current_epoch
                    job["selectionMetric"] = {"name": "Ultralytics trainer.best_fitness / trainer.fitness", "value": json_safe(best_fitness), "detail": "Recorded from the installed trainer; the UI does not infer this criterion from a displayed metric name."}
            if current_epoch == 1 and trainer_args is not None:
                job["optimizer"] = str(getattr(getattr(trainer, "optimizer", None), "__class__", type(None)).__name__)
            save_job(job)

        model.add_callback("on_train_epoch_start", on_train_epoch_start)
        model.add_callback("on_train_batch_end", on_train_batch_end)
        model.add_callback("on_train_epoch_end", on_train_epoch_end)
        model.add_callback("on_val_start", on_val_start)
        model.add_callback("on_val_batch_end", on_val_batch_end)
        model.add_callback("on_val_end", on_val_end)
        model.add_callback("on_fit_epoch_end", on_epoch_end)
        if training_stop_requested(job_id):
            stopped_at = utc_now()
            job.update(status="stopped", updatedAt=stopped_at, finishedAt=stopped_at,
                       message="Training stopped before the next epoch. The latest saved checkpoint is available to resume.")
            append_job_event(job, "info", "Training stop completed before the next epoch.", "training")
            save_job(job)
            return
        model.train(data=str(yaml_path), epochs=request.epochs, imgsz=request.imageSize, batch=request.batch, device="cpu", workers=0, cache=False, amp=False, project=str(job_dir / "results"), name="container", exist_ok=True, plots=True, save=True, patience=20, resume=request.initMode == "resume")
        weight_dir = Path(job.get("checkpointOutputDir")) if job.get("checkpointOutputDir") else job_dir / "results" / "container" / "weights"
        best = weight_dir / "best.pt"
        if training_stop_requested(job_id):
            last = weight_dir / "last.pt"
            checkpoint = best if best.is_file() else last if last.is_file() else None
            stopped_at = utc_now()
            job.update(status="stopped", updatedAt=stopped_at, finishedAt=stopped_at,
                       message="Training stopped at the epoch boundary. The latest saved checkpoint is available to resume.",
                       checkpoint=str(checkpoint) if checkpoint else None)
            append_job_event(job, "info", "Training stopped at the requested epoch boundary; final test evaluation was skipped.", "training")
            save_job(job)
            return
        if not best.is_file():
            raise RuntimeError("Training ended without producing weights/best.pt")
        job.update(status="evaluating", evaluatingTest=True, updatedAt=utc_now(), message="Training finished. Evaluating the held-out test split once.", checkpoint=str(best))
        save_job(job)
        test_model = YOLO(str(best))
        test_model.add_callback("on_val_start", on_val_start)
        test_model.add_callback("on_val_batch_end", on_val_batch_end)
        test_model.add_callback("on_val_end", on_val_end)
        test_result = test_model.val(data=str(yaml_path), split="test", imgsz=request.imageSize, batch=request.batch, device="cpu", workers=0, plots=True, verbose=False)
        test_metrics = json_safe({str(key): float(value) for key, value in getattr(test_result, "results_dict", {}).items() if isinstance(value, (int, float))})
        completed_at = utc_now()
        metadata = job_path(job_id)
        epoch_rows = csv_epoch_metrics(results_csv_path(metadata, job))
        if epoch_rows:
            job["epochMetrics"] = merge_epoch_metrics(job, epoch_rows, completed_at)
        job.update(status="completed", evaluatingTest=False, currentStage="complete", updatedAt=completed_at, completedAt=completed_at, finishedAt=completed_at, elapsedSeconds=job.get("elapsedSeconds") or int((datetime.now(timezone.utc) - datetime.fromisoformat(job["startedAt"])).total_seconds()), message="Training and final test evaluation completed. The best checkpoint is ready for detection.", checkpoint=str(best), epoch=request.epochs, testMetrics=test_metrics)
        append_job_event(job, "info", "Training and final test evaluation completed.", "training")
        save_job(job)
    except Exception as error:
        finished_at = utc_now()
        elapsed = job.get("elapsedSeconds")
        if job.get("startedAt"):
            try:
                elapsed = int((datetime.now(timezone.utc) - datetime.fromisoformat(str(job["startedAt"]).replace("Z", "+00:00"))).total_seconds())
            except ValueError:
                pass
        job.update(status="failed", updatedAt=finished_at, finishedAt=finished_at, elapsedSeconds=elapsed, message=str(error)[:1200], failureReason=traceback.format_exc()[-8000:])
        append_job_event(job, "error", str(error), "training")
        save_job(job)
    finally:
        with _lock:
            _active_training = None


@app.get("/api/health")
def health():
    return {"status": "ok", "project": "AI-VIsion-demo", "readOnly": OBSERVABILITY_ONLY}


@app.get("/api/worker/status")
def worker_status():
    claims = {}
    for pipeline in ("yolo",):
        path = job_queue.claim_path(RUNS_DIR, pipeline)
        try:
            claims[pipeline] = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            claims[pipeline] = None
        except (OSError, ValueError) as error:
            claims[pipeline] = {"error": str(error)}
    workers = []
    registry_dir = RUNS_DIR / "worker" / "registry"
    if registry_dir.is_dir():
        for path in registry_dir.glob("*.json"):
            try:
                worker = json.loads(path.read_text(encoding="utf-8"))
                heartbeat = datetime.fromisoformat(str(worker.get("heartbeatAt", "")).replace("Z", "+00:00"))
                age = max(0.0, (datetime.now(timezone.utc) - heartbeat).total_seconds())
                workers.append({**worker, "heartbeatAgeSeconds": round(age, 1), "healthy": age < 60})
            except (OSError, ValueError, TypeError):
                continue
    return {"status": "ok", "workers": workers, "workerClaims": claims}


@app.get("/api/dataset")
def dataset_info():
    images = list_images()
    labels = [path for path in (DATASET_ROOT / "labels").glob("**/*.txt") if path.is_file() and not is_derived_crop_path(path.relative_to(DATASET_ROOT))] if (DATASET_ROOT / "labels").is_dir() else []
    return {"root": str(DATASET_ROOT), "imageCount": len(images), "labelCount": len(labels), "readOnly": True, "classes": ["container"], "imageSizeBytes": sum(path.stat().st_size for path in images)}


@app.get("/api/datasets/summary")
def datasets_summary():
    db_path = dataset_catalog_path()
    if not OBSERVABILITY_ONLY:
        catalog = sync_dataset_catalog()
    elif db_path.is_file():
        read_db=open_dataset_catalog(read_only=True)
        try: catalog={"uniqueOriginalImages":0,"duplicatePaths":0,"pathIds":{row["source_path"]:row["image_id"] for row in read_db.execute("SELECT source_path,image_id FROM image_sources")}}
        finally: read_db.close()
    else:
        return {"catalogAvailable": False, "message": "Dataset catalog will be created by the main training service."}
    db = open_dataset_catalog(read_only=OBSERVABILITY_ONLY)
    try:
        migrate_legacy_training_records(db)
        unique_images = db.execute("SELECT COUNT(DISTINCT image_id) FROM image_sources WHERE active=1").fetchone()[0]
        duplicate_paths = db.execute("SELECT COUNT(*) FROM image_sources s WHERE active=1 AND EXISTS (SELECT 1 FROM image_sources other WHERE other.image_id=s.image_id AND other.active=1 AND other.source_id<s.source_id)").fetchone()[0]
        split_by_group = {row["group_key"]: row["split"] for row in db.execute("SELECT group_key,split FROM split_assignments")}
        detector = {"trainingSamples": 0, "train": 0, "validation": 0, "test": 0, "excluded": 0, "derivedSamples": 0}
        seen_ids=set()
        image_root = dataset_image_root()
        labels_root = DATASET_ROOT / "labels"
        for image in list_images():
            relative=image.relative_to(DATASET_ROOT).as_posix(); image_id=(catalog.get("pathIds") or {}).get(relative)
            if not image_id or image_id in seen_ids: continue
            seen_ids.add(image_id); group=image.stem.removesuffix("_cropped").casefold(); split=split_by_group.get(group,"train")
            label=label_for(image,image_root,labels_root)
            try: box_count=len(validated_boxes(label)) if label.is_file() else None
            except (OSError,UnicodeError,ValueError): box_count=None
            if box_count is None: detector["excluded"]+=1
            else: detector["trainingSamples"]+=1; detector[split]+=1
        split_rows = {row["split"]: row["n"] for row in db.execute("SELECT split,COUNT(*) n FROM split_assignments GROUP BY split")}
        latest_versions = {}
        for row in db.execute("SELECT model_key,dataset_id,version,train_count,validation_count,test_count,excluded_count,derived_count,created_at,dataset_version_id FROM dataset_versions ORDER BY version DESC"):
            latest_versions.setdefault(row["model_key"], dict(row))
        return {"catalogAvailable": True, "sharedOriginalImages": unique_images, "duplicateImagePaths": duplicate_paths,
                "persistentGroups": sum(split_rows.values()), "persistentSplits": split_rows,
                "models": {"containerDetector": detector},
                "modelDatasets": latest_versions,
                "datasetDatabase": "runs/datasets/catalog.sqlite3"}
    finally:
        db.close()


@app.get("/api/dataset/images")
def dataset_images(page: int = 1, pageSize: int = 30):
    page, page_size = max(1, page), max(1, min(100, pageSize))
    images = list_images()
    return {"page": page, "pageSize": page_size, "total": len(images), "items": [path.relative_to(DATASET_ROOT).as_posix() for path in images[(page - 1) * page_size:page * page_size]]}


def dataset_thumbnail(source: Path, max_dim: int = 480) -> Path | None:
    try:
        stat = source.stat()
        key = hashlib.sha1(f"{source}:{stat.st_mtime_ns}:{stat.st_size}:{max_dim}".encode("utf-8")).hexdigest()
        _THUMB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        target = _THUMB_CACHE_DIR / f"{key}.jpg"
        if target.is_file():
            return target
        from PIL import Image, ImageOps
        with Image.open(source) as img:
            try:
                img.draft("RGB", (max_dim, max_dim))
            except Exception:
                pass
            normalized = ImageOps.exif_transpose(img).convert("RGB")
            normalized.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
            tmp = _THUMB_CACHE_DIR / f".{key}.{uuid.uuid4().hex}.tmp"
            normalized.save(tmp, format="JPEG", quality=82, optimize=False)
            os.replace(tmp, target)
        return target
    except Exception:
        return None


@app.get("/api/dataset/file")
def dataset_file(path: str, thumb: bool = False):
    resolved = safe_dataset_path(path)
    if thumb:
        thumb_path = dataset_thumbnail(resolved)
        if thumb_path is not None:
            return FileResponse(thumb_path, media_type="image/jpeg",
                                headers={"Cache-Control": "public, max-age=86400"})
    return FileResponse(resolved, headers={"Cache-Control": "public, max-age=3600"})


def dataset_explorer_page(page: int, page_size: int) -> tuple[int, int]:
    return max(1, page), max(1, min(100, page_size))


def dataset_explorer_index() -> dict[str, Any]:
    global _explorer_cache
    image_root = dataset_image_root()
    labels_root = DATASET_ROOT / "labels"
    img_mtime = image_root.stat().st_mtime_ns if image_root.is_dir() else 0
    lbl_mtime = labels_root.stat().st_mtime_ns if labels_root.is_dir() else 0
    root_key = str(DATASET_ROOT)
    now = time.monotonic()

    with _explorer_lock:
        cached = _explorer_cache
        if (
            cached is not None
            and cached["root"] == root_key
            and cached["imgMtime"] == img_mtime
            and cached["lblMtime"] == lbl_mtime
            and (now - cached["builtAt"]) < _EXPLORER_CACHE_TTL
        ):
            return cached

    rel_labels: dict[Path, Path] = {}
    stem_labels: dict[str, Path] = {}
    if labels_root.is_dir():
        for txt in labels_root.rglob("*.txt"):
            if txt.is_file():
                rel = txt.relative_to(labels_root).with_suffix("")
                rel_labels[rel] = txt
                stem_labels.setdefault(txt.stem, txt)

    entries: list[tuple[str, str, str, str, int, list[tuple[float, float, float, float]], str | None]] = []
    total_boxes = annotated_images = total_images = 0
    for image in list_images():
        total_images += 1
        relative = image.relative_to(DATASET_ROOT).as_posix()
        rel_no_ext = image.relative_to(image_root).with_suffix("")
        label = rel_labels.get(rel_no_ext) or stem_labels.get(image.stem)
        error = None
        if label is None:
            boxes = []
        else:
            try:
                boxes = validated_boxes(label)
            except (OSError, UnicodeError, ValueError) as exc:
                boxes, error = [], str(exc)
        count = len(boxes)
        total_boxes += count
        annotated_images += count > 0
        status = "invalid" if error else "annotated" if count else "unannotated"
        entries.append((relative, image.name, image.name.casefold(), status, count, boxes, error))

    built = {
        "root": root_key,
        "imgMtime": img_mtime,
        "lblMtime": lbl_mtime,
        "builtAt": time.monotonic(),
        "stats": {
            "totalImages": total_images,
            "annotatedImages": annotated_images,
            "unannotatedImages": max(0, total_images - annotated_images),
            "totalBoxes": total_boxes,
        },
        "entries": entries,
    }
    with _explorer_lock:
        _explorer_cache = built
    return built


@app.get("/api/dataset/explorer/detection")
def dataset_explorer_detection(page: int = 1, pageSize: int = 50, search: str = "", annotation: str = "all", nameDirection: str = "all"):
    page, page_size = dataset_explorer_page(page, pageSize)
    if annotation not in {"all", "annotated", "unannotated"}:
        raise HTTPException(400, "Invalid annotation filter")
    if nameDirection not in {"all", "left", "right", "top"}:
        raise HTTPException(400, "Invalid filename direction filter")
    index = dataset_explorer_index()
    query = search.casefold().strip()
    entries = index["entries"]
    if query or nameDirection != "all" or annotation != "all":
        matched = [
            entry for entry in entries
            if (not query or query in entry[2])
            and (nameDirection == "all" or nameDirection in entry[2])
            and (annotation == "all" or entry[3] == annotation)
        ]
    else:
        matched = entries
    total = len(matched)
    start = (page - 1) * page_size
    items = [
        {
            "path": entry[0],
            "filename": entry[1],
            "annotationStatus": entry[3],
            "boxCount": entry[4],
            "boxes": entry[5],
            "annotationError": entry[6],
        }
        for entry in matched[start:start + page_size]
    ]
    return {"page": page, "pageSize": page_size, "total": total, "stats": index["stats"], "items": items}


@app.get("/api/models")
def models():
    references={}
    if not OBSERVABILITY_ONLY:
        catalog_db=dataset_catalog.connect(dataset_catalog_path())
        try:
            migrate_legacy_training_records(catalog_db)
            references={row["run_id"]:row["dataset_version_id"] for row in catalog_db.execute("SELECT run_id,dataset_version_id FROM training_runs")}
        finally: catalog_db.close()
    detector_runs=training_runs()
    for row in detector_runs:
        version=references.get(row.get("id"))
        if version:
            row["datasetVersionId"]=version
            row["legacyDatasetVersion"]=str(version).startswith("legacy-")
    return {"models": checkpoint_models(), "checkpoints": list_checkpoints(), "trainingRuns": detector_runs}


@app.get("/api/datasets/versions")
def list_dataset_versions(modelKey: str | None = None):
    if not dataset_catalog_path().is_file(): return {"versions": []}
    db=open_dataset_catalog(read_only=OBSERVABILITY_ONLY)
    try:
        if modelKey:
            rows=db.execute("SELECT * FROM dataset_versions WHERE model_key=? ORDER BY created_at DESC",(modelKey,)).fetchall()
        else:
            rows=db.execute("SELECT * FROM dataset_versions ORDER BY created_at DESC").fetchall()
        versions=[]
        for row in rows:
            item=dict(row); item["annotationVersions"]=json.loads(item.pop("annotation_versions_json")); item["manifest"]=json.loads(item.pop("manifest_json")); versions.append(item)
        return {"versions":versions}
    finally: db.close()


@app.post("/api/checkpoints/upload")
async def upload_checkpoint(file: UploadFile = File(...)):
    if OBSERVABILITY_ONLY:
        raise HTTPException(403, "This observability instance is read-only.")
    filename = Path(file.filename or "checkpoint.pt").name
    if Path(filename).suffix.lower() != ".pt":
        raise HTTPException(400, "Upload a PyTorch .pt checkpoint")
    contents = await file.read(250 * 1024 * 1024 + 1)
    if not contents or len(contents) > 250 * 1024 * 1024:
        raise HTTPException(413, "Checkpoint is empty or larger than 250 MB")
    checkpoint_id = f"upload-{uuid.uuid4().hex}"
    directory = RUNS_DIR / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{checkpoint_id}.pt"
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(contents)
    os.replace(temporary, path)
    metadata = {"name": filename, "originalName": filename, "size": len(contents), "createdAt": utc_now()}
    metadata_path = directory / f"{checkpoint_id}.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"checkpoint": {"id": checkpoint_id, "name": filename, "filename": path.name, "kind": "uploaded", "source": "uploaded checkpoint", "fineTuneAllowed": True, "resumeAllowed": False, "createdAt": metadata["createdAt"], "downloadUrl": f"/api/checkpoints/{checkpoint_id}/download"}}


@app.get("/api/checkpoints/{checkpoint_id}/download")
def download_checkpoint(checkpoint_id: str):
    path, descriptor = resolve_checkpoint(checkpoint_id)
    filename = descriptor.get("originalName") or (f"{descriptor['kind']}.pt" if descriptor["kind"] in {"best", "last"} else path.name)
    return FileResponse(path, filename=Path(filename).name, media_type="application/octet-stream")


def prepare_onnx_input(bgr: Any, input_shape: list[Any] | tuple[Any, ...], fallback_size: int = 1280):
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
        target_size = int(fallback_size or 1280)
        scale = target_size / max(h, w)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        nw32 = (nw + 31) // 32 * 32
        nh32 = (nh + 31) // 32 * 32
        canvas = np.full((nh32, nw32, 3), 114, dtype=np.uint8)

    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas[:nh, :nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]), scale


def decode_onnx_output(raw_output: Any, scale: float, width: int, height: int,
                       confidence: float, max_det: int = 10):
    import numpy as np

    arr = np.asarray(raw_output)
    if arr.ndim == 3 and arr.shape[2] == 6:
        rows = arr[0]
        if rows.size == 0:
            return np.zeros((0, 5), dtype=np.float32)
        valid = np.isfinite(rows[:, :5]).all(axis=1) & (rows[:, 4] >= confidence)
        rows = rows[valid]
        if len(rows) == 0:
            return np.zeros((0, 5), dtype=np.float32)
        inv_scale = 1.0 / scale if scale > 0 else 1.0
        boxes = rows[:, :4].astype(np.float32) * inv_scale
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
    return detections[np.argsort(-detections[:, 4])][:max_det]


@app.get("/api/inference/status")
def inference_status():
    models = list_onnx_models()
    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401
        import onnxruntime  # noqa: F401
        from sliding_inference_final import decode  # noqa: F401
        runtime_available = True
    except ImportError:
        runtime_available = False
    return {
        "available": bool(models) and runtime_available,
        "model": models[0]["name"] if models else None,
        "defaultModelId": models[0]["id"] if models else None,
        "models": [{k: v for k, v in m.items() if k != "path"} for m in models],
        "runtime": "ONNX Runtime CPU",
    }


def run_onnx_on_bgr(bgr: Any, session: Any, descriptor: dict[str, Any],
                    confidence: float, max_det: int,
                    offset: tuple[int, int] = (0, 0),
                    class_name: str = "container") -> list[dict[str, Any]]:
    input_meta = session.get_inputs()[0]
    tensor, scale = prepare_onnx_input(
        bgr,
        getattr(input_meta, "shape", ()),
        int(descriptor.get("imageSize") or 1280),
    )
    raw_output = session.run(None, {input_meta.name: tensor})[0]
    crop_h, crop_w = bgr.shape[:2]
    detections = decode_onnx_output(raw_output, scale, crop_w, crop_h, confidence, max_det)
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


@app.post("/api/inference")
async def run_onnx_inference(file: UploadFile = File(...), modelId: str | None = None,
                             castingModelId: str | None = None, confidence: float = 0.25,
                             max_det: int = 10, cropPadding: float = 0.04):
    started = time.perf_counter()
    suffix = Path(file.filename or "image.jpg").suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(400, "Upload a JPG, PNG, WebP, BMP or TIFF image")
    if not 0.01 <= confidence <= 0.99:
        raise HTTPException(400, "Confidence must be between 0.01 and 0.99")
    if not 1 <= max_det <= 100:
        raise HTTPException(400, "max_det must be 1–100")
    if not 0 <= cropPadding <= 0.25:
        raise HTTPException(400, "cropPadding must be between 0 and 0.25")
    contents = await file.read(20 * 1024 * 1024 + 1)
    if not contents or len(contents) > 20 * 1024 * 1024:
        raise HTTPException(413, "Image is empty or larger than 20 MB")
    try:
        import io
        import numpy as np
        from PIL import Image, ImageOps
        with Image.open(io.BytesIO(contents)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            rgb = np.asarray(image)
        height, width = rgb.shape[:2]
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(400, "Uploaded file is not a readable image") from error

    _, session, descriptor = load_inference_session(modelId)
    casting_session, casting_descriptor = None, None
    if castingModelId:
        _, casting_session, casting_descriptor = load_inference_session(castingModelId)

    inference_started = time.perf_counter()
    try:
        import cv2

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        height, width = bgr.shape[:2]
        dataset_source = descriptor.get("datasetSource", "container_detector")
        class_name = "casting_hole" if dataset_source == "casting_holes" else "container"
        boxes = run_onnx_on_bgr(bgr, session, descriptor, confidence, max_det, class_name=class_name)

        casting_payload = None
        if casting_session is not None and casting_descriptor is not None:
            # Casting holes are detected only inside crops of detected containers.
            casting_boxes: list[dict[str, Any]] = []
            for index, box in enumerate(boxes):
                pad_x = (box["x2"] - box["x1"]) * cropPadding
                pad_y = (box["y2"] - box["y1"]) * cropPadding
                cx1 = max(0, math.floor(box["x1"] - pad_x))
                cy1 = max(0, math.floor(box["y1"] - pad_y))
                cx2 = min(width, math.ceil(box["x2"] + pad_x))
                cy2 = min(height, math.ceil(box["y2"] + pad_y))
                if cx2 <= cx1 or cy2 <= cy1:
                    continue
                found = run_onnx_on_bgr(
                    bgr[cy1:cy2, cx1:cx2],
                    casting_session,
                    casting_descriptor,
                    confidence,
                    max_det,
                    offset=(cx1, cy1),
                    class_name="casting_hole",
                )
                for hole in found:
                    hole["containerIndex"] = index + 1
                casting_boxes.extend(found)
            casting_payload = {
                "boxes": casting_boxes,
                "count": len(casting_boxes),
                "model": casting_descriptor["name"],
                "modelId": casting_descriptor["id"],
                "detected": bool(casting_boxes),
                "containersProcessed": len(boxes),
            }
    except Exception as error:
        raise HTTPException(500, f"ONNX inference failed: {str(error)[:400]}") from error
    runtime_ms = (time.perf_counter() - inference_started) * 1000
    response = {
        "width": width, "height": height, "boxes": boxes, "count": len(boxes),
        "containerDetected": bool(boxes), "model": descriptor["name"],
        "modelId": descriptor["id"], "datasetSource": dataset_source,
        "runtime": "ONNX Runtime CPU", "inferenceElapsedMs": round(runtime_ms, 1),
        "totalElapsedMs": round((time.perf_counter() - started) * 1000, 1),
    }
    if casting_payload is not None:
        response["castingHoles"] = casting_payload
    return response


@app.post("/api/detect")
async def detect(file: UploadFile = File(...), modelId: str | None = None, castingModelId: str | None = None, confidence: float = 0.25, ocrEnabled: bool = False, ocrWholeImage: bool = False, ocrLanguage: str = "en", ocrModel: str = "PP-OCRv4", ocrConfidence: float = 0.25, ocrMode: str = "roi", roiPositions: str = "0,50,100", roiWidth: float = 15, roiHeight: float = 75, roiPadding: float = 2, cropPadding: float = 0.04, ocrRotations: str = "0,90,180,270", ocrMaxAttempts: int = 8, ocrFullFallback: bool = True, ocrContrast: bool = False, ocrGrayscale: bool = False, ocrSharpen: bool = False, ocrUpscale: float = 1, ocrGroundTruth: str = ""):
    inference_started = time.perf_counter()
    suffix = Path(file.filename or "image.jpg").suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(400, "Upload a JPG, PNG, WebP, BMP or TIFF image")
    if not 0.01 <= confidence <= 0.99:
        raise HTTPException(400, "Confidence must be between 0.01 and 0.99")
    if not 0.01 <= ocrConfidence <= 0.99:
        raise HTTPException(400, "OCR confidence must be between 0.01 and 0.99")
    if ocrLanguage != "en":
        raise HTTPException(400, "OCR language must be en")
    if ocrModel not in {"PP-OCRv3", "PP-OCRv4"}:
        raise HTTPException(400, "Unsupported PaddleOCR model selection")
    if ocrMode not in {"full", "container", "roi"}:
        raise HTTPException(400, "Unsupported OCR processing mode")
    try:
        roi_values=tuple(float(v.strip())/100 for v in roiPositions.split(",") if v.strip())
        rotation_values=tuple(int(v) for v in ocrRotations.split(",") if v.strip())
    except ValueError as error:
        raise HTTPException(400, "ROI percentages and rotations must be comma-separated numbers") from error
    if len(roi_values)!=3 or any(not 0 <= v <= 1 for v in roi_values) or not rotation_values or any(v not in {0,90,180,270} for v in rotation_values):
        raise HTTPException(400, "Provide exactly three ROI center positions from 0 to 100 and valid rotations")
    if not 5 <= roiWidth <= 75 or not 10 <= roiHeight <= 100 or not 0 <= roiPadding <= 20 or not 0 <= cropPadding <= 0.25 or not 3 <= ocrMaxAttempts <= 32 or not 1 <= ocrUpscale <= 3:
        raise HTTPException(400, "Invalid OCR padding, attempt limit, or upscale factor")
    contents = await file.read(20 * 1024 * 1024 + 1)
    if not contents or len(contents) > 20 * 1024 * 1024:
        raise HTTPException(413, "Image is empty or larger than 20 MB")
    try:
        from PIL import Image, ImageOps
        import io
        with Image.open(io.BytesIO(contents)) as image:
            # Work in the same orientation browsers use when displaying photos.
            # Keep this normalized payload for detection and every later crop.
            normalized = ImageOps.exif_transpose(image).convert("RGB")
            width, height = normalized.size
        normalized_buffer = io.BytesIO()
        normalized.save(normalized_buffer, format="PNG")
        inference_contents = normalized_buffer.getvalue()
    except Exception as error:
        raise HTTPException(400, "Uploaded file is not a readable image") from error
    def run_detector(dataset_source: str, model_id: str | None, class_name: str, image_bytes: bytes | None = None, offset: tuple[float, float] = (0, 0)):
        path, detector = selected_model(model_id, dataset_source)
        with tempfile.NamedTemporaryFile(suffix=".png") as temporary:
            temporary.write(image_bytes or inference_contents)
            temporary.flush()
            try:
                results = detector.predict(source=temporary.name, conf=confidence, device="cpu", verbose=False)
            except Exception as error:
                raise HTTPException(500, f"Detection failed: {str(error)[:500]}") from error
        found = []
        if results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
                found.append({"x1": x1 + offset[0], "y1": y1 + offset[1], "x2": x2 + offset[0], "y2": y2 + offset[1], "confidence": float(box.conf[0]), "className": class_name})
        return path, found

    checkpoint, boxes = run_detector("container_detector", modelId, "container")
    response = {"width": width, "height": height, "boxes": boxes, "model": Path(checkpoint).name, "count": len(boxes), "containerDetected": bool(boxes)}
    if castingModelId:
        # Casting holes are detected only inside crops of detected containers.
        casting_boxes, casting_path = [], None
        for index, container_box in enumerate(boxes):
            pad_x = (container_box["x2"] - container_box["x1"]) * cropPadding
            pad_y = (container_box["y2"] - container_box["y1"]) * cropPadding
            cx1 = max(0, math.floor(container_box["x1"] - pad_x)); cy1 = max(0, math.floor(container_box["y1"] - pad_y))
            cx2 = min(width, math.ceil(container_box["x2"] + pad_x)); cy2 = min(height, math.ceil(container_box["y2"] + pad_y))
            with Image.open(io.BytesIO(inference_contents)) as full_image:
                crop_buffer = io.BytesIO()
                full_image.crop((cx1, cy1, cx2, cy2)).save(crop_buffer, format="PNG")
            casting_path, found = run_detector("casting_holes", None if castingModelId == "latest" else castingModelId, "casting_hole", crop_buffer.getvalue(), (cx1, cy1))
            for hole in found:
                hole["containerIndex"] = index + 1
            casting_boxes.extend(found)
        if casting_path is None:
            casting_path, _ = selected_model(None if castingModelId == "latest" else castingModelId, "casting_holes")
        response["castingHoles"] = {"boxes": casting_boxes, "count": len(casting_boxes), "model": Path(casting_path).name, "detected": bool(casting_boxes), "containersProcessed": len(boxes)}
    # OCR is opt-in per request and runs after the existing detector. Keep failures
    # local to the OCR result so detector output remains usable.
    if ocrEnabled:
        from io import BytesIO
        from PIL import Image
        from .container_number_validator import candidates as number_candidates
        from .ocr_service import recognize, recognize_container

        ocr_started = time.perf_counter()
        container_results = []
        try:
            with Image.open(BytesIO(inference_contents)) as source_image:
                source_image = source_image.convert("RGB")
                whole_image = source_image.copy() if ocrWholeImage or ocrMode == "full" else None
                for index, box in enumerate(boxes if ocrMode != "full" else []):
                    x1 = max(0, min(math.floor(box["x1"]), source_image.width - 1))
                    y1 = max(0, min(math.floor(box["y1"]), source_image.height - 1))
                    x2 = max(x1 + 1, min(math.ceil(box["x2"]), source_image.width))
                    y2 = max(y1 + 1, min(math.ceil(box["y2"]), source_image.height))
                    crop = source_image.crop((x1, y1, x2, y2))
                    if ocrMode == "roi":
                        outcome = recognize_container(source_image, box, language=ocrLanguage, model_name=ocrModel,
                            confidence=ocrConfidence, padding=0, roi_positions=roi_values,
                            roi_width=roiWidth/100, roi_height=roiHeight/100, roi_padding=roiPadding/100,
                            rotations=rotation_values, max_attempts=ocrMaxAttempts,
                            full_fallback=ocrFullFallback, preprocessing={"contrast":ocrContrast,"grayscale":ocrGrayscale,"sharpen":ocrSharpen,"upscale":ocrUpscale})
                        container_results.append({"containerIndex":index+1,"containerBox":box,**outcome})
                        continue
                    result = recognize(crop, language=ocrLanguage, model_name=ocrModel)
                    raw_text = " ".join(region["text"] for region in result["regions"])
                    regions = [region for region in result["regions"] if region["confidence"] >= ocrConfidence]
                    accepted_text = " ".join(region["text"] for region in regions)
                    container_results.append({"containerIndex": index + 1, "containerBox": box,
                        "cropRect": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                        "regions": regions, "rawText": raw_text, "recognizedText": accepted_text,
                        "candidates": number_candidates(accepted_text), "elapsedMs": result["elapsedMs"],
                        "error": result.get("error")})
            response["ocr"] = {"enabled": True, "mode":ocrMode,"language": ocrLanguage, "model": ocrModel,
                "confidenceThreshold": ocrConfidence, "containers": container_results,
                "elapsedMs": round((time.perf_counter() - ocr_started) * 1000, 1)}
            if ocrWholeImage or ocrMode == "full":
                whole = recognize(whole_image, language=ocrLanguage, model_name=ocrModel)
                whole_raw_text = " ".join(region["text"] for region in whole["regions"])
                whole_regions = [region for region in whole["regions"] if region["confidence"] >= ocrConfidence]
                whole_text = " ".join(region["text"] for region in whole_regions)
                response["ocr"]["wholeImage"] = {"regions": whole_regions, "rawText": whole_raw_text, "recognizedText": whole_text,
                    "candidates": number_candidates(whole_text), "elapsedMs": whole["elapsedMs"],
                    "error": whole.get("error")}
                response["ocr"]["elapsedMs"] = round((time.perf_counter() - ocr_started) * 1000, 1)
            # Side-by-side count metrics; exact match is computed only when the
            # operator supplies a manually verified ground-truth number.
            roi_regions=sum(len(item.get("regions",[])) for item in container_results)
            roi_numbers=sum(len(item.get("candidates",[])) for item in container_results)
            response["ocr"]["comparison"]={"relativeRoi":{"containersProcessed":len(container_results),"textRegionsDetected":roi_regions,"numbersRecognized":roi_numbers,"failedRecognitions":sum(not item.get("candidates") for item in container_results),"averageProcessingMs":round(sum(item.get("elapsedMs",0) for item in container_results)/max(1,len(container_results)),1)},"existing":{"containersProcessed":len(boxes) if ocrWholeImage or ocrMode == "full" else 0,"textRegionsDetected":len(response["ocr"].get("wholeImage",{}).get("regions",[])),"numbersRecognized":len(response["ocr"].get("wholeImage",{}).get("candidates",[])),"failedRecognitions":int(not bool(response["ocr"].get("wholeImage",{}).get("candidates"))) if ocrWholeImage or ocrMode == "full" else 0,"averageProcessingMs":response["ocr"].get("wholeImage",{}).get("elapsedMs")},"groundTruth":ocrGroundTruth.strip().upper() or None}
            truth=ocrGroundTruth.strip().upper()
            if truth:
                response["ocr"]["comparison"]["relativeRoi"]["exactMatch"]=any(c.get("candidate")==truth for item in container_results for c in item.get("candidates",[]))
                response["ocr"]["comparison"]["existing"]["exactMatch"]=any(c.get("candidate")==truth for c in response["ocr"].get("wholeImage",{}).get("candidates",[])) if ocrWholeImage or ocrMode == "full" else None
        except Exception as error:
            response["ocr"] = {"enabled": True, "error": str(error)[:500],
                "containers": container_results, "elapsedMs": round((time.perf_counter() - ocr_started) * 1000, 1)}
    response["inferenceElapsedMs"] = round((time.perf_counter() - inference_started) * 1000, 1)
    return response


@app.post("/api/training")
def start_training(request: TrainRequest):
    if OBSERVABILITY_ONLY:
        raise HTTPException(403, "This observability instance is read-only.")
    if request.initMode == "base" and request.checkpointId:
        raise HTTPException(400, "Select Fine-tune or Resume to use a checkpoint")
    if request.initMode in {"finetune", "resume"}:
        if not request.checkpointId:
            raise HTTPException(400, "Choose a saved or uploaded .pt checkpoint first")
        _, checkpoint = resolve_checkpoint(request.checkpointId)
        if request.initMode == "resume" and not checkpoint.get("resumeAllowed"):
            raise HTTPException(400, "This checkpoint cannot resume training. Choose Fine-tune to start a new run from its weights.")
    job_id = uuid.uuid4().hex
    request_data = request.model_dump() if hasattr(request, "model_dump") else request.dict()
    job = {"id": job_id, "modelType": "yolo", "status": "queued", "createdAt": utc_now(),
           "updatedAt": utc_now(), "epoch": 0, "totalEpochs": request.epochs,
           "epochs": request.epochs, "imageSize": request.imageSize, "batch": request.batch,
           "baseModel": request.baseModel, "initMode": request.initMode,
           "datasetSource": request.datasetSource,
           "checkpointId": request.checkpointId, "request": request_data,
           "message": "Training queued for the independent worker."}
    try:
        job_queue.create_job(RUNS_DIR, "yolo", job)
    except FileExistsError as error:
        raise HTTPException(409, "Generated job ID already exists; retry submission.") from error
    return job


class ExportRequest(BaseModel):
    imageSize: int = Field(default=640, ge=320, le=1280)
    dynamic: bool = False
    opset: int = Field(default=17, ge=12, le=23)


def export_worker(export_id: str, request: ExportRequest) -> None:
    global _active_export
    path = export_job_path(export_id)
    job = json.loads(path.read_text(encoding="utf-8"))
    try:
        job.update(status="running", message="Loading checkpoint and preparing ONNX export.", updatedAt=utc_now())
        save_export(job)
        checkpoint, _ = resolve_checkpoint(job["checkpointId"])
        output_dir = RUNS_DIR / "exports" / export_id
        output_dir.mkdir(parents=True, exist_ok=True)
        staged_checkpoint = output_dir / "checkpoint.pt"
        shutil.copy2(checkpoint, staged_checkpoint)
        from ultralytics import YOLO
        import onnx

        model = YOLO(str(staged_checkpoint))
        job.update(message=f"Exporting ONNX at {request.imageSize}px, opset {request.opset}.", updatedAt=utc_now())
        save_export(job)
        output = model.export(format="onnx", imgsz=request.imageSize, dynamic=request.dynamic, opset=request.opset, simplify=False, device="cpu")
        exported = Path(output).resolve()
        if not exported.is_file() or exported.stat().st_size == 0:
            raise RuntimeError("Exporter did not produce a nonempty ONNX file")
        onnx.checker.check_model(onnx.load(str(exported)))
        final_path = output_dir / "model.onnx"
        if exported != final_path:
            shutil.move(str(exported), final_path)
        job.update(status="completed", message="ONNX graph exported and validated.", updatedAt=utc_now(), filename=final_path.name, size=final_path.stat().st_size)
        save_export(job)
    except Exception as error:
        job.update(status="failed", message=str(error)[:1200], updatedAt=utc_now())
        save_export(job)
    finally:
        with _export_lock:
            _active_export = None


@app.post("/api/checkpoints/{checkpoint_id}/export/onnx")
def start_onnx_export(checkpoint_id: str, request: ExportRequest):
    global _active_export
    if OBSERVABILITY_ONLY:
        raise HTTPException(403, "This observability instance is read-only.")
    _, descriptor = resolve_checkpoint(checkpoint_id)
    dataset_source = "container_detector"
    checkpoint_name = descriptor.get("name") or descriptor.get("originalName") or checkpoint_id[:8]
    if descriptor.get("jobId"):
        try:
            source_job = read_job(descriptor["jobId"])
            dataset_source = (
                source_job.get("datasetSource")
                or (source_job.get("request") or {}).get("datasetSource")
                or dataset_source
            )
            base_label = Path(str(source_job.get("baseModel", "yolo"))).stem.upper()
            checkpoint_name = f"{base_label} {descriptor.get('kind', 'best')}.pt · {descriptor['jobId'][:8]}"
        except HTTPException:
            pass
    try:
        import onnx  # noqa: F401
    except ImportError as error:
        raise HTTPException(503, "ONNX export support is not installed. Rebuild AI-VIsion-demo and try again.") from error
    with _export_lock:
        if _active_export:
            raise HTTPException(409, "An ONNX export is already running")
        export_id = uuid.uuid4().hex
        job = {"id": export_id, "checkpointId": checkpoint_id, "checkpointName": checkpoint_name,
               "datasetSource": dataset_source, "status": "queued", "createdAt": utc_now(),
               "updatedAt": utc_now(), "imageSize": request.imageSize, "dynamic": request.dynamic,
               "opset": request.opset, "message": "Export queued."}
        save_export(job)
        _active_export = export_id
        threading.Thread(target=export_worker, args=(export_id, request), daemon=True).start()
    return job


@app.get("/api/exports")
def list_exports():
    directory = RUNS_DIR / "exports"
    jobs = []
    if directory.is_dir():
        for path in sorted(directory.glob("[a-f0-9]" * 32 + ".json"), key=lambda item: item.stat().st_mtime, reverse=True):
            try:
                jobs.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
    return {"exports": jobs}


@app.get("/api/exports/{export_id}")
def get_export(export_id: str):
    path = export_job_path(export_id)
    if not path.is_file():
        raise HTTPException(404, "Export not found")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/exports/{export_id}/download")
def download_export(export_id: str, format: str = "onnx"):
    if format not in {"onnx", "pt"}:
        raise HTTPException(400, "Format must be onnx or pt")
    job_file = export_job_path(export_id)
    if not job_file.is_file():
        raise HTTPException(404, "Export not found")
    job = json.loads(job_file.read_text(encoding="utf-8"))
    if format == "pt":
        source, _ = resolve_checkpoint(job["checkpointId"])
        return FileResponse(source, filename=source.name, media_type="application/octet-stream")
    path = RUNS_DIR / "exports" / export_id / "model.onnx"
    if job.get("status") != "completed" or not path.is_file() or not path.resolve().is_relative_to((RUNS_DIR / "exports" / export_id).resolve()):
        raise HTTPException(404, "Completed ONNX export not found")
    return FileResponse(path, filename=path.name, media_type="application/octet-stream")


@app.get("/api/training/latest")
def latest_training():
    jobs_dir = RUNS_DIR / "jobs"
    files = sorted(jobs_dir.glob("*/job.json"), key=lambda path: path.stat().st_mtime, reverse=True) if jobs_dir.exists() else []
    return json.loads(files[0].read_text(encoding="utf-8")) if files else {"status": "none"}


@app.get("/api/training/{job_id}")
def training_status(job_id: str):
    return read_job(job_id)


@app.post("/api/training/{job_id}/stop")
def stop_training(job_id: str):
    job = read_job(job_id)
    if job.get("status") not in {"queued", "preparing", "running"}:
        raise HTTPException(409, "Training can only be stopped before final evaluation")
    job_queue.request_cancel(job_path(job_id).parent)
    job["stopRequested"] = True
    job["message"] = "Stop requested. The independent worker will stop at its next safe checkpoint boundary."
    return {"ok": True, "stopRequested": True, "job": job}


@app.get("/api/training/{job_id}/metrics")
def training_metrics(job_id: str):
    return metric_history(job_id)


@app.get("/api/training/{job_id}/logs")
def training_logs(job_id: str):
    job = read_job(job_id)
    metadata = job_path(job_id)
    log_files = [metadata.parent / "training.log", results_csv_path(metadata, job).parent / "results.csv"]
    content = []
    for path in log_files:
        if not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            content.append({"name": path.name, "path": str(path.relative_to(RUNS_DIR)), "tail": lines[-300:]})
        except OSError:
            continue
    return {"runId": job_id, "events": job.get("events", []), "failureReason": job.get("failureReason"), "files": content}


@app.on_event("startup")
def recover_jobs():
    if OBSERVABILITY_ONLY:
        return
    jobs_dir = RUNS_DIR / "jobs"
    # Job execution belongs to the independent worker. Web startup must never
    # rewrite worker-owned active statuses or infer that its restart interrupted them.
    backfill_job_metrics()
    exports_dir = RUNS_DIR / "exports"
    if exports_dir.is_dir():
        for metadata in exports_dir.glob("[a-f0-9]" * 32 + ".json"):
            try:
                export = json.loads(metadata.read_text(encoding="utf-8"))
                if export.get("status") in {"queued", "running"}:
                    export.update(status="failed", updatedAt=utc_now(), message="Server restarted during ONNX export. Start the export again.")
                    save_export(export)
            except (OSError, ValueError):
                continue


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
