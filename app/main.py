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

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, PrivateAttr, model_validator
import requests
from app import dataset_catalog
from app import inference_pipeline
from app import job_queue
from app import onnx_comparison
from app import training_config

crop_container_region = inference_pipeline.crop_container_region
decode_onnx_output = inference_pipeline.decode_onnx_output
prepare_onnx_input = inference_pipeline.prepare_onnx_input
resolve_stage_image_size = inference_pipeline.resolve_stage_image_size
run_onnx_on_bgr = inference_pipeline.run_onnx_on_bgr

ROOT = Path(__file__).parent
DATASET_ROOT = Path(os.getenv("DATASET_ROOT", "/dataset")).resolve()
RUNS_DIR = Path(os.getenv("RUNS_DIR", "/runs")).resolve()
SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
_lock = threading.RLock()
_catalog_lock = threading.RLock()
_active_training: str | None = None
_model_lock = threading.Lock()
_loaded_model: tuple[str, Any] | None = None
_model_explorer_lock = threading.RLock()
_onnx_model_lock = threading.Lock()
_onnx_sessions: dict[str, tuple[int, Any]] = {}
_explorer_lock = threading.Lock()
_explorer_cache: dict[str, Any] | None = None
_EXPLORER_CACHE_TTL = 300.0
_THUMB_CACHE_DIR = Path(tempfile.gettempdir()) / "ai-vision-dataset-thumbs"
_export_lock = threading.Lock()
_active_export: str | None = None
_compare_lock = threading.Lock()
_compare_jobs: dict[str, dict[str, Any]] = {}
OBSERVABILITY_ONLY = os.getenv("OBSERVABILITY_ONLY", "0").lower() in {"1", "true", "yes"}
LABELER_DB = Path(os.getenv("LABELER_DB", "/labeler-data/container-labeler.sqlite3"))
LABELER_UPSTREAM = os.getenv("LABELER_UPSTREAM", "http://labeler:8765").rstrip("/")
_HOP_BY_HOP_HEADERS = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
})
app = FastAPI(title="AI Vision", version="1.0.0")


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
            "imageSize": int(os.getenv("INFERENCE_MODEL_IMAGE_SIZE", "1280")),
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
        is_dynamic = bool(export.get("dynamic"))
        source_job: dict[str, Any] = {}
        match = re.fullmatch(r"([a-f0-9]{32})-(best|last)", checkpoint_id)
        if match and (not dataset_source or not checkpoint_label or is_dynamic):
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
        if is_dynamic:
            image_size = int(source_job.get("imageSize") or (source_job.get("request") or {}).get("imageSize") or 1280)
        else:
            image_size = int(export.get("imageSize") or 640)
        size_label = "dynamic" if is_dynamic else f"{image_size}px"
        models.append({
            "id": export_id,
            "name": f"{prefix}{checkpoint_label} · {size_label} · {export_id[:8]}",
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
                available_providers = ort.get_available_providers()
                infer_device = os.getenv("INFERENCE_DEVICE", "auto").strip().lower()
                providers = (
                    ["CUDAExecutionProvider", "CPUExecutionProvider"]
                    if infer_device != "cpu" and "CUDAExecutionProvider" in available_providers
                    else ["CPUExecutionProvider"]
                )
                session = ort.InferenceSession(key, providers=providers)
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
                source = training_config.normalize_dataset_source(job.get("datasetSource") or (job.get("request") or {}).get("datasetSource"))
                label = "Casting holes" if source == "casting_holes" else "Container"
                image_size = training_config.resolve_training_image_size(job, source)
                models.append({"id": job["id"], "datasetSource": source, "imageSize": image_size, "name": f"{label} {Path(job.get('baseModel', 'yolo26n.pt')).stem.upper()} · {job['id'][:8]}", "path": str(best), "createdAt": job.get("updatedAt"), "epochs": job.get("epochs"), "metrics": job.get("metrics", {})})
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
            dataset_source = training_config.normalize_dataset_source(job.get("datasetSource") or (job.get("request") or {}).get("datasetSource"))
            task_meta = training_config.task_defaults(dataset_source)
            resolved_image_size = training_config.resolve_training_image_size(job, dataset_source)
            runs.append({
                "id": job_id,
                "shortId": job_id[:8],
                "name": f"{model_label} Training — {readable_time}" if readable_time else f"{model_label} Training run",
                "baseModel": model_label,
                "taskType": job.get("taskType") or task_meta["taskType"],
                "taskLabel": task_meta["label"],
                "classNames": job.get("classNames") or task_meta["classNames"],
                "datasetSource": dataset_source,
                "imageSize": resolved_image_size,
                "batch": job.get("batch") or (job.get("config") or {}).get("batch") or (job.get("request") or {}).get("batch"),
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
                    dataset_source = training_config.normalize_dataset_source(job.get("datasetSource") or (job.get("request") or {}).get("datasetSource"))
                    checkpoints.append({
                        "id": f"{job_id}-{kind}",
                        "name": f"{Path(job.get('baseModel', 'YOLO')).stem.upper()} {kind}.pt · {job_id[:8]}",
                        "filename": path.name,
                        "kind": kind,
                        "source": "training run",
                        "datasetSource": dataset_source,
                        "imageSize": training_config.resolve_training_image_size(job, dataset_source),
                        "batch": job.get("batch") or (job.get("config") or {}).get("batch") or (job.get("request") or {}).get("batch"),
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


def model_explorer_registry_path() -> Path:
    return RUNS_DIR / "model_explorer.json"


def format_architecture_label(raw: str | None, fallback: str = "") -> str:
    value = str(raw or "").strip()
    if not value:
        return fallback
    stem = Path(value).stem
    lower = stem.lower()
    if lower.startswith("yolo"):
        return f"YOLO{stem[4:]}"
    return stem


def discover_available_pt_files(registered_paths: set[str] | None = None) -> list[dict[str, Any]]:
    registered = registered_paths if registered_paths is not None else set()
    discovered: list[dict[str, Any]] = []
    seen_rel: set[str] = set()
    if not RUNS_DIR.is_dir():
        return discovered

    jobs_dir = RUNS_DIR / "jobs"
    if jobs_dir.is_dir():
        for job_dir in sorted(jobs_dir.iterdir()):
            if not job_dir.is_dir():
                continue
            job_data: dict[str, Any] = {}
            job_file = job_dir / "job.json"
            try:
                if job_file.is_file():
                    job_data = json.loads(job_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                job_data = {}
            if job_data.get("resumedBy"):
                continue
            job_id = str(job_data.get("id") or job_dir.name)
            dataset_source = (
                job_data.get("datasetSource")
                or (job_data.get("request") or {}).get("datasetSource")
                or "container_detector"
            )
            arch = format_architecture_label(job_data.get("baseModel"), "YOLO26n")
            prefix = "Casting holes" if dataset_source == "casting_holes" else "Container"
            suggested_type = "Casting Hole Detection" if dataset_source == "casting_holes" else "Container Detection"
            weights_dir = checkpoint_weight_dir(job_file, job_data) if job_data else (job_dir / "results" / "container" / "weights")
            for kind in ("best", "last"):
                pt_path = (weights_dir / f"{kind}.pt").resolve()
                if not pt_path.is_file() or not pt_path.is_relative_to(RUNS_DIR):
                    continue
                rel = pt_path.relative_to(RUNS_DIR).as_posix()
                if rel in seen_rel:
                    continue
                seen_rel.add(rel)
                stat = pt_path.stat()
                img_size = training_config.resolve_training_image_size(job_data, dataset_source)
                best_metrics = job_data.get("bestMetrics") or {}
                discovered.append({
                    "relativePath": rel,
                    "filename": pt_path.name,
                    "sizeBytes": stat.st_size,
                    "modifiedAt": checkpoint_timestamp(pt_path),
                    "suggestedName": f"{prefix} {arch} · {job_id[:8]} ({kind}.pt)",
                    "suggestedType": suggested_type,
                    "suggestedArchitecture": arch,
                    "datasetSource": dataset_source,
                    "imageSize": img_size,
                    "epochs": job_data.get("epoch") or job_data.get("epochs"),
                    "bestMap50": best_metrics.get("metrics/mAP50(B)"),
                    "bestMap5095": best_metrics.get("metrics/mAP50-95(B)"),
                    "precision": best_metrics.get("metrics/precision(B)"),
                    "recall": best_metrics.get("metrics/recall(B)"),
                    "jobId": job_id,
                    "jobStatus": job_data.get("status"),
                    "kind": kind,
                    "registered": rel in registered,
                })

    uploads_dir = RUNS_DIR / "checkpoints"
    if uploads_dir.is_dir():
        for pt_path in sorted(uploads_dir.glob("*.pt")):
            resolved = pt_path.resolve()
            if not resolved.is_file() or not resolved.is_relative_to(RUNS_DIR):
                continue
            rel = resolved.relative_to(RUNS_DIR).as_posix()
            if rel in seen_rel:
                continue
            seen_rel.add(rel)
            meta_file = uploads_dir / f"{pt_path.stem}.json"
            saved: dict[str, Any] = {}
            try:
                if meta_file.is_file():
                    saved = json.loads(meta_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                saved = {}
            orig_name = str(saved.get("name") or saved.get("originalName") or pt_path.name)
            inferred_arch = ""
            lower_name = orig_name.lower()
            for token, label in (("yolo26n", "YOLO26n"), ("yolo26s", "YOLO26s"), ("yolo26m", "YOLO26m"),
                                 ("yolo26l", "YOLO26l"), ("yolo26x", "YOLO26x")):
                if token in lower_name:
                    inferred_arch = label
                    break
            inferred_type = "Casting Hole Detection" if "casting" in lower_name else "Container Detection"
            stat = resolved.stat()
            discovered.append({
                "relativePath": rel,
                "filename": orig_name,
                "sizeBytes": stat.st_size,
                "modifiedAt": saved.get("createdAt") or checkpoint_timestamp(resolved),
                "suggestedName": Path(orig_name).stem,
                "suggestedType": inferred_type,
                "suggestedArchitecture": inferred_arch,
                "datasetSource": "casting_holes" if inferred_type == "Casting Hole Detection" else "container_detector",
                "jobId": None,
                "jobStatus": "uploaded",
                "kind": "uploaded",
                "registered": rel in registered,
            })

    return sorted(discovered, key=lambda item: (item.get("registered", False), -(item.get("sizeBytes") or 0), item["relativePath"]))


def save_model_explorer_registry(state: dict[str, Any]) -> None:
    if OBSERVABILITY_ONLY:
        return
    path = model_explorer_registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def load_model_explorer_registry(seed_if_missing: bool = True) -> dict[str, Any]:
    path = model_explorer_registry_path()
    with _model_explorer_lock:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("models"), list):
                    cleaned = []
                    for m in data["models"]:
                        rel = str(m.get("relativePath", ""))
                        if rel.startswith("classifiers/") or m.get("modelType") == "Classification":
                            continue
                        is_casting = (
                            m.get("modelType") == "Casting Hole Detection"
                            or m.get("datasetSource") == "casting_holes"
                        )
                        cleaned.append({
                            **m,
                            "modelType": "Casting Hole Detection" if is_casting else "Container Detection",
                            "datasetSource": "casting_holes" if is_casting else "container_detector",
                        })
                    active_det = data.get("activeDetectionModelId")
                    active_cast = data.get("activeCastingModelId")
                    removed_paths = [str(p).strip() for p in (data.get("removedPaths") or []) if str(p).strip()]
                    if seed_if_missing:
                        known_paths = {str(m.get("relativePath", "")).strip() for m in cleaned} | set(removed_paths)
                        added_new = False
                        for item in discover_available_pt_files():
                            rel = item["relativePath"]
                            if item.get("kind") != "best" or item.get("jobStatus") != "completed" or rel in known_paths:
                                continue
                            model_type = item["suggestedType"]
                            cleaned.insert(0, {
                                "id": uuid.uuid4().hex,
                                "name": item["suggestedName"],
                                "modelType": model_type,
                                "architecture": item["suggestedArchitecture"] or "YOLO26n",
                                "relativePath": rel,
                                "imageSize": item.get("imageSize") or training_config.task_defaults(item.get("datasetSource"))["defaultImageSize"],
                                "addedAt": item.get("modifiedAt") or utc_now(),
                                "datasetSource": item.get("datasetSource") or (
                                    "casting_holes" if model_type == "Casting Hole Detection" else "container_detector"
                                ),
                            })
                            known_paths.add(rel)
                            added_new = True
                    else:
                        added_new = False
                    if active_det and not any(m["id"] == active_det and m["modelType"] == "Container Detection" for m in cleaned):
                        active_det = None
                    if active_cast and not any(m["id"] == active_cast and m["modelType"] == "Casting Hole Detection" for m in cleaned):
                        active_cast = None
                    state = {
                        "activeDetectionModelId": active_det,
                        "activeCastingModelId": active_cast,
                        "models": cleaned,
                        "removedPaths": removed_paths,
                    }
                    if added_new and not OBSERVABILITY_ONLY:
                        try:
                            save_model_explorer_registry(state)
                        except OSError:
                            pass
                    return state
            except (OSError, ValueError):
                pass
        if not seed_if_missing:
            return {"activeDetectionModelId": None, "activeCastingModelId": None, "models": []}

        seeded_models: list[dict[str, Any]] = []
        active_det: str | None = None
        active_cast: str | None = None
        for item in discover_available_pt_files():
            if item.get("kind") != "best" or item.get("jobStatus") != "completed":
                continue
            model_id = uuid.uuid4().hex
            model_type = item["suggestedType"]
            entry = {
                "id": model_id,
                "name": item["suggestedName"],
                "modelType": model_type,
                "architecture": item["suggestedArchitecture"] or "YOLO26n",
                "relativePath": item["relativePath"],
                "addedAt": item.get("modifiedAt") or utc_now(),
                "datasetSource": item.get("datasetSource") or (
                    "casting_holes" if model_type == "Casting Hole Detection" else "container_detector"
                ),
            }
            seeded_models.append(entry)
            if model_type == "Container Detection" and active_det is None:
                active_det = model_id
            elif model_type == "Casting Hole Detection" and active_cast is None:
                active_cast = model_id
        state = {
            "activeDetectionModelId": active_det,
            "activeCastingModelId": active_cast,
            "models": seeded_models,
        }
        if seeded_models and not OBSERVABILITY_ONLY:
            try:
                save_model_explorer_registry(state)
            except OSError:
                pass
        return state


def enrich_model_explorer_entry(entry: dict[str, Any], active_det: str | None, active_cast: str | None,
                                discovered_by_rel: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    rel = str(entry.get("relativePath", "")).strip().lstrip("/")
    candidate = (RUNS_DIR / rel).resolve() if rel else Path("/nonexistent")
    valid_path = bool(rel) and candidate.is_relative_to(RUNS_DIR) and candidate.is_file()
    size_bytes = candidate.stat().st_size if valid_path else 0
    modified_at = checkpoint_timestamp(candidate) if valid_path else None
    is_casting = "casting" in str(entry.get("modelType", "")).lower() or entry.get("datasetSource") == "casting_holes"
    model_type = "Casting Hole Detection" if is_casting else "Container Detection"
    dataset_source = "casting_holes" if is_casting else "container_detector"
    model_id = str(entry.get("id", ""))
    is_active = (model_id == active_cast) if is_casting else (model_id == active_det)
    status = "Active" if (is_active and valid_path) else ("Available" if valid_path else "Missing")
    disc = (discovered_by_rel or {}).get(rel) or {}
    resolved_img_size = entry.get("imageSize") or disc.get("imageSize") or training_config.task_defaults(dataset_source)["defaultImageSize"]
    return {
        "id": model_id,
        "name": str(entry.get("name") or Path(rel).name),
        "modelType": model_type,
        "architecture": str(entry.get("architecture") or disc.get("suggestedArchitecture") or "YOLO26n"),
        "relativePath": rel,
        "filename": Path(rel).name if rel else "",
        "sizeBytes": size_bytes,
        "addedAt": entry.get("addedAt"),
        "modifiedAt": modified_at,
        "exists": valid_path,
        "active": is_active,
        "status": status,
        "datasetSource": dataset_source,
        "imageSize": int(resolved_img_size),
        "epochs": disc.get("epochs"),
        "bestMap50": disc.get("bestMap50"),
        "bestMap5095": disc.get("bestMap5095"),
        "precision": disc.get("precision"),
        "recall": disc.get("recall"),
        "jobId": disc.get("jobId"),
        "jobStatus": disc.get("jobStatus"),
        "kind": disc.get("kind") or Path(rel).stem,
    }


def model_explorer_snapshot() -> dict[str, Any]:
    state = load_model_explorer_registry(seed_if_missing=True)
    reg_paths = {str(m.get("relativePath", "")).strip() for m in state["models"]}
    available = discover_available_pt_files(reg_paths)
    by_rel = {item["relativePath"]: item for item in available}
    active_det = state.get("activeDetectionModelId")
    active_cast = state.get("activeCastingModelId")
    models_list = [
        enrich_model_explorer_entry(m, active_det, active_cast, by_rel)
        for m in state["models"]
    ]
    return {
        "models": models_list,
        "activeDetectionModelId": active_det,
        "activeCastingModelId": active_cast,
        "availableFiles": available,
    }


def selected_model(model_id: str | None = None, dataset_source: str = "container_detector") -> tuple[str, Any]:
    global _loaded_model
    resolved_path: str | None = None

    state = load_model_explorer_registry(seed_if_missing=False)
    explorer_models = state.get("models") or []
    target_source = "casting_holes" if dataset_source == "casting_holes" else "container_detector"
    active_id = state.get("activeCastingModelId") if target_source == "casting_holes" else state.get("activeDetectionModelId")
    if model_id:
        reg_match = next((m for m in explorer_models if m.get("id") == model_id), None)
        if reg_match:
            candidate = (RUNS_DIR / str(reg_match.get("relativePath", ""))).resolve()
            if not candidate.is_relative_to(RUNS_DIR) or not candidate.is_file():
                raise HTTPException(404, f"Registered model file is missing: {reg_match.get('relativePath')}")
            resolved_path = str(candidate)
    elif active_id:
        reg_match = next((m for m in explorer_models if m.get("id") == active_id), None)
        if reg_match:
            candidate = (RUNS_DIR / str(reg_match.get("relativePath", ""))).resolve()
            if candidate.is_relative_to(RUNS_DIR) and candidate.is_file():
                resolved_path = str(candidate)

    if not resolved_path:
        models = [m for m in checkpoint_models() if m.get("datasetSource", "container_detector") == dataset_source]
        match = next((model for model in models if model["id"] == model_id), None) if model_id else (models[0] if models else None)
        if not match:
            raise HTTPException(409 if not models else 404, ("Train a casting-hole detector before running inference" if dataset_source == "casting_holes" else "Train a container detector before running inference") if not models else "Trained model not found")
        resolved_path = match["path"]

    with _model_lock:
        if _loaded_model and _loaded_model[0] == resolved_path:
            return resolved_path, _loaded_model[1]
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise HTTPException(503, "Ultralytics is unavailable in this runtime") from error
        try:
            model = YOLO(resolved_path)
        except Exception as error:
            raise HTTPException(500, f"Could not load PyTorch detection model: {str(error)[:300]}") from error
        _loaded_model = (resolved_path, model)
        return resolved_path, model


class TrainRequest(BaseModel):
    _explicit_fields: set[str] = PrivateAttr(default_factory=set)
    epochs: int | None = Field(default=None, ge=1, le=300)
    imageSize: int | None = Field(default=None, ge=320, le=1280)
    batch: int | None = Field(default=None, ge=1, le=32)
    baseModel: str | None = Field(default=None, pattern=r"^yolo26[nsmlx]\.pt$")
    initMode: str = Field(default="base", pattern=r"^(base|finetune|resume)$")
    checkpointId: str | None = None
    datasetSource: str = Field(default="container_detector", pattern=r"^(container_detector|casting_holes)$")
    rect: bool = False
    mosaic: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def apply_task_defaults(self) -> "TrainRequest":
        self._explicit_fields = {k for k in self.model_fields_set if getattr(self, k) is not None}
        defaults = training_config.task_defaults(self.datasetSource)
        self.datasetSource = defaults["datasetSource"]
        if self.epochs is None:
            self.epochs = int(defaults["defaultEpochs"])
        if self.imageSize is None:
            self.imageSize = int(defaults["defaultImageSize"])
        if self.batch is None:
            self.batch = int(defaults["defaultBatch"])
        if self.baseModel is None:
            self.baseModel = str(defaults["defaultBaseModel"])
        return self


@app.get("/api/training/defaults")
def training_defaults():
    return {"tasks": training_config.TASK_TRAINING_DEFAULTS}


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
        task_meta = training_config.task_defaults(request.datasetSource)
        device = os.getenv("TRAINING_DEVICE", "cpu").strip() or "cpu"
        use_amp = device.lower() != "cpu"
        job.update(
            status="preparing",
            taskType=task_meta["taskType"],
            datasetSource=task_meta["datasetSource"],
            classNames=task_meta["classNames"],
            imageSize=request.imageSize,
            batch=request.batch,
            epochs=request.epochs,
            totalEpochs=request.epochs,
            baseModel=request.baseModel,
            startedAt=job.get("startedAt") or utc_now(),
            updatedAt=utc_now(),
            message="Validating labels and creating leakage-aware dataset splits.",
        )
        save_job(job)
        if request.datasetSource == "casting_holes":
            yaml_path, split_counts, fingerprint, skipped_images, dataset_diagnostics = build_casting_hole_dataset(job_id)
        else:
            yaml_path, split_counts, fingerprint, skipped_images, dataset_diagnostics = build_training_dataset(job_id)
        job.update(status="running", updatedAt=utc_now(), message=f"Training on {device.upper()} at {request.imageSize}px (batch {request.batch}). {skipped_images} images with missing or invalid labels were excluded.", splitCounts=split_counts, skippedImages=skipped_images, datasetFingerprint=fingerprint, datasetVersionId=dataset_diagnostics.get("datasetVersionId"), datasetDiagnostics=dataset_diagnostics)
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
        job["config"] = {"taskType": task_meta["taskType"], "datasetSource": task_meta["datasetSource"], "classNames": task_meta["classNames"], "mode": request.initMode, "initialModel": str(checkpoint_path) if checkpoint_path else request.baseModel, "datasetYaml": str(yaml_path), "epochs": request.epochs, "imageSize": request.imageSize, "batch": request.batch, "device": device, "workers": 0, "cache": False, "amp": use_amp, "rect": request.rect, "mosaic": request.mosaic, "patience": 20, "seed": 42, "deterministic": True, "optimizer": "Ultralytics default (actual runtime optimizer is recorded after trainer initialization)"}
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
        train_kwargs: dict[str, Any] = {
            "data": str(yaml_path), "epochs": request.epochs, "imgsz": request.imageSize,
            "batch": request.batch, "device": device, "workers": 0, "cache": False,
            "amp": use_amp, "rect": request.rect, "project": str(job_dir / "results"),
            "name": "container", "exist_ok": True, "plots": True, "save": True,
            "patience": 20, "resume": request.initMode == "resume",
        }
        if request.mosaic is not None:
            train_kwargs["mosaic"] = request.mosaic
        model.train(**train_kwargs)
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
        test_result = test_model.val(data=str(yaml_path), split="test", imgsz=request.imageSize, batch=request.batch, device=device, workers=0, plots=True, verbose=False)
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
        formatted_error = training_config.format_training_error(error, int(request.imageSize or 640), int(request.batch or 1))
        job.update(status="failed", updatedAt=finished_at, finishedAt=finished_at, elapsedSeconds=elapsed, message=formatted_error, failureReason=traceback.format_exc()[-8000:])
        append_job_event(job, "error", formatted_error, "training")
        save_job(job)
    finally:
        with _lock:
            _active_training = None


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "project": "AI Vision",
        "readOnly": OBSERVABILITY_ONLY,
        "labelerUrl": "/labeler/",
    }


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


def labeler_container_count_map() -> dict[str, int]:
    """Map source image relative paths (and filenames) to container count (1 or 2) from LABELER_DB."""
    if not LABELER_DB.is_file():
        return {}
    counts: dict[str, int] = {}
    try:
        conn = sqlite3.connect(f"file:{LABELER_DB}?mode=ro", uri=True, timeout=5)
        conn.row_factory = sqlite3.Row
        try:
            has_counts = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='container_counts'"
            ).fetchone()
            if has_counts:
                rows = conn.execute("""
                    SELECT COALESCE(NULLIF(a.source_path, ''), c.path) AS src, c.container_count
                    FROM container_counts c
                    JOIN text_sessions t ON t.id = c.session_id
                    LEFT JOIN text_annotations a ON a.session_id = c.session_id AND a.path = c.path
                    WHERE t.root_name = 'container_images_verified'
                      AND (a.active IS NULL OR a.active = 1)
                      AND c.container_count IN (1, 2)
                """).fetchall()
                for row in rows:
                    raw = str(row["src"] or "").replace("\\", "/").split(".__container_box_")[0].lstrip("/")
                    if not raw or ".." in Path(raw).parts:
                        continue
                    cnt = int(row["container_count"])
                    counts[raw] = max(counts.get(raw, 0), cnt)
                    name = Path(raw).name
                    counts[name] = max(counts.get(name, 0), cnt)

            has_source_counts = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='source_container_counts'"
            ).fetchone()
            if has_source_counts:
                for row in conn.execute("SELECT source_path, container_count FROM source_container_counts").fetchall():
                    cnt = int(row["container_count"])
                    if cnt not in (1, 2):
                        continue
                    raw = str(row["source_path"] or "").replace("\\", "/").lstrip("/")
                    if raw and ".." not in Path(raw).parts:
                        counts[raw] = cnt
                        counts[Path(raw).name] = cnt
        finally:
            conn.close()
    except sqlite3.Error:
        return {}
    return counts


def dataset_explorer_index() -> dict[str, Any]:
    global _explorer_cache
    image_root = dataset_image_root()
    labels_root = DATASET_ROOT / "labels"
    img_mtime = image_root.stat().st_mtime_ns if image_root.is_dir() else 0
    lbl_mtime = labels_root.stat().st_mtime_ns if labels_root.is_dir() else 0
    db_key = str(LABELER_DB)
    db_mtime = LABELER_DB.stat().st_mtime_ns if LABELER_DB.is_file() else 0
    root_key = str(DATASET_ROOT)
    now = time.monotonic()

    with _explorer_lock:
        cached = _explorer_cache
        if (
            cached is not None
            and cached["root"] == root_key
            and cached["imgMtime"] == img_mtime
            and cached["lblMtime"] == lbl_mtime
            and cached.get("dbKey") == db_key
            and cached.get("dbMtime") == db_mtime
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

    count_map = labeler_container_count_map()
    entries: list[tuple[str, str, str, str, int, list[tuple[float, float, float, float]], str | None, int | None]] = []
    total_boxes = annotated_images = total_images = one_count = two_count = 0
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
        container_count = count_map.get(relative) or count_map.get(image.name)
        if container_count == 1:
            one_count += 1
        elif container_count == 2:
            two_count += 1
        entries.append((relative, image.name, image.name.casefold(), status, count, boxes, error, container_count))

    built = {
        "root": root_key,
        "imgMtime": img_mtime,
        "lblMtime": lbl_mtime,
        "dbKey": db_key,
        "dbMtime": db_mtime,
        "builtAt": time.monotonic(),
        "stats": {
            "totalImages": total_images,
            "annotatedImages": annotated_images,
            "unannotatedImages": max(0, total_images - annotated_images),
            "totalBoxes": total_boxes,
        },
        "countStats": {
            "oneContainer": one_count,
            "twoContainers": two_count,
            "unlabeled": max(0, total_images - one_count - two_count),
        },
        "entries": entries,
    }
    with _explorer_lock:
        _explorer_cache = built
    return built


@app.get("/api/dataset/explorer/detection")
def dataset_explorer_detection(page: int = 1, pageSize: int = 50, search: str = "", annotation: str = "all", nameDirection: str = "all", containerCount: str = "all"):
    page, page_size = dataset_explorer_page(page, pageSize)
    if annotation not in {"all", "annotated", "unannotated"}:
        raise HTTPException(400, "Invalid annotation filter")
    if nameDirection not in {"all", "left", "right", "top"}:
        raise HTTPException(400, "Invalid filename direction filter")
    if containerCount not in {"all", "1", "2", "unlabeled"}:
        raise HTTPException(400, "Invalid container count filter")
    index = dataset_explorer_index()
    query = search.casefold().strip()
    entries = index["entries"]
    if query or nameDirection != "all" or annotation != "all" or containerCount != "all":
        matched = [
            entry for entry in entries
            if (not query or query in entry[2])
            and (nameDirection == "all" or nameDirection in entry[2])
            and (annotation == "all" or entry[3] == annotation)
            and (
                containerCount == "all"
                or (containerCount == "1" and entry[7] == 1)
                or (containerCount == "2" and entry[7] == 2)
                or (containerCount == "unlabeled" and entry[7] is None)
            )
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
            "containerCount": entry[7],
        }
        for entry in matched[start:start + page_size]
    ]
    return {"page": page, "pageSize": page_size, "total": total, "stats": index["stats"], "countStats": index["countStats"], "items": items}


class ModelExplorerAddRequest(BaseModel):
    relativePath: str
    name: str
    modelType: str = Field(pattern=r"^(Container Detection|Casting Hole Detection)$")
    architecture: str = ""


class ModelExplorerSelectRequest(BaseModel):
    modelId: str


@app.get("/api/model-explorer")
def get_model_explorer():
    return model_explorer_snapshot()


@app.post("/api/model-explorer/models")
def add_model_explorer_entry(request: ModelExplorerAddRequest):
    if OBSERVABILITY_ONLY:
        raise HTTPException(403, "This observability instance is read-only.")
    rel = request.relativePath.strip().lstrip("/")
    if not rel or not rel.lower().endswith(".pt"):
        raise HTTPException(400, "Select a valid .pt checkpoint file")
    candidate = (RUNS_DIR / rel).resolve()
    if not candidate.is_relative_to(RUNS_DIR) or not candidate.is_file():
        raise HTTPException(404, "Selected .pt model file does not exist in server model directories")
    display_name = request.name.strip()
    if not display_name:
        raise HTTPException(400, "Provide a display name for the model")

    with _model_explorer_lock:
        state = load_model_explorer_registry(seed_if_missing=True)
        norm_rel = candidate.relative_to(RUNS_DIR).as_posix()
        if any(str(m.get("relativePath", "")).strip() == norm_rel for m in state["models"]):
            raise HTTPException(409, "This .pt file is already registered in Model Explorer")
        discovered = {item["relativePath"]: item for item in discover_available_pt_files()}
        disc_info = discovered.get(norm_rel) or {}
        arch = request.architecture.strip() or str(disc_info.get("suggestedArchitecture") or "").strip()
        if not arch:
            raise HTTPException(400, "Specify the model architecture (could not be determined automatically)")
        is_casting = request.modelType == "Casting Hole Detection"
        dataset_source = "casting_holes" if is_casting else "container_detector"
        new_entry = {
            "id": uuid.uuid4().hex,
            "name": display_name,
            "modelType": request.modelType,
            "architecture": arch,
            "relativePath": norm_rel,
            "imageSize": disc_info.get("imageSize") or training_config.task_defaults(dataset_source)["defaultImageSize"],
            "addedAt": utc_now(),
            "datasetSource": dataset_source,
        }
        state["models"].insert(0, new_entry)
        state["removedPaths"] = [p for p in (state.get("removedPaths") or []) if p != norm_rel]
        if is_casting and not state.get("activeCastingModelId"):
            state["activeCastingModelId"] = new_entry["id"]
        elif not is_casting and not state.get("activeDetectionModelId"):
            state["activeDetectionModelId"] = new_entry["id"]
        save_model_explorer_registry(state)

    snapshot = model_explorer_snapshot()
    created = next((m for m in snapshot["models"] if m["id"] == new_entry["id"]), new_entry)
    return {"model": created, **snapshot}


@app.post("/api/model-explorer/select")
def select_model_explorer_entry(request: ModelExplorerSelectRequest):
    if OBSERVABILITY_ONLY:
        raise HTTPException(403, "This observability instance is read-only.")
    model_id = request.modelId.strip()
    with _model_explorer_lock:
        state = load_model_explorer_registry(seed_if_missing=True)
        entry = next((m for m in state["models"] if m.get("id") == model_id), None)
        if not entry:
            raise HTTPException(404, "Registered model not found")
        rel = str(entry.get("relativePath", "")).strip()
        candidate = (RUNS_DIR / rel).resolve() if rel else Path("/nonexistent")
        if not candidate.is_relative_to(RUNS_DIR) or not candidate.is_file():
            raise HTTPException(409, "Cannot activate a model whose .pt file is missing on disk")
        if entry.get("modelType") == "Casting Hole Detection" or entry.get("datasetSource") == "casting_holes":
            state["activeCastingModelId"] = model_id
        else:
            state["activeDetectionModelId"] = model_id
        save_model_explorer_registry(state)
    return model_explorer_snapshot()


@app.delete("/api/model-explorer/models/{model_id}")
def remove_model_explorer_entry(model_id: str):
    if OBSERVABILITY_ONLY:
        raise HTTPException(403, "This observability instance is read-only.")
    with _model_explorer_lock:
        state = load_model_explorer_registry(seed_if_missing=True)
        entry = next((m for m in state["models"] if m.get("id") == model_id), None)
        if not entry:
            raise HTTPException(404, "Registered model not found")
        if model_id in {state.get("activeDetectionModelId"), state.get("activeCastingModelId")}:
            raise HTTPException(409, "This model is currently active. Select another model of the same type before removing it.")
        removed_rel = str(entry.get("relativePath", "")).strip()
        removed_paths = [str(p).strip() for p in (state.get("removedPaths") or []) if str(p).strip()]
        if removed_rel and removed_rel not in removed_paths:
            removed_paths.append(removed_rel)
        state["removedPaths"] = removed_paths
        state["models"] = [m for m in state["models"] if m.get("id") != model_id]
        save_model_explorer_registry(state)
    return model_explorer_snapshot()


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
    base_models = checkpoint_models()
    explorer_state = load_model_explorer_registry(seed_if_missing=False)
    active_det_id = explorer_state.get("activeDetectionModelId")
    active_cast_id = explorer_state.get("activeCastingModelId")
    seen_paths = {str(Path(m["path"]).resolve()) for m in base_models if m.get("path")}
    for entry in explorer_state.get("models") or []:
        rel = str(entry.get("relativePath", "")).strip()
        candidate = (RUNS_DIR / rel).resolve() if rel else Path("/nonexistent")
        if not candidate.is_relative_to(RUNS_DIR) or not candidate.is_file():
            continue
        is_casting = entry.get("modelType") == "Casting Hole Detection" or entry.get("datasetSource") == "casting_holes"
        is_active = entry["id"] == (active_cast_id if is_casting else active_det_id)
        resolved_str = str(candidate)
        if resolved_str in seen_paths:
            for bm in base_models:
                if str(Path(bm["path"]).resolve()) == resolved_str:
                    bm["explorerId"] = entry["id"]
                    bm["active"] = is_active
            continue
        seen_paths.add(resolved_str)
        base_models.append({
            "id": entry["id"],
            "explorerId": entry["id"],
            "datasetSource": "casting_holes" if is_casting else "container_detector",
            "name": entry["name"],
            "path": resolved_str,
            "createdAt": entry.get("addedAt"),
            "active": is_active,
        })
    return {
        "models": base_models,
        "checkpoints": list_checkpoints(),
        "trainingRuns": detector_runs,
        "activeDetectionModelId": active_det_id,
        "activeCastingModelId": active_cast_id,
    }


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


@app.get("/api/inference/status")
def inference_status():
    models = list_onnx_models()
    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401
        import onnxruntime as ort  # noqa: F401
        from sliding_inference_final import decode  # noqa: F401
        runtime_available = True
        runtime_label = "ONNX Runtime GPU" if (os.getenv("INFERENCE_DEVICE", "auto").strip().lower() != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers()) else "ONNX Runtime CPU"
    except ImportError:
        runtime_available = False
        runtime_label = "ONNX Runtime CPU"
    return {
        "available": bool(models) and runtime_available,
        "model": models[0]["name"] if models else None,
        "defaultModelId": models[0]["id"] if models else None,
        "models": [{k: v for k, v in m.items() if k != "path"} for m in models],
        "runtime": runtime_label,
    }


def predict_container_count(container_boxes: list[dict[str, Any]],
                            casting_holes: dict[str, Any] | None = None) -> dict[str, Any]:
    if not container_boxes:
        return {
            "predictedCount": 0,
            "label": "No container",
            "confidence": 0.0,
            "probabilities": {"1_container": 0.0, "2_containers": 0.0},
            "castingHolesDetected": False,
            "castingHoleCount": 0,
            "basis": "No container detected in the image.",
        }

    hole_boxes = (casting_holes or {}).get("boxes") or []
    hole_count = len(hole_boxes)
    if hole_count >= 2:
        max_conf = max(float(h.get("confidence", 0.5)) for h in hole_boxes)
        p_two = min(0.98, round(0.78 + 0.20 * max_conf, 4))
        p_one = round(1.0 - p_two, 4)
        return {
            "predictedCount": 2,
            "label": "2 containers",
            "confidence": p_two,
            "probabilities": {"1_container": p_one, "2_containers": p_two},
            "castingHolesDetected": True,
            "castingHoleCount": hole_count,
            "basis": f"{hole_count} casting-hole boxes detected (max {max_conf * 100:.0f}% conf) — higher chance of 2 containers.",
        }

    if len(container_boxes) >= 2:
        mean_conf = sum(float(b.get("confidence", 0.5)) for b in container_boxes) / len(container_boxes)
        p_two = min(0.96, round(max(0.75, mean_conf), 4))
        p_one = round(1.0 - p_two, 4)
        return {
            "predictedCount": 2,
            "label": "2 containers",
            "confidence": p_two,
            "probabilities": {"1_container": p_one, "2_containers": p_two},
            "castingHolesDetected": hole_count > 0,
            "castingHoleCount": hole_count,
            "basis": f"{len(container_boxes)} container bounding boxes detected.",
        }

    cont_conf = float(container_boxes[0].get("confidence", 0.8))
    p_one = min(0.98, round(max(0.70 if hole_count == 1 else (0.80 if casting_holes is not None else 0.72), cont_conf), 4))
    p_two = round(1.0 - p_one, 4)
    basis = (
        "Only 1 casting-hole box detected (2 required for 2 containers) — predicted 1 container."
        if hole_count == 1
        else (
            "No casting holes detected — predicted 1 container."
            if casting_holes is not None
            else "1 container detected (enable casting-hole detector to check for 2 containers)."
        )
    )
    return {
        "predictedCount": 1,
        "label": "1 container",
        "confidence": p_one,
        "probabilities": {"1_container": p_one, "2_containers": p_two},
        "castingHolesDetected": hole_count > 0,
        "castingHoleCount": hole_count,
        "basis": basis,
    }


@app.post("/api/inference")
async def run_onnx_inference(file: UploadFile = File(...), modelId: str | None = None,
                             castingModelId: str | None = None, confidence: float = 0.25,
                             max_det: int = 10, cropPadding: float = 0.04,
                             imageSize: int | None = None, castingImageSize: int | None = None):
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
    if imageSize is not None and not 320 <= imageSize <= 1280:
        raise HTTPException(400, "imageSize must be between 320 and 1280")
    if castingImageSize is not None and not 320 <= castingImageSize <= 1280:
        raise HTTPException(400, "castingImageSize must be between 320 and 1280")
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
    dataset_source = str(descriptor.get("datasetSource") or "container_detector")
    container_imgsz = resolve_stage_image_size(
        dataset_source,
        override_size=imageSize,
        model_image_size=descriptor.get("imageSize"),
        dynamic=bool(descriptor.get("dynamic")),
    )
    casting_session, casting_descriptor, casting_imgsz = None, None, None
    if castingModelId:
        _, casting_session, casting_descriptor = load_inference_session(castingModelId)
        casting_imgsz = resolve_stage_image_size(
            "casting_holes",
            override_size=castingImageSize,
            model_image_size=casting_descriptor.get("imageSize"),
            dynamic=bool(casting_descriptor.get("dynamic")),
        )

    inference_started = time.perf_counter()
    try:
        import cv2

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        height, width = bgr.shape[:2]
        class_name = "casting_hole" if dataset_source == "casting_holes" else "container"
        boxes = run_onnx_on_bgr(
            bgr, session, descriptor, confidence, max_det,
            class_name=class_name, target_size=container_imgsz,
        )

        casting_payload = None
        if casting_session is not None and casting_descriptor is not None:
            # Crop containers from the original-resolution BGR image, never from the resized 640px input.
            casting_boxes: list[dict[str, Any]] = []
            for index, box in enumerate(boxes):
                crop_rect = crop_container_region(width, height, box, cropPadding)
                if crop_rect is None:
                    continue
                cx1, cy1, cx2, cy2 = crop_rect
                found = run_onnx_on_bgr(
                    bgr[cy1:cy2, cx1:cx2],
                    casting_session,
                    casting_descriptor,
                    confidence,
                    max_det,
                    offset=(cx1, cy1),
                    class_name="casting_hole",
                    target_size=casting_imgsz,
                )
                for hole in found:
                    hole["containerIndex"] = index + 1
                casting_boxes.extend(found)
            casting_payload = {
                "boxes": casting_boxes,
                "count": len(casting_boxes),
                "model": casting_descriptor["name"],
                "modelId": casting_descriptor["id"],
                "imageSize": casting_imgsz,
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
        "imageSize": container_imgsz,
        "runtime": "ONNX Runtime GPU" if "CUDAExecutionProvider" in session.get_providers() else "ONNX Runtime CPU",
        "inferenceElapsedMs": round(runtime_ms, 1),
        "totalElapsedMs": round((time.perf_counter() - started) * 1000, 1),
    }
    if casting_payload is not None:
        response["castingHoles"] = casting_payload
    response["containerCountPrediction"] = predict_container_count(boxes, response.get("castingHoles"))
    return response


@app.post("/api/training")
def start_training(request: TrainRequest):
    if OBSERVABILITY_ONLY:
        raise HTTPException(403, "This observability instance is read-only.")
    if request.initMode == "base" and request.checkpointId:
        raise HTTPException(400, "Select Fine-tune or Resume to use a checkpoint")
    fields_set = getattr(request, "_explicit_fields", getattr(request, "model_fields_set", set()))
    if request.initMode in {"finetune", "resume"}:
        if not request.checkpointId:
            raise HTTPException(400, "Choose a saved or uploaded .pt checkpoint first")
        _, checkpoint = resolve_checkpoint(request.checkpointId)
        if request.initMode == "resume" and not checkpoint.get("resumeAllowed"):
            raise HTTPException(400, "This checkpoint cannot resume training. Choose Fine-tune to start a new run from its weights.")
        if request.initMode == "resume" and checkpoint.get("jobId"):
            parent_job = read_job(str(checkpoint["jobId"]))
            parent_source = training_config.normalize_dataset_source(
                parent_job.get("datasetSource") or (parent_job.get("request") or {}).get("datasetSource")
            )
            if parent_source != request.datasetSource:
                raise HTTPException(400, f"Cannot resume a {parent_source} run under {request.datasetSource}.")
            if "imageSize" not in fields_set:
                request.imageSize = training_config.resolve_training_image_size(parent_job, parent_source)
            if "batch" not in fields_set and parent_job.get("batch"):
                request.batch = int(parent_job["batch"])
            if "baseModel" not in fields_set and parent_job.get("baseModel"):
                request.baseModel = str(parent_job["baseModel"])
    task_meta = training_config.task_defaults(request.datasetSource)
    job_id = uuid.uuid4().hex
    request_data = request.model_dump() if hasattr(request, "model_dump") else request.dict()
    job = {"id": job_id, "modelType": "yolo", "taskType": task_meta["taskType"],
           "classNames": task_meta["classNames"], "status": "queued", "createdAt": utc_now(),
           "updatedAt": utc_now(), "epoch": 0, "totalEpochs": request.epochs,
           "epochs": request.epochs, "imageSize": request.imageSize, "batch": request.batch,
           "baseModel": request.baseModel, "initMode": request.initMode,
           "datasetSource": request.datasetSource,
           "checkpointId": request.checkpointId, "request": request_data,
           "message": f"Training queued ({task_meta['label']}, {request.imageSize}px, batch {request.batch})."}
    try:
        job_queue.create_job(RUNS_DIR, "yolo", job)
    except FileExistsError as error:
        raise HTTPException(409, "Generated job ID already exists; retry submission.") from error
    return job


class ExportRequest(BaseModel):
    imageSize: int | None = Field(default=None, ge=320, le=1280)
    dynamic: bool = False
    opset: int = Field(default=17, ge=12, le=23)


def export_worker(export_id: str, request: ExportRequest) -> None:
    global _active_export
    path = export_job_path(export_id)
    job = json.loads(path.read_text(encoding="utf-8"))
    resolved_imgsz = int(request.imageSize or job.get("imageSize") or 640)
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
        job.update(message=f"Exporting ONNX at {resolved_imgsz}px ({'dynamic' if request.dynamic else 'fixed'}), opset {request.opset}.", updatedAt=utc_now())
        save_export(job)
        output = model.export(format="onnx", imgsz=resolved_imgsz, dynamic=request.dynamic, opset=request.opset, simplify=False, device="cpu")
        exported = Path(output).resolve()
        if not exported.is_file() or exported.stat().st_size == 0:
            raise RuntimeError("Exporter did not produce a nonempty ONNX file")
        onnx_model = onnx.load(str(exported))
        onnx.checker.check_model(onnx_model)
        input_shape: list[Any] = []
        if onnx_model.graph.input:
            dims = onnx_model.graph.input[0].type.tensor_type.shape.dim
            input_shape = [d.dim_param or int(d.dim_value) for d in dims]
        final_path = output_dir / "model.onnx"
        if exported != final_path:
            shutil.move(str(exported), final_path)
        job.update(status="completed", message="ONNX graph exported and validated.", updatedAt=utc_now(), filename=final_path.name, size=final_path.stat().st_size, imageSize=resolved_imgsz, inputShape=input_shape)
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
    trained_image_size = training_config.task_defaults(dataset_source)["defaultImageSize"]
    if descriptor.get("jobId"):
        try:
            source_job = read_job(descriptor["jobId"])
            dataset_source = training_config.normalize_dataset_source(
                source_job.get("datasetSource")
                or (source_job.get("request") or {}).get("datasetSource")
                or dataset_source
            )
            trained_image_size = training_config.resolve_training_image_size(source_job, dataset_source)
            base_label = Path(str(source_job.get("baseModel", "yolo"))).stem.upper()
            checkpoint_name = f"{base_label} {descriptor.get('kind', 'best')}.pt · {descriptor['jobId'][:8]}"
        except HTTPException:
            pass
    resolved_image_size = int(request.imageSize or trained_image_size)
    if request.imageSize is None:
        request = request.model_copy(update={"imageSize": resolved_image_size}) if hasattr(request, "model_copy") else ExportRequest(imageSize=resolved_image_size, dynamic=request.dynamic, opset=request.opset)
    try:
        import onnx  # noqa: F401
    except ImportError as error:
        raise HTTPException(503, "ONNX export support is not installed. Rebuild ai-vision and try again.") from error
    with _export_lock:
        if _active_export:
            raise HTTPException(409, "An ONNX export is already running")
        export_id = uuid.uuid4().hex
        job = {"id": export_id, "checkpointId": checkpoint_id, "checkpointName": checkpoint_name,
               "datasetSource": dataset_source, "status": "queued", "createdAt": utc_now(),
               "updatedAt": utc_now(), "imageSize": resolved_image_size,
               "trainedImageSize": trained_image_size, "dynamic": request.dynamic,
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


class CompareRunRequest(BaseModel):
    modelIds: list[str] = Field(..., min_length=2)
    datasetId: str = Field(..., min_length=1)
    confidence: float = Field(default=0.25, ge=0.01, le=0.95)
    maxImages: int | None = Field(default=100, ge=1, le=20000)


def _compare_models() -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    for item in list_onnx_models():
        arch = ""
        cp_id = str(item.get("checkpointId") or "")
        match = re.fullmatch(r"([a-f0-9]{32})-(best|last)", cp_id)
        if match:
            try:
                job = read_job(match.group(1))
                arch = format_architecture_label(job.get("baseModel"), "YOLO")
            except HTTPException:
                pass
        if not arch:
            arch = format_architecture_label(item.get("filename"), "YOLO ONNX")
            if arch.lower() in {"model", "best"}:
                arch = "YOLO ONNX"
        models.append({
            **item,
            "architecture": arch,
            "inputResolution": int(item.get("imageSize") or 640),
        })
    return models


def _catalog_split_map() -> dict[str, str]:
    db_path = dataset_catalog_path()
    if not db_path.is_file():
        return {}
    try:
        with open_dataset_catalog(read_only=True) as db:
            rows = db.execute(
                """SELECT s.source_path, a.split
                   FROM image_sources s
                   JOIN split_assignments a ON a.group_key = s.group_key
                   WHERE s.active = 1"""
            ).fetchall()
    except sqlite3.Error:
        return {}
    mapping: dict[str, str] = {}
    root_prefix = str(DATASET_ROOT).rstrip("/") + "/"
    for source_path, split in rows:
        rel = str(source_path)
        if rel.startswith(root_prefix):
            rel = rel[len(root_prefix):]
        mapping[rel] = str(split)
    return mapping


def _build_compare_dataset_entries(dataset_id: str) -> tuple[str, list[dict[str, Any]]]:
    index = dataset_explorer_index()
    split_map = _catalog_split_map() if dataset_id in {"container_test_split", "container_val_split"} else {}
    target_split = "test" if dataset_id == "container_test_split" else "validation" if dataset_id == "container_val_split" else None

    if dataset_id not in {"container_test_split", "container_val_split", "container_all"}:
        raise HTTPException(404, "Selected test dataset not found")

    items: list[dict[str, Any]] = []
    for relative, _name, _fold, status, _count, boxes, _error, _cc in index["entries"]:
        if status == "invalid":
            continue
        if target_split is not None and split_map.get(relative) != target_split:
            continue
        file_path = safe_dataset_path(relative)
        if not file_path.is_file():
            continue
        items.append({
            "path": relative,
            "filePath": str(file_path),
            "gtBoxes": list(boxes),
        })

    label_map = {
        "container_test_split": "Container Detection · Test Split",
        "container_val_split": "Container Detection · Validation Split",
        "container_all": "Container Detection · All Images",
    }
    return label_map[dataset_id], items


@app.get("/api/compare/options")
def compare_options():
    index = dataset_explorer_index()
    split_map = _catalog_split_map()
    split_counts = {"test": {"total": 0, "annotated": 0, "negative": 0}, "validation": {"total": 0, "annotated": 0, "negative": 0}}
    all_counts = {"total": 0, "annotated": 0, "negative": 0}
    for relative, _name, _fold, status, count, _boxes, _error, _cc in index["entries"]:
        if status == "invalid":
            continue
        bucket = "annotated" if count > 0 else "negative"
        all_counts["total"] += 1
        all_counts[bucket] += 1
        split = split_map.get(relative)
        if split in split_counts:
            split_counts[split]["total"] += 1
            split_counts[split][bucket] += 1

    datasets: list[dict[str, Any]] = []
    if split_counts["test"]["total"] > 0:
        datasets.append({"id": "container_test_split", "name": "Container Detection · Test Split", **split_counts["test"]})
    if split_counts["validation"]["total"] > 0:
        datasets.append({"id": "container_val_split", "name": "Container Detection · Validation Split", **split_counts["validation"]})
    datasets.append({"id": "container_all", "name": "Container Detection · All Images", **all_counts})
    return {"models": _compare_models(), "datasets": datasets}


def _strip_compare_run_detail(run: dict[str, Any]) -> dict[str, Any]:
    results = run.get("results") or []
    image_paths = run.get("imagePaths") or []
    summary_results = [{"model": r["model"], "metrics": r["metrics"]} for r in results]
    images_meta: list[dict[str, Any]] = []
    gt_by_image = results[0].get("gtByImage", {}) if results else {}
    for path in image_paths:
        gt_boxes = gt_by_image.get(path) or []
        per_model = {}
        has_error = False
        for r in results:
            entry = (r.get("perImage") or {}).get(path) or {"tp": 0, "fp": 0, "fn": len(gt_boxes)}
            per_model[r["model"]["id"]] = {"tp": entry["tp"], "fp": entry["fp"], "fn": entry["fn"]}
            if entry["fp"] > 0 or entry["fn"] > 0:
                has_error = True
        images_meta.append({
            "path": path,
            "gtCount": len(gt_boxes),
            "isNegative": len(gt_boxes) == 0,
            "hasError": has_error,
            "models": per_model,
        })
    return {
        "id": run.get("id"),
        "status": run.get("status"),
        "datasetId": run.get("datasetId"),
        "datasetName": run.get("datasetName"),
        "confidence": run.get("confidence"),
        "imageCount": run.get("imageCount"),
        "annotatedCount": run.get("annotatedCount"),
        "negativeCount": run.get("negativeCount"),
        "createdAt": run.get("createdAt"),
        "finishedAt": run.get("finishedAt"),
        "progress": run.get("progress"),
        "error": run.get("error"),
        "results": summary_results,
        "images": images_meta,
    }


def _run_compare_worker(
    run_id: str,
    model_descriptors: list[dict[str, Any]],
    dataset_id: str,
    dataset_name: str,
    image_items: list[dict[str, Any]],
    confidence: float,
    cancel_event: threading.Event,
) -> None:
    total_models = len(model_descriptors)
    total_images = len(image_items)
    run_payload: dict[str, Any] = {
        "id": run_id,
        "status": "running",
        "datasetId": dataset_id,
        "datasetName": dataset_name,
        "confidence": confidence,
        "imageCount": total_images,
        "annotatedCount": sum(1 for x in image_items if x["gtBoxes"]),
        "negativeCount": sum(1 for x in image_items if not x["gtBoxes"]),
        "imagePaths": [x["path"] for x in image_items],
        "createdAt": utc_now(),
        "finishedAt": None,
        "progress": {
            "completedModels": 0,
            "totalModels": total_models,
            "currentModel": model_descriptors[0]["name"] if model_descriptors else None,
            "currentImage": 0,
            "totalImages": total_images,
            "percent": 0,
        },
        "results": [],
        "error": None,
    }
    with _compare_lock:
        _compare_jobs[run_id] = {"payload": run_payload, "cancel": cancel_event}

    try:
        results: list[dict[str, Any]] = []
        for idx, descriptor in enumerate(model_descriptors):
            if cancel_event.is_set():
                raise onnx_comparison.BenchmarkCancelled("Comparison cancelled")
            _, session, loaded_desc = load_inference_session(descriptor["id"])
            merged_desc = {**loaded_desc, "architecture": descriptor.get("architecture")}

            def on_progress(done_img: int, tot_img: int, m_idx: int = idx, m_name: str = descriptor["name"]) -> None:
                overall = ((m_idx + (done_img / max(1, tot_img))) / max(1, total_models)) * 100.0
                with _compare_lock:
                    run_payload["progress"] = {
                        "completedModels": m_idx,
                        "totalModels": total_models,
                        "currentModel": m_name,
                        "currentImage": done_img,
                        "totalImages": tot_img,
                        "percent": round(overall, 1),
                    }

            on_progress(0, total_images)
            result = onnx_comparison.benchmark_onnx_model(
                image_items,
                session,
                merged_desc,
                conf_threshold=confidence,
                cancel_event=cancel_event,
                progress_callback=on_progress,
            )
            results.append(result)
            with _compare_lock:
                run_payload["results"] = list(results)
                run_payload["progress"]["completedModels"] = idx + 1

        with _compare_lock:
            run_payload["status"] = "completed"
            run_payload["finishedAt"] = utc_now()
            run_payload["progress"]["percent"] = 100.0
            run_payload["progress"]["currentModel"] = None
            onnx_comparison.save_comparison_run(RUNS_DIR, run_payload)
    except onnx_comparison.BenchmarkCancelled as exc:
        with _compare_lock:
            run_payload["status"] = "cancelled"
            run_payload["finishedAt"] = utc_now()
            run_payload["error"] = str(exc)
            onnx_comparison.save_comparison_run(RUNS_DIR, run_payload)
    except Exception as exc:
        with _compare_lock:
            run_payload["status"] = "failed"
            run_payload["finishedAt"] = utc_now()
            run_payload["error"] = str(exc)[:300]
            onnx_comparison.save_comparison_run(RUNS_DIR, run_payload)


@app.post("/api/compare/runs")
def start_compare_run(request: CompareRunRequest):
    if OBSERVABILITY_ONLY:
        raise HTTPException(403, "Read-only instance cannot start comparison runs")
    unique_ids = list(dict.fromkeys(request.modelIds))
    if len(unique_ids) < 2:
        raise HTTPException(400, "Select at least 2 distinct ONNX models to compare")

    available = {m["id"]: m for m in _compare_models()}
    selected_models: list[dict[str, Any]] = []
    for mid in unique_ids:
        if mid not in available:
            raise HTTPException(404, f"Selected ONNX model not found: {mid}")
        selected_models.append(available[mid])

    dataset_name, items = _build_compare_dataset_entries(request.datasetId)
    if not items:
        raise HTTPException(400, "Selected test dataset contains no valid images")

    if request.maxImages is not None and len(items) > request.maxImages:
        items = random.Random(42).sample(items, request.maxImages)
        items.sort(key=lambda item: item["path"])

    run_id = uuid.uuid4().hex
    cancel_event = threading.Event()
    thread = threading.Thread(
        target=_run_compare_worker,
        args=(run_id, selected_models, request.datasetId, dataset_name, items, request.confidence, cancel_event),
        daemon=True,
    )
    thread.start()
    return {"id": run_id, "status": "running", "imageCount": len(items), "modelCount": len(selected_models)}


@app.get("/api/compare/runs")
def list_compare_runs():
    saved = {row["id"]: row for row in onnx_comparison.list_comparison_runs(RUNS_DIR)}
    with _compare_lock:
        for run_id, job in _compare_jobs.items():
            payload = job["payload"]
            if payload.get("status") == "running" or run_id not in saved:
                saved[run_id] = {
                    "id": payload["id"],
                    "status": payload["status"],
                    "datasetId": payload["datasetId"],
                    "datasetName": payload["datasetName"],
                    "confidence": payload["confidence"],
                    "imageCount": payload["imageCount"],
                    "annotatedCount": payload["annotatedCount"],
                    "negativeCount": payload["negativeCount"],
                    "createdAt": payload["createdAt"],
                    "finishedAt": payload.get("finishedAt"),
                    "models": [r.get("model") for r in (payload.get("results") or [])],
                    "progress": payload.get("progress"),
                    "error": payload.get("error"),
                }
    ordered = sorted(saved.values(), key=lambda r: r.get("createdAt") or "", reverse=True)
    return {"runs": ordered}


@app.get("/api/compare/runs/{run_id}")
def get_compare_run(run_id: str):
    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise HTTPException(400, "Invalid comparison run ID")
    with _compare_lock:
        job = _compare_jobs.get(run_id)
        if job is not None:
            return _strip_compare_run_detail(job["payload"])
    loaded = onnx_comparison.load_comparison_run(RUNS_DIR, run_id)
    if loaded is None:
        raise HTTPException(404, "Comparison run not found")
    return _strip_compare_run_detail(loaded)


@app.get("/api/compare/runs/{run_id}/image")
def get_compare_run_image(run_id: str, path: str):
    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise HTTPException(400, "Invalid comparison run ID")
    run: dict[str, Any] | None = None
    with _compare_lock:
        job = _compare_jobs.get(run_id)
        if job is not None:
            run = job["payload"]
    if run is None:
        run = onnx_comparison.load_comparison_run(RUNS_DIR, run_id)
    if run is None:
        raise HTTPException(404, "Comparison run not found")
    results = run.get("results") or []
    if not results:
        raise HTTPException(404, "No model results available for this run")
    gt_boxes = (results[0].get("gtByImage") or {}).get(path)
    if gt_boxes is None:
        raise HTTPException(404, "Image not found in comparison run")
    models_data = {
        r["model"]["id"]: (r.get("perImage") or {}).get(path) or {"predictions": [], "missedGtIndices": list(range(len(gt_boxes))), "tp": 0, "fp": 0, "fn": len(gt_boxes)}
        for r in results
    }
    return {"path": path, "gtBoxes": gt_boxes, "models": models_data}


@app.post("/api/compare/runs/{run_id}/cancel")
def cancel_compare_run(run_id: str):
    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise HTTPException(400, "Invalid comparison run ID")
    with _compare_lock:
        job = _compare_jobs.get(run_id)
        if job is None:
            raise HTTPException(404, "Active comparison run not found")
        job["cancel"].set()
    return {"id": run_id, "cancelling": True}


@app.delete("/api/compare/runs/{run_id}")
def delete_compare_run(run_id: str):
    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise HTTPException(400, "Invalid comparison run ID")
    with _compare_lock:
        job = _compare_jobs.get(run_id)
        if job is not None and job["payload"].get("status") == "running":
            raise HTTPException(409, "Cannot delete a running comparison")
        _compare_jobs.pop(run_id, None)
    target = onnx_comparison.comparison_file(RUNS_DIR, run_id)
    if target.is_file():
        target.unlink()
    return {"deleted": True, "id": run_id}


@app.get("/labeler")
def labeler_redirect():
    return RedirectResponse(url="/labeler/", status_code=307)


@app.api_route("/labeler/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
async def proxy_labeler(request: Request, path: str = ""):
    target_url = f"{LABELER_UPSTREAM}/{path}"
    if request.url.query:
        target_url = f"{target_url}?{request.url.query}"

    is_labeler_ui = path == "" or path.startswith("static/")
    skip_req_headers = _HOP_BY_HOP_HEADERS | {"host", "content-length"}
    if is_labeler_ui:
        skip_req_headers = skip_req_headers | {"if-none-match", "if-modified-since"}

    forward_headers = {
        key: value
        for key, value in request.headers.items()
        if key.lower() not in skip_req_headers
    }
    body = await request.body()

    try:
        upstream_response = await run_in_threadpool(
            lambda: requests.request(
                method=request.method,
                url=target_url,
                headers=forward_headers,
                data=body if body else None,
                allow_redirects=False,
                stream=True,
                timeout=(10, 1800),
            )
        )
    except requests.RequestException as error:
        raise HTTPException(502, "Labeler service is unavailable") from error

    skip_resp_headers = _HOP_BY_HOP_HEADERS | {"content-encoding", "content-length"}
    if is_labeler_ui:
        skip_resp_headers = skip_resp_headers | {"etag", "last-modified", "cache-control"}

    response_headers = {
        key: value
        for key, value in upstream_response.headers.items()
        if key.lower() not in skip_resp_headers
    }
    if is_labeler_ui:
        response_headers["cache-control"] = "no-store, no-cache, must-revalidate"
    media_type = upstream_response.headers.get("content-type")

    if request.method == "HEAD" or upstream_response.status_code == 304:
        upstream_response.close()
        return Response(status_code=upstream_response.status_code, headers=response_headers, media_type=media_type)

    def stream_upstream():
        try:
            for chunk in upstream_response.iter_content(chunk_size=65536):
                if chunk:
                    yield chunk
        finally:
            upstream_response.close()

    return StreamingResponse(
        stream_upstream(),
        status_code=upstream_response.status_code,
        headers=response_headers,
        media_type=media_type,
    )


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html", headers={"Cache-Control": "no-store, no-cache, must-revalidate"})


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
