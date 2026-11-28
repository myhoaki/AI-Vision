import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app import main, training_config


def test_task_defaults_are_independent():
    req_container = main.TrainRequest(datasetSource="container_detector")
    req_casting = main.TrainRequest(datasetSource="casting_holes")

    assert req_container.imageSize == 640
    assert req_container.batch == 4
    assert req_casting.imageSize == 1280
    assert req_casting.batch == 2

    defaults = main.training_defaults()["tasks"]
    assert defaults["container_detector"]["defaultImageSize"] == 640
    assert defaults["casting_holes"]["defaultImageSize"] == 1280


def test_start_training_persists_task_metadata_and_custom_sizes(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(main, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(main, "OBSERVABILITY_ONLY", False)

    container_job = main.start_training(main.TrainRequest(datasetSource="container_detector", epochs=12))
    casting_job = main.start_training(main.TrainRequest(datasetSource="casting_holes", epochs=25, imageSize=960, batch=1))

    assert container_job["taskType"] == "container_detector"
    assert container_job["classNames"] == ["container"]
    assert container_job["imageSize"] == 640
    assert container_job["batch"] == 4

    assert casting_job["taskType"] == "casting_holes"
    assert casting_job["classNames"] == ["casting_hole"]
    assert casting_job["imageSize"] == 960
    assert casting_job["batch"] == 1


def test_resume_inherits_parent_config_and_rejects_cross_task(tmp_path: Path, monkeypatch):
    runs = tmp_path / "runs"
    monkeypatch.setattr(main, "RUNS_DIR", runs)
    monkeypatch.setattr(main, "OBSERVABILITY_ONLY", False)

    parent_id = "a" * 32
    parent_dir = runs / "jobs" / parent_id
    weights_dir = parent_dir / "results" / "container" / "weights"
    weights_dir.mkdir(parents=True)
    (weights_dir / "last.pt").write_bytes(b"pt")
    (parent_dir / "job.json").write_text(
        json.dumps(
            {
                "id": parent_id,
                "status": "interrupted",
                "datasetSource": "casting_holes",
                "taskType": "casting_holes",
                "imageSize": 1280,
                "batch": 2,
                "baseModel": "yolo26s.pt",
            }
        ),
        encoding="utf-8",
    )

    resumed = main.start_training(
        main.TrainRequest(
            datasetSource="casting_holes",
            initMode="resume",
            checkpointId=f"{parent_id}-last",
            epochs=40,
        )
    )
    assert resumed["imageSize"] == 1280
    assert resumed["batch"] == 2
    assert resumed["baseModel"] == "yolo26s.pt"

    with pytest.raises(HTTPException) as exc:
        main.start_training(
            main.TrainRequest(
                datasetSource="container_detector",
                initMode="resume",
                checkpointId=f"{parent_id}-last",
                epochs=40,
            )
        )
    assert exc.value.status_code == 400


def test_legacy_checkpoint_image_size_fallback():
    legacy_casting = {"datasetSource": "casting_holes"}
    legacy_container = {"datasetSource": "container_detector"}
    legacy_explicit = {"datasetSource": "container_detector", "config": {"imgsz": 960}}

    assert training_config.resolve_training_image_size(legacy_casting) == 1280
    assert training_config.resolve_training_image_size(legacy_container) == 640
    assert training_config.resolve_training_image_size(legacy_explicit) == 960


def test_oom_error_formatting_suggests_reducing_batch():
    msg = training_config.format_training_error(RuntimeError("CUDA out of memory"), image_size=1280, batch=4)
    assert "1280px" in msg
    assert "batch=4" in msg
    assert "to 2" in msg


def test_onnx_export_preserves_model_specific_image_size(tmp_path: Path, monkeypatch):
    runs = tmp_path / "runs"
    monkeypatch.setattr(main, "RUNS_DIR", runs)
    monkeypatch.setattr(main, "OBSERVABILITY_ONLY", False)
    monkeypatch.setattr(main.threading, "Thread", lambda *args, **kwargs: SimpleNamespace(start=lambda: None))

    job_id = "c" * 32
    weights_dir = runs / "jobs" / job_id / "results" / "container" / "weights"
    weights_dir.mkdir(parents=True)
    (weights_dir / "best.pt").write_bytes(b"pt")
    (runs / "jobs" / job_id / "job.json").write_text(
        json.dumps(
            {
                "id": job_id,
                "status": "completed",
                "datasetSource": "casting_holes",
                "imageSize": 1280,
                "baseModel": "yolo26n.pt",
            }
        ),
        encoding="utf-8",
    )

    export_job = main.start_onnx_export(f"{job_id}-best", main.ExportRequest(dynamic=True))
    assert export_job["imageSize"] == 1280
    assert export_job["trainedImageSize"] == 1280
    assert export_job["dynamic"] is True
