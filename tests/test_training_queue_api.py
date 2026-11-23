import json
from pathlib import Path

import pytest

from app import main
from app.yolo_resume import prepare_resume_checkpoint


def test_yolo_submission_only_creates_queued_job(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(main, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(main, "OBSERVABILITY_ONLY", False)
    monkeypatch.setattr(main.threading, "Thread", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("web attempted to start a thread")))
    submitted = main.start_training(main.TrainRequest(epochs=2, imageSize=640, batch=4))
    saved = json.loads((tmp_path / "runs" / "jobs" / submitted["id"] / "job.json").read_text())
    assert submitted["status"] == "queued"
    assert saved["modelType"] == "yolo"
    assert saved["request"]["epochs"] == 2


def test_web_startup_preserves_worker_owned_active_status(tmp_path: Path, monkeypatch):
    runs = tmp_path / "runs"
    job_dir = runs / "jobs" / ("b" * 32)
    job_dir.mkdir(parents=True)
    metadata = job_dir / "job.json"
    original = {"id": "b" * 32, "status": "running", "epoch": 2, "epochMetrics": []}
    metadata.write_text(json.dumps(original))
    monkeypatch.setattr(main, "RUNS_DIR", runs)
    monkeypatch.setattr(main, "OBSERVABILITY_ONLY", False)
    main.recover_jobs()
    assert json.loads(metadata.read_text()) == original


def test_yolo_resume_checkpoint_is_cloned_and_redirected(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    source = tmp_path / "source.pt"
    torch.save({"train_args": {"project": "/old/run/results", "name": "container", "exist_ok": True},
                "ema": SimpleNamespace(args=SimpleNamespace(project="/old/run/results", name="container", exist_ok=True)),
                "model": None}, source)
    original = source.read_bytes()
    destination = tmp_path / "new" / "results" / "container" / "weights" / "last.pt"
    prepare_resume_checkpoint(source, destination, destination.parents[2], "container")
    resumed = torch.load(destination, map_location="cpu", weights_only=False)
    assert source.read_bytes() == original
    assert resumed["train_args"]["project"] == str(destination.parents[2].resolve())
    assert resumed["ema"].args.project == str(destination.parents[2].resolve())
    with pytest.raises(FileExistsError):
        prepare_resume_checkpoint(source, destination, destination.parents[2], "container")
