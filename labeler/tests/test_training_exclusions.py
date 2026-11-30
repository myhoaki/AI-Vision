import sqlite3
import os
import tempfile
import unittest
from pathlib import Path

from app import main


class TrainingExclusionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.old_db = main.DB
        self.old_data = main.DATA
        self.old_dataset = main.SERVER_DATASET
        self.old_dataset_env = os.environ.get("SERVER_DATASET_ROOT")
        os.environ["SERVER_DATASET_ROOT"] = str(self.root / "dataset")
        main.DATA = self.root / "data"
        main.DATA.mkdir()
        main.DB = main.DATA / "labeler.sqlite3"
        main.SERVER_DATASET = self.root / "dataset"
        (main.SERVER_DATASET / "images").mkdir(parents=True)
        (main.SERVER_DATASET / "labels").mkdir()
        (main.SERVER_DATASET / "images" / "missing.jpg").write_bytes(b"image")
        (main.SERVER_DATASET / "images" / "invalid.jpg").write_bytes(b"image")
        (main.SERVER_DATASET / "images" / "good.jpg").write_bytes(b"image")
        (main.SERVER_DATASET / "labels" / "invalid.txt").write_text("0 1.5 0.5 0.2 0.2\n")
        (main.SERVER_DATASET / "labels" / "good.txt").write_text("0 0.5 0.5 0.2 0.2\n")
        main.initialize()

    def tearDown(self):
        main.DB, main.DATA, main.SERVER_DATASET = self.old_db, self.old_data, self.old_dataset
        if self.old_dataset_env is None: os.environ.pop("SERVER_DATASET_ROOT", None)
        else: os.environ["SERVER_DATASET_ROOT"] = self.old_dataset_env
        self.temp.cleanup()

    def test_detector_exclusions_report_missing_and_invalid_labels(self):
        result = main._server_training_exclusions()
        self.assertEqual({item["path"] for item in result["detector"]}, {"images/missing.jpg", "images/invalid.jpg"})
        self.assertNotIn("classifier", result)


if __name__ == "__main__":
    unittest.main()
