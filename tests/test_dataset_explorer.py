import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from app import main


class DatasetExplorerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.original_dataset_root = main.DATASET_ROOT
        self.original_runs_dir = main.RUNS_DIR
        self.original_labeler_db = main.LABELER_DB
        main.DATASET_ROOT = self.root / "source"
        main.RUNS_DIR = self.root / "runs"
        main.LABELER_DB = self.root / "labeler.sqlite3"
        (main.DATASET_ROOT / "images").mkdir(parents=True)
        (main.DATASET_ROOT / "labels").mkdir()
        db = sqlite3.connect(main.LABELER_DB)
        db.executescript("""
            CREATE TABLE text_sessions(id TEXT PRIMARY KEY, root_name TEXT);
            CREATE TABLE text_annotations(session_id TEXT, path TEXT, source_path TEXT, active INTEGER);
            CREATE TABLE container_counts(session_id TEXT, path TEXT, container_count INTEGER);
            INSERT INTO text_sessions VALUES ('verified', 'container_images_verified');
        """)
        db.commit()
        db.close()

    def tearDown(self):
        main.DATASET_ROOT = self.original_dataset_root
        main.RUNS_DIR = self.original_runs_dir
        main.LABELER_DB = self.original_labeler_db
        self.temp.cleanup()

    def image(self, relative):
        path = main.DATASET_ROOT / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"image")
        return path

    def test_detection_view_reports_boxes_status_search_and_pagination(self):
        self.image("images/a.jpg")
        self.image("images/b.jpg")
        (main.DATASET_ROOT / "labels" / "a.txt").write_text("0 0.5 0.5 0.4 0.4\n0 0.2 0.2 0.1 0.1\n")
        (main.DATASET_ROOT / "labels" / "b.txt").write_text("")

        first = main.dataset_explorer_detection(page=1, pageSize=1)
        self.assertEqual(first["total"], 2)
        self.assertEqual(first["stats"], {"totalImages": 2, "annotatedImages": 1, "unannotatedImages": 1, "totalBoxes": 2})
        self.assertEqual(first["items"][0]["boxCount"], 2)
        second = main.dataset_explorer_detection(page=1, pageSize=1, annotation="unannotated")
        self.assertEqual(second["total"], 1)
        self.assertEqual(second["items"][0]["annotationStatus"], "unannotated")
        searched = main.dataset_explorer_detection(search="B.")
        self.assertEqual([row["filename"] for row in searched["items"]], ["b.jpg"])

    def test_filename_direction_filter_matches_left_right_and_top_case_insensitively(self):
        filenames = ["crate-LEFT.jpg", "crate-right.jpg", "crate-top.jpg"]
        for filename in filenames:
            self.image(f"images/{filename}")

        for direction in ("left", "right", "top"):
            detection = main.dataset_explorer_detection(nameDirection=direction)
            self.assertEqual(len(detection["items"]), 1)
            self.assertIn(direction, detection["items"][0]["filename"].casefold())

    def test_explorer_cache_invalidates_on_new_file_and_thumbnails_resize(self):
        from PIL import Image

        img_path = main.DATASET_ROOT / "images" / "large.jpg"
        Image.new("RGB", (1600, 900), color=(30, 120, 60)).save(img_path, format="JPEG")
        (main.DATASET_ROOT / "labels" / "large.txt").write_text("0 0.5 0.5 0.4 0.4\n")

        first = main.dataset_explorer_detection(page=1, pageSize=50)
        self.assertEqual(first["total"], 1)
        # Adding a new image updates directory mtime and invalidates the index cache.
        self.image("images/second.jpg")
        second = main.dataset_explorer_detection(page=1, pageSize=50)
        self.assertEqual(second["total"], 2)

        full_resp = main.dataset_file("images/large.jpg")
        self.assertEqual(Path(full_resp.path).resolve(), img_path.resolve())
        thumb_resp = main.dataset_file("images/large.jpg", thumb=True)
        self.assertNotEqual(Path(thumb_resp.path).resolve(), img_path.resolve())
        with Image.open(thumb_resp.path) as thumb_img:
            self.assertLessEqual(max(thumb_img.size), 480)

    def test_container_count_filter_uses_labeler_classification_counts(self):
        self.image("images/one.jpg")
        self.image("images/two.jpg")
        self.image("images/unlabeled.jpg")

        db = sqlite3.connect(main.LABELER_DB)
        db.executescript("""
            INSERT INTO text_annotations VALUES
              ('verified', 'images/one.jpg.__container_box_1_0_0_1_1__', 'images/one.jpg', 1),
              ('verified', 'images/two.jpg.__container_box_1_0_0_1_1__', 'images/two.jpg', 1);
            INSERT INTO container_counts VALUES
              ('verified', 'images/one.jpg.__container_box_1_0_0_1_1__', 1),
              ('verified', 'images/two.jpg.__container_box_1_0_0_1_1__', 2);
        """)
        db.commit()
        db.close()

        all_res = main.dataset_explorer_detection()
        self.assertEqual(all_res["countStats"], {"oneContainer": 1, "twoContainers": 1, "unlabeled": 1})

        one_res = main.dataset_explorer_detection(containerCount="1")
        self.assertEqual([i["filename"] for i in one_res["items"]], ["one.jpg"])
        self.assertEqual(one_res["items"][0]["containerCount"], 1)

        two_res = main.dataset_explorer_detection(containerCount="2")
        self.assertEqual([i["filename"] for i in two_res["items"]], ["two.jpg"])
        self.assertEqual(two_res["items"][0]["containerCount"], 2)

        unlabeled_res = main.dataset_explorer_detection(containerCount="unlabeled")
        self.assertEqual([i["filename"] for i in unlabeled_res["items"]], ["unlabeled.jpg"])
        self.assertIsNone(unlabeled_res["items"][0]["containerCount"])


if __name__ == "__main__":
    unittest.main()
