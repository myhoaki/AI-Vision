import tempfile
import unittest
from pathlib import Path

from app import onnx_comparison


class OnnxComparisonTests(unittest.TestCase):
    def test_yolo_norm_to_xyxy_and_iou(self):
        box = onnx_comparison.yolo_norm_to_xyxy((0.5, 0.5, 0.4, 0.2), 1000, 500)
        self.assertEqual(box, {"x1": 300.0, "y1": 200.0, "x2": 700.0, "y2": 300.0})
        self.assertAlmostEqual(onnx_comparison.compute_iou(box, box), 1.0)
        disjoint = {"x1": 0.0, "y1": 0.0, "x2": 100.0, "y2": 100.0}
        self.assertAlmostEqual(onnx_comparison.compute_iou(box, disjoint), 0.0)

    def test_evaluate_model_predictions_metrics_and_negatives(self):
        gt = {
            "img1.jpg": [{"x1": 100.0, "y1": 100.0, "x2": 300.0, "y2": 300.0}],
            "neg.jpg": [],
            "missed.jpg": [{"x1": 50.0, "y1": 50.0, "x2": 150.0, "y2": 150.0}],
        }
        preds = {
            "img1.jpg": [{"x1": 100.0, "y1": 100.0, "x2": 300.0, "y2": 300.0, "confidence": 0.9}],
            "neg.jpg": [{"x1": 10.0, "y1": 10.0, "x2": 60.0, "y2": 60.0, "confidence": 0.8}],
            "missed.jpg": [],
        }
        res = onnx_comparison.evaluate_model_predictions(gt, preds, conf_threshold=0.25, iou_threshold=0.50)
        m = res["metrics"]
        self.assertEqual(m["tp"], 1)
        self.assertEqual(m["fp"], 1)
        self.assertEqual(m["fn"], 1)
        self.assertAlmostEqual(m["precision"], 0.5)
        self.assertAlmostEqual(m["recall"], 0.5)
        self.assertAlmostEqual(m["f1"], 0.5)
        self.assertEqual(res["perImage"]["img1.jpg"]["predictions"][0]["match"], "tp")
        self.assertEqual(res["perImage"]["neg.jpg"]["predictions"][0]["match"], "fp")
        self.assertEqual(res["perImage"]["missed.jpg"]["missedGtIndices"], [0])

    def test_save_and_list_comparison_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp)
            run_id = "a" * 32
            payload = {
                "id": run_id,
                "status": "completed",
                "datasetId": "container_test_split",
                "datasetName": "Container Detection · Test Split",
                "confidence": 0.25,
                "imageCount": 10,
                "annotatedCount": 8,
                "negativeCount": 2,
                "createdAt": "2026-12-03T11:00:00Z",
                "finishedAt": "2026-12-03T11:01:00Z",
                "results": [],
                "progress": {"percent": 100.0},
                "error": None,
            }
            onnx_comparison.save_comparison_run(runs_dir, payload)
            loaded = onnx_comparison.load_comparison_run(runs_dir, run_id)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["id"], run_id)
            rows = onnx_comparison.list_comparison_runs(runs_dir)
            self.assertEqual(len(rows), 1)


if __name__ == "__main__":
    unittest.main()
