import unittest

from vision_project.metrics import (
    classification_metrics,
    detection_metrics,
    intersection_over_union,
)


class DetectionMetricsTests(unittest.TestCase):
    def test_intersection_over_union_and_empty_union(self):
        self.assertEqual(intersection_over_union((0, 0, 2, 2), (1, 1, 3, 3)), 1 / 7)
        self.assertEqual(intersection_over_union((0, 0, 0, 0), (1, 1, 1, 1)), 0)

    def test_per_class_precision_and_recall_match_once(self):
        truth = {1: [{"category_id": 3, "bbox": [0, 0, 10, 10]}]}
        predictions = {
            1: [
                {"category_id": 3, "score": 0.9, "bbox": (0, 0, 10, 10)},
                {"category_id": 3, "score": 0.8, "bbox": (0, 0, 10, 10)},
                {"category_id": 4, "score": 0.7, "bbox": (0, 0, 10, 10)},
            ]
        }
        result = detection_metrics(truth, predictions)
        self.assertEqual(result["3"]["precision"], 0.5)
        self.assertEqual(result["3"]["recall"], 1.0)
        self.assertEqual(result["4"]["false_positives"], 1)


class FaceMetricsTests(unittest.TestCase):
    def test_accuracy_confusion_matrix_and_roc_eer(self):
        result = classification_metrics(
            ["alice", "bob"],
            [[0.8, 0.2], [0.4, 0.6]],
            ["alice", "bob"],
        )
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["confusion_matrix"], [[1, 0], [0, 1]])
        self.assertIsNotNone(result["roc_one_vs_rest"]["alice"]["eer"])

    def test_roc_is_unavailable_without_both_binary_classes(self):
        result = classification_metrics(["alice"], [[0.9, 0.1]], ["alice", "bob"])
        self.assertIsNone(result["roc_one_vs_rest"]["alice"]["eer"])


if __name__ == "__main__":
    unittest.main()
