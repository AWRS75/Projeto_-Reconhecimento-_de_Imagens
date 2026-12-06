"""Dependency-free evaluation helpers for detection and face classification."""


def intersection_over_union(box_a, box_b):
    """Return IoU for two boxes in (x_min, y_min, x_max, y_max) format."""
    x_min = max(box_a[0], box_b[0])
    y_min = max(box_a[1], box_b[1])
    x_max = min(box_a[2], box_b[2])
    y_max = min(box_a[3], box_b[3])
    intersection = max(0, x_max - x_min) * max(0, y_max - y_min)
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def detection_metrics(ground_truth, predictions, iou_threshold=0.5):
    """Compute per-class precision and recall at a configurable IoU threshold.

    Both arguments map image IDs to lists of dictionaries. Ground-truth entries
    contain ``category_id`` and COCO ``bbox`` (x, y, width, height); predictions
    contain ``category_id``, ``score``, and ``bbox`` (x_min, y_min, x_max, y_max).
    """
    class_ids = {
        item["category_id"]
        for entries in ground_truth.values()
        for item in entries
    } | {
        item["category_id"]
        for entries in predictions.values()
        for item in entries
    }
    results = {}
    for class_id in sorted(class_ids):
        truths = {
            image_id: [
                (item["bbox"][0], item["bbox"][1],
                 item["bbox"][0] + item["bbox"][2],
                 item["bbox"][1] + item["bbox"][3])
                for item in entries if item["category_id"] == class_id
            ]
            for image_id, entries in ground_truth.items()
        }
        total_truths = sum(len(boxes) for boxes in truths.values())
        candidates = [
            (image_id, item)
            for image_id, entries in predictions.items()
            for item in entries if item["category_id"] == class_id
        ]
        candidates.sort(key=lambda candidate: candidate[1]["score"], reverse=True)
        matched = {image_id: set() for image_id in truths}
        true_positives = 0
        false_positives = 0
        for image_id, prediction in candidates:
            boxes = truths.get(image_id, [])
            best_match = max(
                (
                    (intersection_over_union(prediction["bbox"], box), index)
                    for index, box in enumerate(boxes)
                    if index not in matched.get(image_id, set())
                ),
                default=(0.0, -1),
            )
            if best_match[0] >= iou_threshold:
                matched.setdefault(image_id, set()).add(best_match[1])
                true_positives += 1
            else:
                false_positives += 1
        results[str(class_id)] = {
            "precision": true_positives / (true_positives + false_positives)
            if true_positives + false_positives else 0.0,
            "recall": true_positives / total_truths if total_truths else 0.0,
            "true_positives": true_positives,
            "false_positives": false_positives,
            "false_negatives": total_truths - true_positives,
        }
    return results


def classification_metrics(true_labels, probabilities, classes):
    """Return accuracy, confusion matrix, and one-vs-rest ROC/EER per class."""
    class_indices = {label: index for index, label in enumerate(classes)}
    confusion = [[0 for _ in classes] for _ in classes]
    correct = 0
    for true_label, scores in zip(true_labels, probabilities):
        actual = class_indices[true_label]
        predicted = max(range(len(scores)), key=scores.__getitem__)
        confusion[actual][predicted] += 1
        correct += actual == predicted

    roc = {}
    for class_index, label in enumerate(classes):
        examples = [
            (scores[class_index], int(true_label == label))
            for true_label, scores in zip(true_labels, probabilities)
        ]
        positives = sum(is_positive for _, is_positive in examples)
        negatives = len(examples) - positives
        if not positives or not negatives:
            roc[label] = {"eer": None, "fpr": [], "tpr": []}
            continue
        thresholds = sorted({score for score, _ in examples}, reverse=True)
        thresholds = [float("inf"), *thresholds, float("-inf")]
        points = []
        for threshold in thresholds:
            true_positive = sum(
                is_positive for score, is_positive in examples if score >= threshold
            )
            false_positive = sum(
                not is_positive for score, is_positive in examples
                if score >= threshold
            )
            points.append((false_positive / negatives, true_positive / positives))
        eer_point = min(points, key=lambda point: abs(point[0] - (1 - point[1])))
        roc[label] = {
            "eer": (eer_point[0] + 1 - eer_point[1]) / 2,
            "fpr": [point[0] for point in points],
            "tpr": [point[1] for point in points],
        }
    return {
        "accuracy": correct / len(true_labels) if true_labels else 0.0,
        "classes": list(classes),
        "confusion_matrix": confusion,
        "roc_one_vs_rest": roc,
    }
