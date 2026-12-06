"""TensorFlow Hub SSD MobileNet object detection and COCO evaluation."""

import json
import time
from pathlib import Path

COCO_LABELS = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane",
    6: "bus", 7: "train", 8: "truck", 9: "boat", 10: "traffic light",
    11: "fire hydrant", 13: "stop sign", 14: "parking meter", 15: "bench",
    16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep",
    21: "cow", 22: "elephant", 23: "bear", 24: "zebra", 25: "giraffe",
    27: "backpack", 28: "umbrella", 31: "handbag", 32: "tie", 33: "suitcase",
    34: "frisbee", 35: "skis", 36: "snowboard", 37: "sports ball",
    38: "kite", 39: "baseball bat", 40: "baseball glove", 41: "skateboard",
    42: "surfboard", 43: "tennis racket", 44: "bottle", 46: "wine glass",
    47: "cup", 48: "fork", 49: "knife", 50: "spoon", 51: "bowl",
    52: "banana", 53: "apple", 54: "sandwich", 55: "orange", 56: "broccoli",
    57: "carrot", 58: "hot dog", 59: "pizza", 60: "donut", 61: "cake",
    62: "chair", 63: "couch", 64: "potted plant", 65: "bed",
    67: "dining table", 70: "toilet", 72: "tv", 73: "laptop", 74: "mouse",
    75: "remote", 76: "keyboard", 77: "cell phone", 78: "microwave",
    79: "oven", 80: "toaster", 81: "sink", 82: "refrigerator", 84: "book",
    85: "clock", 86: "vase", 87: "scissors", 88: "teddy bear",
    89: "hair drier", 90: "toothbrush",
}
MODEL_URL = "https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2"


class ObjectDetector:
    def __init__(self, model_url=MODEL_URL):
        try:
            import tensorflow as tf
            import tensorflow_hub as hub
        except ImportError as error:
            raise RuntimeError("Install dependencies with: pip install -r requirements.txt") from error
        self._tf = tf
        model = hub.load(model_url)
        self._signature = model.signatures.get("serving_default")
        if self._signature is None:
            self._signature = model.signatures["default"]
        self._input_name = next(iter(self._signature.structured_input_signature[1]))

    def detect(self, image_bgr, confidence=0.5):
        import cv2

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        tensor = self._tf.convert_to_tensor(rgb[None, ...], dtype=self._tf.uint8)
        output = self._signature(**{self._input_name: tensor})
        count = int(output["num_detections"][0])
        height, width = image_bgr.shape[:2]
        detections = []
        for index in range(count):
            score = float(output["detection_scores"][0][index])
            if score < confidence:
                continue
            ymin, xmin, ymax, xmax = (
                float(value) for value in output["detection_boxes"][0][index]
            )
            class_id = int(output["detection_classes"][0][index])
            detections.append({
                "category_id": class_id,
                "label": COCO_LABELS.get(class_id, f"class {class_id}"),
                "score": score,
                "bbox": (xmin * width, ymin * height, xmax * width, ymax * height),
            })
        return detections


def draw_detections(image, detections):
    import cv2

    for detection in detections:
        x1, y1, x2, y2 = (int(value) for value in detection["bbox"])
        text = f'{detection["label"]} {detection["score"]:.2f}'
        cv2.rectangle(image, (x1, y1), (x2, y2), (40, 220, 40), 2)
        cv2.putText(image, text, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 220, 40), 2)
    return image


def run_webcam(confidence=0.5, camera=0):
    import cv2

    detector = ObjectDetector()
    capture = cv2.VideoCapture(camera)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera {camera}")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            started = time.perf_counter()
            detections = detector.detect(frame, confidence)
            elapsed = max(time.perf_counter() - started, 1e-9)
            draw_detections(frame, detections)
            cv2.putText(frame, f"FPS: {1 / elapsed:.1f}  threshold: {confidence:.2f}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            cv2.imshow("SSD MobileNet object detection (+/- threshold, q to quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in (ord("+"), ord("=")):
                confidence = min(1.0, confidence + 0.05)
            elif key in (ord("-"), ord("_")):
                confidence = max(0.0, confidence - 0.05)
    finally:
        capture.release()
        cv2.destroyAllWindows()


def evaluate_coco(annotation_file, image_directory, confidence=0.5, model_url=MODEL_URL):
    import cv2

    from vision_project.metrics import detection_metrics

    with open(annotation_file, encoding="utf-8") as file:
        dataset = json.load(file)
    detector = ObjectDetector(model_url)
    image_directory = Path(image_directory)
    ground_truth = {}
    predictions = {}
    for image in dataset["images"]:
        image_id = image["id"]
        ground_truth[image_id] = []
        predictions[image_id] = []
    for annotation in dataset["annotations"]:
        ground_truth.setdefault(annotation["image_id"], []).append(annotation)
    for image in dataset["images"]:
        image_id = image["id"]
        frame = cv2.imread(str(image_directory / image["file_name"]))
        if frame is None:
            raise FileNotFoundError(image_directory / image["file_name"])
        predictions[image_id] = detector.detect(frame, confidence)
    return detection_metrics(ground_truth, predictions)
