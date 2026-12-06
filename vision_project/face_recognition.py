"""Haar face detection and MobileNetV2 transfer-learning identification."""

from functools import lru_cache
import json
import random
from pathlib import Path

IMAGE_SIZE = (160, 160)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


@lru_cache(maxsize=1)
def _cascades():
    import cv2

    base = Path(cv2.data.haarcascades)
    face = cv2.CascadeClassifier(str(base / "haarcascade_frontalface_default.xml"))
    eyes = cv2.CascadeClassifier(str(base / "haarcascade_eye_tree_eyeglasses.xml"))
    if face.empty():
        raise RuntimeError("OpenCV's frontal-face Haar cascade could not be loaded")
    return face, eyes


def detect_faces(image):
    import cv2

    face_cascade, _ = _cascades()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
    )


def _align_and_prepare(image, face_box):
    import cv2
    import numpy as np

    _, eye_cascade = _cascades()
    x, y, width, height = (int(value) for value in face_box)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    face_gray = gray[y:y + height, x:x + width]
    eyes = (
        eye_cascade.detectMultiScale(face_gray, scaleFactor=1.1, minNeighbors=4)
        if not eye_cascade.empty() else []
    )
    crop = image[y:y + height, x:x + width]
    if len(eyes) >= 2:
        eyes = sorted(eyes, key=lambda eye: eye[0])[:2]
        centers = [
            (eye[0] + eye[2] / 2, eye[1] + eye[3] / 2) for eye in eyes
        ]
        dx = centers[1][0] - centers[0][0]
        dy = centers[1][1] - centers[0][1]
        angle = float(np.degrees(np.arctan2(dy, dx)))
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
        crop = cv2.warpAffine(crop, matrix, (width, height))
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, IMAGE_SIZE).astype("float32") / 255.0


def _make_model(class_count):
    import tensorflow as tf

    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    normalized = tf.keras.layers.Rescaling(scale=2.0, offset=-1.0)(inputs)
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3), include_top=False, weights="imagenet"
    )
    backbone.trainable = False
    features = backbone(normalized, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D()(features)
    features = tf.keras.layers.Dropout(0.2)(features)
    outputs = tf.keras.layers.Dense(class_count, activation="softmax")(features)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )
    return model


def train_faces(dataset_directory, model_path, epochs=10, batch_size=16):
    """Train on identity subdirectories and save a Keras model plus label file."""
    import cv2
    import numpy as np

    root = Path(dataset_directory)
    identities = sorted(path.name for path in root.iterdir() if path.is_dir())
    if len(identities) < 2:
        raise ValueError("The dataset must contain at least two identity subdirectories")
    images_by_identity = {identity: [] for identity in identities}
    for identity in identities:
        for image_path in sorted((root / identity).rglob("*")):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            faces = detect_faces(image)
            if len(faces):
                largest = max(faces, key=lambda face: face[2] * face[3])
                images_by_identity[identity].append(_align_and_prepare(image, largest))

    train_images, train_labels, test_images, test_labels = [], [], [], []
    for class_index, identity in enumerate(identities):
        samples = images_by_identity[identity]
        if len(samples) < 2:
            raise ValueError(
                f"Identity {identity!r} needs at least two images containing a detected face"
            )
        random.Random(42 + class_index).shuffle(samples)
        split = max(1, int(len(samples) * 0.8))
        split = min(split, len(samples) - 1)
        train_images.extend(samples[:split])
        train_labels.extend([class_index] * split)
        test_images.extend(samples[split:])
        test_labels.extend([class_index] * (len(samples) - split))

    model = _make_model(len(identities))
    model.fit(
        np.asarray(train_images), np.asarray(train_labels),
        validation_data=(np.asarray(test_images), np.asarray(test_labels)),
        epochs=epochs, batch_size=batch_size,
    )
    probabilities = model.predict(np.asarray(test_images), verbose=0).tolist()
    from vision_project.metrics import classification_metrics

    metrics = classification_metrics(
        [identities[index] for index in test_labels], probabilities, identities
    )
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    labels_path = model_path.with_suffix(".labels.json")
    labels_path.write_text(json.dumps(identities, indent=2), encoding="utf-8")
    return metrics


def run_webcam(model_path, confidence=0.5, camera=0):
    import cv2
    import numpy as np
    import tensorflow as tf

    model_path = Path(model_path)
    labels_path = model_path.with_suffix(".labels.json")
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(model_path)
    capture = cv2.VideoCapture(camera)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera {camera}")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            for x, y, width, height in detect_faces(frame):
                face = _align_and_prepare(frame, (x, y, width, height))
                probabilities = model.predict(face[None, ...], verbose=0)[0]
                class_index = int(np.argmax(probabilities))
                score = float(probabilities[class_index])
                name = labels[class_index] if score >= confidence else "Unknown"
                color = (40, 220, 40) if name != "Unknown" else (0, 180, 255)
                cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
                cv2.putText(frame, f"{name} {score:.2f}", (x, max(20, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
            cv2.putText(frame, f"threshold: {confidence:.2f} (+/- to adjust, q to quit)",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            cv2.imshow("Face recognition", frame)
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
