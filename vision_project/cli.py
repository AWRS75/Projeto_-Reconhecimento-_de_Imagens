"""Command-line entry points for the coursework pipelines."""

import argparse
import json


def main():
    parser = argparse.ArgumentParser(description="Image recognition coursework pipelines")
    commands = parser.add_subparsers(dest="command", required=True)

    detection = commands.add_parser("detect", help="Run SSD MobileNet on a webcam")
    detection.add_argument("--camera", type=int, default=0)
    detection.add_argument("--confidence", type=float, default=0.5)

    evaluate = commands.add_parser("evaluate-detection", help="Evaluate on COCO JSON")
    evaluate.add_argument("--annotations", required=True)
    evaluate.add_argument("--images", required=True)
    evaluate.add_argument("--confidence", type=float, default=0.5)

    training = commands.add_parser("train-faces", help="Train MobileNetV2 identities")
    training.add_argument("--dataset", required=True)
    training.add_argument("--model", default="models/faces.keras")
    training.add_argument("--epochs", type=int, default=10)
    training.add_argument("--batch-size", type=int, default=16)

    webcam = commands.add_parser("recognize", help="Identify faces from a webcam")
    webcam.add_argument("--model", default="models/faces.keras")
    webcam.add_argument("--camera", type=int, default=0)
    webcam.add_argument("--confidence", type=float, default=0.5)

    args = parser.parse_args()
    if not 0.0 <= getattr(args, "confidence", 0.5) <= 1.0:
        parser.error("--confidence must be between 0 and 1")
    if args.command == "detect":
        from vision_project.object_detection import run_webcam

        run_webcam(args.confidence, args.camera)
    elif args.command == "evaluate-detection":
        from vision_project.object_detection import evaluate_coco

        print(json.dumps(
            evaluate_coco(args.annotations, args.images, args.confidence),
            indent=2,
        ))
    elif args.command == "train-faces":
        from vision_project.face_recognition import train_faces

        metrics = train_faces(args.dataset, args.model, args.epochs, args.batch_size)
        print(json.dumps(metrics, indent=2))
    elif args.command == "recognize":
        from vision_project.face_recognition import run_webcam

        run_webcam(args.model, args.confidence, args.camera)


if __name__ == "__main__":
    main()
