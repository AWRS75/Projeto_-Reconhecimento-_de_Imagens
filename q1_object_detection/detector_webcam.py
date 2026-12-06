import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import time

MODEL_URL = "https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2"
print("Carregando modelo SSD MobileNet V2...")
detector = hub.load(MODEL_URL)
print("Modelo carregado com sucesso.")

COCO_LABELS = {
    1: "Pessoa", 2: "Bicicleta", 3: "Carro", 4: "Moto", 5: "Aviao",
    16: "Passaro", 17: "Gato", 18: "Cachorro", 27: "Mochila", 31: "Bolsa",
    44: "Garrafa", 47: "Copo", 62: "Cadeira", 67: "Mesa", 72: "TV",
    73: "Notebook", 74: "Mouse", 76: "Teclado", 77: "Celular", 84: "Livro"
}

def nada(x):
    pass

cap = cv2.VideoCapture(0)
cv2.namedWindow("Q1 - Deteccao de Objetos (SSD MobileNet V2)")
cv2.createTrackbar("Confianca (%)", "Q1 - Deteccao de Objetos (SSD MobileNet V2)", 50, 100, nada)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    inicio = time.time()
    threshold = cv2.getTrackbarPos("Confianca (%)", "Q1 - Deteccao de Objetos (SSD MobileNet V2)") / 100.0

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_tensor = tf.convert_to_tensor(rgb, dtype=tf.uint8)[tf.newaxis, ...]

    outputs = detector(input_tensor)
    boxes = outputs["detection_boxes"][0].numpy()
    classes = outputs["detection_classes"][0].numpy().astype(int)
    scores = outputs["detection_scores"][0].numpy()

    h, w, _ = frame.shape

    for i in range(len(scores)):
        if scores[i] >= threshold:
            ymin, xmin, ymax, xmax = boxes[i]
            x1, y1, x2, y2 = int(xmin * w), int(ymin * h), int(xmax * w), int(ymax * h)
            label = COCO_LABELS.get(classes[i], f"Classe {classes[i]}")
            texto = f"{label}: {scores[i]*100:.1f}%"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, texto, (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    fps = 1.0 / (time.time() - inicio)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow("Q1 - Deteccao de Objetos (SSD MobileNet V2)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()