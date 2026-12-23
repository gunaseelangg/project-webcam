import cv2
import numpy as np
import tensorflow as tf
import json
from pathlib import Path

folder = Path(__file__).resolve().parent

model = tf.keras.models.load_model(
    folder / "face_expression_model.keras",
    compile=False
)

with open(folder / "labels.json") as f:
    labels = json.load(f)

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Cannot open webcam")

print("Live camera started. Press Q to quit.")

try:
    while True:
        success, frame = camera.read()

        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5
        )

        for x, y, w, h in faces:
            face = cv2.resize(gray[y:y+h, x:x+w], (48, 48))
            face = face.astype("float32").reshape(1, 48, 48, 1)

            scores = model(face, training=False).numpy()[0]
            index = int(np.argmax(scores))

            text = f"{labels[index]} {scores[index]*100:.1f}%"

            cv2.rectangle(frame, (x, y), (x+w, y+h),
                          (0, 255, 0), 2)

            cv2.putText(frame, text, (x, max(y-10, 25)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0), 2)

        cv2.imshow("Live Face Expression", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()