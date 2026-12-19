from pathlib import Path
import threading
import time

import cv2
import numpy as np
from playsound import playsound
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "mask_detector.keras"
CASCADE_PATH = BASE_DIR / "haarcascade_frontalface_default.xml"
ALERT_PATH = BASE_DIR / "alert.wav"
VIOLATIONS_DIR = BASE_DIR / "violations"

COOLDOWN_SECONDS = 3.0
NO_MASK_THRESHOLD = 0.90

model = load_model(str(MODEL_PATH))
face_cascade = cv2.CascadeClassifier(str(CASCADE_PATH))
VIOLATIONS_DIR.mkdir(parents=True, exist_ok=True)

last_capture_time = 0.0
alert_lock = threading.Lock()
violations = 0


def play_alert() -> None:
    if not ALERT_PATH.exists():
        return
    if not alert_lock.acquire(blocking=False):
        return
    try:
        playsound(str(ALERT_PATH))
    except Exception as exc:
        print(f"Alert playback failed: {exc}")
    finally:
        alert_lock.release()


def preprocess_face(bgr_face: np.ndarray) -> np.ndarray:
    """Convert OpenCV BGR crop to RGB and apply MobileNetV2 preprocessing."""
    rgb_face = cv2.cvtColor(bgr_face, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb_face, (224, 224))
    arr = np.asarray(resized, dtype=np.float32)
    arr = preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


def main() -> None:
    global last_capture_time, violations

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open default webcam (index 0).")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            total_faces = len(faces)
            no_mask_detected = False

            for (x, y, w, h) in faces:
                # Lower-face crop to reduce interference from glasses
                lower_y = y + int(h * 0.4)
                face = frame[lower_y : y + h, x : x + w]
                if face.size == 0:
                    continue

                face_input = preprocess_face(face)
                pred = float(model.predict(face_input, verbose=0)[0][0])
                confidence = pred * 100.0

                if pred > NO_MASK_THRESHOLD:
                    label = f"No Mask: {confidence:.2f}%"
                    color = (0, 0, 255)
                    no_mask_detected = True
                else:
                    label = f"Mask: {(100.0 - confidence):.2f}%"
                    color = (0, 255, 0)

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    frame,
                    label,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                )

            current_time = time.time()
            if no_mask_detected and (current_time - last_capture_time > COOLDOWN_SECONDS):
                filename = VIOLATIONS_DIR / f"violation_{int(current_time)}.jpg"
                cv2.imwrite(str(filename), frame)
                violations += 1
                threading.Thread(target=play_alert, daemon=True).start()
                last_capture_time = current_time

            cv2.putText(
                frame,
                f"Total Faces: {total_faces}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Violations: {violations}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )

            cv2.imshow("Face Mask Detection System (Lower Face Mode)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
