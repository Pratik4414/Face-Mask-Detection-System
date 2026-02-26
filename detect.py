import cv2
import numpy as np
import os
import time
import threading
from playsound import playsound
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("model/mask_detector.keras")

# Load face cascade
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Create violations folder
os.makedirs("violations", exist_ok=True)

# Cooldown & state tracking
last_capture_time = 0
cooldown = 3  # seconds
previous_status = "Mask"

# Counters
total_faces = 0
violations = 0

def play_alert():
    playsound("alert.wav")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    total_faces = len(faces)

    for (x, y, w, h) in faces:

        # 🔥 LOWER FACE CROPPING (ignore glasses area)
        lower_y = y + int(h * 0.4)
        face = frame[lower_y:y+h, x:x+w]

        # Safety check (avoid empty crop error)
        if face.size == 0:
            continue

        face = cv2.resize(face, (224, 224))
        face = face / 255.0
        face = np.reshape(face, (1, 224, 224, 3))

        pred = model.predict(face, verbose=0)[0][0]
        confidence = pred * 100

        # ---- Decision Block ----
        if pred > 0.90:
            label = f"No Mask: {confidence:.2f}%"
            color = (0, 0, 255)
            current_status = "No Mask"

            current_time = time.time()

            if (current_status != previous_status) and \
               (current_time - last_capture_time > cooldown):

                filename = f"violations/violation_{int(current_time)}.jpg"
                cv2.imwrite(filename, frame)

                violations += 1
                threading.Thread(target=play_alert).start()

                last_capture_time = current_time
        else:
            label = f"Mask: {(100 - confidence):.2f}%"
            color = (0, 255, 0)
            current_status = "Mask"

        previous_status = current_status

        # Draw rectangle around full face (visual clarity)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Display counters
    cv2.putText(frame, f"Total Faces: {total_faces}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(frame, f"Violations: {violations}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("Face Mask Detection System (Lower Face Mode)", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()