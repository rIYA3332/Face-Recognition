# Recognize faces in real-time

import cv2
import json
from utils import detect_face

def recognize_faces(model_dir="model", camera=0):
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(f"{model_dir}/model.yml")

    with open(f"{model_dir}/labels.json", "r") as f:
        label_map = json.load(f)

    cap = cv2.VideoCapture(camera)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = detect_face(frame)
        for (x, y, w, h) in faces:
            face_img = frame[y:y+h, x:x+w]
            gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

            id_, conf = recognizer.predict(gray)
            name = [k for k,v in label_map.items() if v == id_][0]

            text = f"{name} ({int(conf)}%)"
            cv2.putText(frame, text, (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    recognize_faces()
