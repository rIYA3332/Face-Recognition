# Capture images per person

import cv2
import os
import argparse
from utils import detect_face

def capture_dataset(person_name, output_dir="dataset", num_samples=50, camera=0):
    person_dir = os.path.join(output_dir, person_name)
    os.makedirs(person_dir, exist_ok=True)

    cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)

    count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture from camera.")
            break

        faces = detect_face(frame)
        for (x, y, w, h) in faces:
            face_img = frame[y:y+h, x:x+w]
            cv2.imwrite(os.path.join(person_dir, f"img_{count}.jpg"), face_img)
            count += 1

            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            cv2.putText(frame, f"Samples: {count}", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.imshow("Dataset Capture", frame)

        if cv2.waitKey(1) & 0xFF == ord('q') or count >= num_samples:
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Dataset saved for {person_name} at {person_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--person", required=True, help="Name of the person")
    parser.add_argument("--num", type=int, default=50, help="Number of images to capture")
    args = parser.parse_args()

    capture_dataset(args.person, num_samples=args.num)
