import cv2
import os
import numpy as np
import json
from utils import load_dataset

MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "model.yml")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.json")

def train_model(dataset_dir="dataset"):
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Load dataset
    faces, labels, label_map = load_dataset(dataset_dir)

    recognizer = cv2.face.LBPHFaceRecognizer_create()

    # If model already exists, load and update
    if os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH):
        print("🔄 Updating existing model...")
        recognizer.read(MODEL_PATH)
        with open(LABELS_PATH, "r") as f:
            old_labels = json.load(f)

        # Merge old and new label maps
        merged_labels = {**old_labels, **label_map}
        recognizer.train(faces, np.array(labels))

        # Save updated model & labels
        recognizer.save(MODEL_PATH)
        with open(LABELS_PATH, "w") as f:
            json.dump(merged_labels, f)

    else:
        print("🆕 Training new model...")
        recognizer.train(faces, np.array(labels))
        recognizer.save(MODEL_PATH)
        with open(LABELS_PATH, "w") as f:
            json.dump(label_map, f)

    print("✅ Training complete. Model saved in 'model/'")

if __name__ == "__main__":
    train_model()
