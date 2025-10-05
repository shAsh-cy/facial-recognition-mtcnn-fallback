from pathlib import Path
import cv2
from datetime import datetime

from database import SessionLocal, init_db, Person, FaceEmbedding
from face_utils import detect_and_embed, _normalize

init_db()
db = SessionLocal()
dataset_path = Path("dataset/Dataset/Faces")
log_file_path = Path("failed_images.log")
log_file_path.write_text("")

def log_failure(message: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file_path, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {message}\n")

MAX_DIM = 1024

for person_dir in dataset_path.iterdir():
    if person_dir.is_dir():
        person = Person(name=person_dir.name)
        db.add(person)
        db.commit()
        count = 0

        for img_path in person_dir.glob("*.*"):
            try:
                img = cv2.imread(str(img_path))
                if img is None or len(img.shape) != 3 or img.shape[2] != 3:
                    log_failure(f"Invalid image: {img_path}")
                    continue

                if max(img.shape[:2]) > MAX_DIM:
                    scale = MAX_DIM / max(img.shape[:2])
                    img = cv2.resize(img, (int(img.shape[1]*scale), int(img.shape[0]*scale)))

                img = cv2.copyMakeBorder(img, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=[0, 0, 0])

            except Exception as e:
                log_failure(f"Error reading {img_path}: {e}")
                continue

            emb, _ = detect_and_embed(img)
            if emb is not None:
                fe = FaceEmbedding(person_id=person.id)
                fe.set_embedding(_normalize(emb))
                db.add(fe)
                count += 1
            else:
                log_failure(f"No face detected in: {img_path.name}")

        print(f"[+] Added {count} embeddings for {person.name}")

db.commit()
db.close()
