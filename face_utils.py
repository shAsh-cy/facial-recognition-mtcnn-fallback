import numpy as np
import cv2
from insightface.app import FaceAnalysis
from mtcnn.mtcnn import MTCNN
from config import settings

face_app = FaceAnalysis(
    name=settings.FACE_MODEL,
    root="./models",
    providers=settings.PROVIDERS
)
face_app.prepare(ctx_id=0, det_size=(640, 640))

mtcnn_detector = MTCNN()


def detect_and_embed(image: np.ndarray):
    faces = face_app.get(image)

    if faces:
        print("[+] Detected via SCRFD")
        face = max(faces, key=lambda x: x.bbox[2] * x.bbox[3])
        embedding = face.normed_embedding
        embedding = embedding / np.linalg.norm(embedding)
        print("[DEBUG] Embedding vector (first 10 dims):", embedding[:10])
        return embedding.astype("float32"), face.bbox

    print("[*] Trying MTCNN fallback...")
    mtcnn_faces = mtcnn_detector.detect_faces(image)
    if not mtcnn_faces:
        print("[!] No face detected in uploaded image")
        return None, None

    print("[+] Detected via MTCNN")
    x, y, w, h = mtcnn_faces[0]['box']
    x, y = max(0, x), max(0, y)
    cropped_face = image[y:y + h, x:x + w]
    if cropped_face.size == 0:
        return None, None

    cropped_face = cv2.resize(cropped_face, (112, 112))
    cropped_face = cv2.cvtColor(cropped_face, cv2.COLOR_RGB2BGR)

    faces = face_app.get(cropped_face)
    if not faces:
        print("[!] Fallback face_app failed to embed")
        return None, None

    face = faces[0]
    embedding = face.normed_embedding
    embedding = embedding / np.linalg.norm(embedding)
    print("[DEBUG] Embedding vector (fallback, first 10 dims):", embedding[:10])
    return embedding.astype("float32"), [x, y, x + w, y + h]


def build_faiss_index(embeddings):
    import faiss
    dim = 512
    index = faiss.IndexFlatL2(dim)
    id_list = []

    for emb in embeddings:
        if isinstance(emb.embedding, str):
            vec = np.array([float(x) for x in emb.embedding.split(",")], dtype=np.float32)
        else:
            vec = np.array(emb.embedding, dtype=np.float32)

        vec = vec / np.linalg.norm(vec)
        index.add(np.expand_dims(vec, axis=0))
        name = getattr(emb, 'person', None)
        id_list.append(name.name if name and hasattr(name, 'name') else emb.name)

    return index, id_list


def match_with_index(embedding: np.ndarray, index, id_list: list[str]) -> tuple[str, float]:
    if embedding is None or index is None:
        return "Unknown", 1.0

    embedding = embedding.reshape(1, -1).astype("float32")
    distances, indices = index.search(embedding, 5)
    print(f"[DEBUG] Top 5 FAISS matches:")
    for rank, (dist, idx) in enumerate(zip(distances[0], indices[0])):
        if 0 <= idx < len(id_list):
            print(f"  #{rank+1}: {id_list[idx]} → score={dist:.4f}")
        else:
            print(f"  #{rank+1}: Invalid index {idx} → score={dist:.4f}")

    best_idx = indices[0][0]
    best_dist = distances[0][0]
    best_id = id_list[best_idx] if 0 <= best_idx < len(id_list) else "Unknown"

    if best_dist > settings.THRESHOLD:
        return "Unknown", best_dist
    return best_id, best_dist


def _normalize(embedding: np.ndarray) -> list[float]:
    norm = np.linalg.norm(embedding)
    if norm == 0:
        return embedding.tolist()
    return (embedding / norm).tolist()
