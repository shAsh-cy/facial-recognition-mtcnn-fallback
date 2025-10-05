import io
import base64
import numpy as np
import cv2
from PIL import Image
from fastapi import FastAPI, Request, File, UploadFile, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from database import SessionLocal, FaceEmbedding, init_db
from face_utils import detect_and_embed, build_faiss_index, match_with_index

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

init_db()
db = SessionLocal()
embs = db.query(FaceEmbedding).all()
faiss_index, id_list = build_faiss_index(embs)
print(f"[INIT] Loaded {len(id_list)} embeddings into FAISS index with dim=512")

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/upload/")
async def upload_image(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    image_np = np.array(image)
    image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)  

    print("[UPLOAD] Received file")
    embedding, _ = detect_and_embed(image_np)

    if embedding is None:
        print("[!] No face detected in uploaded image")
        return JSONResponse(content={"result": "No face detected"}, status_code=200)

    name, score = match_with_index(embedding, faiss_index, id_list)
    print(f"[MATCH] upload → {name} (score={score:.3f})")

    if name == "Unknown":
        return JSONResponse(content={"result": "Unknown", "distance": float(score)}, status_code=200)

    return JSONResponse(content={"result": name, "distance": float(score)}, status_code=200)

@app.post("/webcam/")
async def recognize_webcam(image_data: str = Form(...)):
    print("[WEBCAM] Frame received")
    try:
        _, enc = image_data.split(",", 1)
        b = base64.b64decode(enc)
        arr = np.frombuffer(b, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR) 
        if img is None:
            return JSONResponse({"result": "Invalid image"}, status_code=400)

        embedding, _ = detect_and_embed(img)
        if embedding is None:
            print("[!] No face detected in webcam image")
            return JSONResponse({"result": "No face detected"}, status_code=400)

        name, score = match_with_index(embedding, faiss_index, id_list)
        print(f"[MATCH] webcam → {name} (score={score:.3f})")

        return JSONResponse(content={"result": name, "distance": float(score)}, status_code=200)

    except Exception as e:
        print("[ERROR] Webcam recognition failed:", e)
        return JSONResponse({"result": "Error processing image"}, status_code=500)
