from insightface.app import FaceAnalysis

# Force model download
app = FaceAnalysis(
    name="buffalo_l",
    root="./models",  # use a local custom directory instead of .insightface default
    providers=["CPUExecutionProvider"]
)
app.prepare(ctx_id=0, det_size=(640, 640))
print("✅ All models downloaded and prepared successfully.")
