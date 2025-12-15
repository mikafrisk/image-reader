from fastapi import FastAPI, File, UploadFile
import numpy as np
import cv2
from ultralytics import YOLO   # ← tänne

import easyocr

app = FastAPI()

# Load models at the start
model = YOLO("yolov8n.pt")
reader = easyocr.Reader(['en']) #Define language

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # YOLO recognition
    results = model.predict(img)

    texts = []
    yolo_info = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            crop = img[y1:y2, x1:x2]
            detected_texts = reader.readtext(crop)
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            #print(f"YOLO box: class={cls}, conf={conf:.2f}, coords={[x1, y1, x2, y2]}")
            for t in detected_texts:
                texts.append({"text": t[1], "confidence": t[2]})

    return {"found texts": texts}