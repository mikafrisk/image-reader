from fastapi import FastAPI, File, UploadFile
import numpy as np
import cv2
from ultralytics import YOLO
import time

import easyocr

app = FastAPI()

# Load models at the start
model = YOLO("yolov8n.pt")
reader = easyocr.Reader(['en']) #Define language

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    start_time = time.time()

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

            # Resize only if crop is large
            if crop.shape[0] > 512 or crop.shape[1] > 512:
                crop = cv2.resize(crop, (256, 256))

            detected_texts = reader.readtext(crop)
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            class_name = model.names[cls] 
            yolo_info.append({
                "yolo": {
                    "class": cls,
                    "class_name": class_name,  # Add class name here
                    "confidence": conf,
                    "coords": [x1, y1, x2, y2]
                }
            })
            #print(f"YOLO box: class={cls}, conf={conf:.2f}, coords={[x1, y1, x2, y2]}")
            for t in detected_texts:
                texts.append({"text": t[1], "confidence": t[2]})

    end_time = time.time()
    processing_time = end_time - start_time

    return {
        "found texts": texts,
        "yolo_info": yolo_info,
        "processing_time": processing_time
        }