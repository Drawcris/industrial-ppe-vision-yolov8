from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
import uuid
import json
from inference import inference

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


def build_summary(detections):
    people = [item for item in detections if item.get("kind") == "person"]
    ppe = [item for item in detections if item.get("kind") == "ppe"]

    return {
        "total": len(detections),
        "ppe_items": len(ppe),
        "people": len(people),
        "safe_people": sum(1 for item in people if not item["is_violation"]),
        "violations": sum(1 for item in people if item["is_violation"]),
        "no_helmet": sum(1 for item in people if item.get("missing_helmet")),
        "no_vest": sum(1 for item in people if item.get("missing_vest")),
    }


@app.get("/")
def read_root():
    return {"message": "SafetyGuardian AI API is running"}


@app.get("/status")
def get_status():
    status_file = "status.json"
    if os.path.exists(status_file):
        with open(status_file, "r") as file:
            return json.load(file)
    return {"status": "idle"}


@app.get("/logs")
def get_logs():
    log_file = "train.log"
    if os.path.exists(log_file):
        try:
            with open(log_file, "r", encoding="utf-8") as file:
                lines = file.readlines()
                return {"logs": lines[-15:]}
        except Exception as exc:
            return {"logs": [f"Error reading logs: {str(exc)}"]}
    return {"logs": ["No logs available yet."]}


@app.post("/detect")
async def detect_ppe(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image uploads are supported in this demo endpoint")

    file_extension = os.path.splitext(file.filename)[1]
    temp_filename = f"{uuid.uuid4()}{file_extension}"
    temp_path = os.path.join(UPLOAD_DIR, temp_filename)

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        detections = inference.detect(temp_path)

        return {
            "filename": file.filename,
            "detections": detections,
            "summary": build_summary(detections),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        pass


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
