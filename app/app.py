from fastapi import FastAPI, UploadFile, File
import shutil
from src.inference import transcribe

app = FastAPI()

@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    path = f"uploaded_{file.filename}"
    with open(path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    text = transcribe(path)
    return {"transcription": text}