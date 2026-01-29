from fastapi import FastAPI
from pydantic import BaseModel
from audio_utils import base64_to_features
from model import predict_voice

app = FastAPI(
    title="AI Generated Voice Detection API"
)

class VoiceInput(BaseModel):
    audio_base64: str
    language: str

@app.post("/detect")
def detect_voice(data: VoiceInput):
    features = base64_to_features(data.audio_base64)
    label, confidence, explanation = predict_voice(features)

    return {
        "language": data.language,
        "classification": label,
        "confidence_score": confidence,
        "explanation": explanation
    }
