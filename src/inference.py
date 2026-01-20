import torch
import librosa
from model import SimpleASR

model = SimpleASR()
model.load_state_dict(torch.load("asr_model.pt"))
model.eval()

def transcribe(audio_path):
    audio, _ = librosa.load(audio_path, sr=16000)
    audio = torch.tensor(audio).unsqueeze(0).unsqueeze(1)
    with torch.no_grad():
        output = model(audio)
    return "dummy transcription"