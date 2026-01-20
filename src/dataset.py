import torch
from torch.utils.data import Dataset
import librosa
import numpy as np

class AudioDataset(Dataset):
    def __init__(self, file_paths, transcripts):
        self.file_paths = file_paths
        self.transcripts = transcripts

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        audio, sr = librosa.load(self.file_paths[idx], sr=16000)
        audio = torch.tensor(audio)
        text = self.transcripts[idx]
        return audio, text