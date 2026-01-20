import os
import librosa
import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000

def denoise(audio):
    # Simple spectral gating placeholder
    return librosa.effects.preemphasis(audio)


def normalize(audio):
    return audio / np.max(np.abs(audio))


def extract_features(file_path, n_mfcc=40):
    audio, _ = librosa.load(file_path, sr=SAMPLE_RATE)
    audio = denoise(audio)
    audio = normalize(audio)
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=n_mfcc)
    mel = librosa.feature.melspectrogram(y=audio, sr=SAMPLE_RATE)
    return mfcc, mel