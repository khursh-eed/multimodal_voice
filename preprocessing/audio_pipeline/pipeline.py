# audio/pipeline.py
from .loader import load_audio
from .vad import apply_vad
from .noise import reduce_noise
from .normaliser import normalize_loudness

import torchaudio
import tempfile

def process_audio(path: str):
    waveform, sr = load_audio(path)

    waveform = apply_vad(waveform, sr)
    if waveform is None:
        raise ValueError("No speech detected")

    waveform = reduce_noise(waveform, sr)
    waveform = normalize_loudness(waveform, sr)

    return waveform, sr

def preprocess_audio_to_file(audio_path):
    waveform, sr = process_audio(audio_path)

    temp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    torchaudio.save(temp.name, waveform, sr)

    return temp.name
