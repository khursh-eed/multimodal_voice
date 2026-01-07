import pyloudnorm as pyln
import numpy as np
import torch




def normalize_loudness(waveform, sr):
    meter = pyln.Meter(sr)
    # removing the channel dimension using squeeze and convert tensor to array
    audio = waveform.squeeze().numpy()

    loudness = meter.integrated_loudness(audio)
    normalized = pyln.normalize.loudness(audio, loudness, -20.0)

    return torch.tensor(normalized).unsqueeze(0)