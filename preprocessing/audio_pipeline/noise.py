import noise as nr
import numpy as np
import torch

# reduce bg noise using spectral noise algorithm:

# 1. estiamte noise profile
# 2. supress noise freq
# 3. keep speech intact

def reduce_noise(waveform, sr):
    # removing the channel dimension using squeeze and convert tensor to array
    audio_np = waveform.squeeze().numpy()
    reduced = nr.reduce_noise(y=audio_np, sr=sr)
    return torch.tensor(reduced).unsqueeze(0)