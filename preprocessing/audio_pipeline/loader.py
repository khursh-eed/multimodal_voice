import torchaudio

def load_audio(path: str):
    waveform, sr = torchaudio.load(path)

    # convert to mono channel (asr takes only tht)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # means every second of audio is represented by 16,000 numbers. (no waves are rep in computers)
    if sr != 16000:
        resampler = torchaudio.transforms.Resample(sr, 16000)
        waveform = resampler(waveform)

    return waveform, 16000

# wavefrom is a pytorch tensor -> with shape (channels, samples) ()