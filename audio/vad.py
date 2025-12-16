# vad is important to differentiate between requried and non requried part of the audio -> hence we use trained models to detect the requried part, and concats all the speech audio removing the empty spaces and returning it.

import torch

model, utils = torch.hub.load(
    repo_or_dir="snakers4/silero-vad",
    model="silero_vad",
    force_reload=False
)

# get_speech_timestamps -> is from silerovad

(get_speech_timestamps, _, _, _, _) = utils

# takes the wave we got from loading the audio and 
def apply_vad(waveform, sr):

    # getting the timestamps whrre speech happens
    timestamps = get_speech_timestamps(waveform, model, sampling_rate=sr)

    speech = []
    # concat those paarts from the wavefrom (tensors) -> into a list
    for ts in timestamps:
        speech.append(waveform[:, ts['start']:ts['end']])

    if not speech:
        return None
    
    # torch.cat used to join the tensors from the list with the given dimension and return a tensor

    return torch.cat(speech, dim=1)