# experiments/baseline_vs_clean.py
from asr.whisper_infer import WhisperASR
from preprocessing.audio_pipeline.pipeline import preprocess_audio_to_file
from jiwer import wer
import os

asr = WhisperASR("medium")

def run_experiment(audio_dir, transcript_dir):
    raw_wers = []
    clean_wers = []

    for file in os.listdir(audio_dir):
        audio_path = os.path.join(audio_dir, file)
        ref_path = os.path.join(transcript_dir, file.replace(".wav", ".txt"))

        with open(ref_path, "r", encoding="utf-8") as f:
            reference = f.read().strip()

        raw_pred = asr.transcribe(audio_path)

        clean_audio = preprocess_audio_to_file(audio_path)
        clean_pred = asr.transcribe(clean_audio)

        raw_wers.append(wer(reference, raw_pred))
        clean_wers.append(wer(reference, clean_pred))

    return sum(raw_wers)/len(raw_wers), sum(clean_wers)/len(clean_wers)


raw, clean = run_experiment(
    "data/hindi/audio",
    "data/hindi/transcripts"
)

print("Raw WER:", raw)
print("Clean WER:", clean)
print("Improvement:", raw - clean)