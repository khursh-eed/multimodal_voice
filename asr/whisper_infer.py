from faster_whisper import WhisperModel

class WhisperASR:
    def __init__(self, model_name="medium"):
        self.model = WhisperModel(
            model_name,
            device="cuda",
            compute_type="int8"
        )

    def transcribe(self, audio_path):
        segments, _ = self.model.transcribe(audio_path, beam_size=5)
        return " ".join(seg.text for seg in segments).strip()