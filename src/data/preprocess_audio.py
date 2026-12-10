"""Prepare audio for Wav2Vec2."""

import torch
import torchaudio

SAMPLE_RATE = 16000

def preprocess_audio(audio_decoder, target_sr=SAMPLE_RATE):
    """Decode audio, mix to mono and resample. Return a 1D float tensor."""
    audio = audio_decoder.get_all_samples()

    wave = audio.data
    wave = torch.as_tensor(wave, dtype=torch.float32)
    if wave.ndim == 2:
        wave = wave.mean(dim=0)
    elif wave.ndim != 1:
        raise ValueError(f"Unexpected waveform shape! (Current shape: {wave.shape})")

    sr = audio.sample_rate
    if sr != target_sr:
        wave = torchaudio.functional.resample(wave, orig_freq=sr, new_freq=target_sr)

    return wave.contiguous()
