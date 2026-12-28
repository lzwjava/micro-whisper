"""Convert a short audio clip to Whisper's 80 log-Mel channels."""

import subprocess

import numpy as np
import torch
from torch.nn import functional as F

RATE = 16000
WINDOW = 30 * RATE
FFT = 400
HOP = 160


def load_audio(path):
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
        "-t", "30.1", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-",
    ]
    result = subprocess.run(command, capture_output=True, check=True)
    samples = torch.frombuffer(bytearray(result.stdout), dtype=torch.float32)
    if samples.numel() > WINDOW:
        raise ValueError("Expected a clip of at most 30 seconds.")
    else:
        return samples


def mel_filters():
    # Slaney scale: linear below 1 kHz, logarithmic above it.
    mel = np.linspace(0, 15 + (27 * np.log(8) / np.log(6.4)), 82)
    linear = mel * (1000 / 15)
    logarithmic = 1000 * (6.4 ** ((mel - 15) / 27))
    edges = np.where(mel < 15, linear, logarithmic)[:, None]

    frequencies = np.fft.rfftfreq(FFT, 1 / RATE)
    left, center, right = edges[:-2], edges[1:-1], edges[2:]
    rising = (frequencies - left) / (center - left)
    falling = (right - frequencies) / (right - center)
    triangles = np.maximum(0, np.minimum(rising, falling))
    return torch.tensor(triangles * (2 / (right - left)), dtype=torch.float32)


def log_mel(samples):
    padded = F.pad(samples, (0, WINDOW - samples.numel()))
    spectrum = torch.stft(
        padded, FFT, HOP, window=torch.hann_window(FFT), return_complex=True
    )
    power = spectrum[:, :-1].abs().square()
    log_energy = (mel_filters() @ power).clamp_min(1e-10).log10()
    clipped = log_energy.clamp_min(log_energy.max() - 8)
    return (clipped + 4) / 4
