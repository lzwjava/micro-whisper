"""Download the two data files needed for multilingual inference."""

import base64
from pathlib import Path

import torch

from .model import Whisper


def cached_file(url, digest):
    cache = Path.home() / ".cache" / "micro-whisper"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / url.split("/")[-1]
    if path.is_file():
        return path
    else:
        torch.hub.download_url_to_file(url, str(path), hash_prefix=digest)
        return path


def load_model():
    digest = "65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9"
    url = f"https://openaipublic.azureedge.net/main/whisper/models/{digest}/tiny.pt"
    checkpoint = torch.load(cached_file(url, digest), map_location="cpu", weights_only=True)
    model = Whisper()
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


def load_vocabulary():
    url = "https://raw.githubusercontent.com/openai/whisper/main/whisper/assets/multilingual.tiktoken"
    digest = "b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126"
    lines = cached_file(url, digest).read_bytes().splitlines()
    return {int(rank): base64.b64decode(piece) for piece, rank in map(bytes.split, lines)}
