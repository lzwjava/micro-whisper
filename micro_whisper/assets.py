"""Download the two data files needed for English inference."""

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
    digest = "d3dd57d32accea0b295c96e26691aa14d8822fac7d9d27d5dc00b4ca2826dd03"
    url = f"https://openaipublic.azureedge.net/main/whisper/models/{digest}/tiny.en.pt"
    checkpoint = torch.load(cached_file(url, digest), map_location="cpu", weights_only=True)
    model = Whisper()
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


def load_vocabulary():
    url = "https://raw.githubusercontent.com/openai/whisper/main/whisper/assets/gpt2.tiktoken"
    digest = "306cd27f03c1a714eca7108e03d66b7dc042abe8c258b44c199a7ed9838dd930"
    lines = cached_file(url, digest).read_bytes().splitlines()
    return {int(rank): base64.b64decode(piece) for piece, rank in map(bytes.split, lines)}
