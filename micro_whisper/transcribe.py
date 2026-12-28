"""Greedy decoding for the English-only Whisper vocabulary."""

import logging

import torch

from .audio import load_audio, log_mel

END = 50256
START = 50257
NO_TIMESTAMPS = 50362
SPACE = 220


def next_token(logits, first):
    if first:
        # Don't start a transcript with a blank or the end marker.
        scores = logits[:END].clone()
        scores[SPACE] = -torch.inf
    else:
        scores = logits[:END + 1]
    return scores.argmax().item()


def generate(decoder, audio, limit):
    tokens = [START, NO_TIMESTAMPS]
    for step in range(limit):
        prefix = torch.tensor([tokens], device=audio.device)
        logits = decoder(prefix, audio)[0, -1]
        token = next_token(logits, first=(step == 0))
        if token == END:
            return
        else:
            tokens.append(token)
            yield token


@torch.inference_mode()
def transcribe(model, vocabulary, path):
    return transcribe_samples(model, vocabulary, load_audio(path))


@torch.inference_mode()
def transcribe_samples(model, vocabulary, samples):
    if samples.count_nonzero().item() == 0:
        return ""
    else:
        mel = log_mel(samples).unsqueeze(0)
        audio = model.encoder(mel)
        logging.info("log-Mel %s -> encoder %s", tuple(mel.shape), tuple(audio.shape))
        pieces = []
        for token in generate(model.decoder, audio, limit=224):
            piece = vocabulary[token]
            logging.info("%5d  %r", token, piece)
            pieces.append(piece)
        return b"".join(pieces).decode(errors="replace").strip()
