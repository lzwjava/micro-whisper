import unittest

import torch

from micro_whisper.audio import log_mel
from micro_whisper.model import Block
from micro_whisper.transcribe import END, SPACE, next_token


class WhisperTests(unittest.TestCase):
    def test_silence_reaches_log_floor(self):
        features = log_mel(torch.zeros(16000))
        torch.testing.assert_close(features, torch.full((80, 3000), -1.5))

    def test_future_tokens_cannot_change_the_prefix(self):
        block = Block(16, 2, decoder=True)
        audio = torch.randn(1, 5, 16)
        tokens = torch.randn(1, 4, 16)
        prefix = block(tokens[:, :2], audio)
        torch.testing.assert_close(block(tokens, audio)[:, :2], prefix)

    def test_first_token_must_be_text(self):
        logits = torch.zeros(51865)
        logits[[42, SPACE, END, END + 1]] = torch.arange(1., 5.)
        self.assertEqual(next_token(logits, first=True), 42)

    def test_last_multilingual_text_token_is_allowed(self):
        logits = torch.arange(51865.)
        self.assertEqual(next_token(logits, first=True), 50256)

    def test_end_is_allowed_after_text(self):
        logits = torch.arange(51865.)
        self.assertEqual(next_token(logits, first=False), END)


if __name__ == "__main__":
    unittest.main()
