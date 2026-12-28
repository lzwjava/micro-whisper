"""Multilingual Whisper tiny. Module names match the pretrained checkpoint."""

import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width)
        self.out = nn.Linear(width, width)

    def split_heads(self, x):
        batch, time, width = x.shape
        return x.reshape(batch, time, self.heads, width // self.heads).transpose(1, 2)

    def forward(self, x, source, causal=False):
        q = self.split_heads(self.query(x))
        k = self.split_heads(self.key(source))
        v = self.split_heads(self.value(source))
        # Each query mixes values according to softmax(Q K^T / sqrt(head_dim)).
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        return self.out(mixed.transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, width, heads, decoder=False):
        super().__init__()
        self.attn_ln = nn.LayerNorm(width)
        self.attn = Attention(width, heads)
        if decoder:
            self.cross_attn_ln = nn.LayerNorm(width)
            self.cross_attn = Attention(width, heads)
        else:
            self.cross_attn = None
        self.mlp_ln = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, x, audio=None):
        normalized = self.attn_ln(x)
        attended = x + self.attn(normalized, normalized, causal=self.cross_attn is not None)
        if self.cross_attn is None:
            context = attended
        else:
            context = attended + self.cross_attn(self.cross_attn_ln(attended), audio)
        return context + self.mlp(self.mlp_ln(context))


class AudioEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(80, 384, 3, padding=1)
        self.conv2 = nn.Conv1d(384, 384, 3, stride=2, padding=1)
        self.register_buffer("positional_embedding", torch.zeros(1500, 384))
        self.blocks = nn.Sequential(*(Block(384, 6) for _ in range(4)))
        self.ln_post = nn.LayerNorm(384)

    def forward(self, mel):
        features = F.gelu(self.conv1(mel))
        frames = F.gelu(self.conv2(features)).transpose(1, 2)
        return self.ln_post(self.blocks(frames + self.positional_embedding))


class TextDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(51865, 384)
        self.positional_embedding = nn.Parameter(torch.zeros(448, 384))
        self.blocks = nn.ModuleList(Block(384, 6, decoder=True) for _ in range(4))
        self.ln = nn.LayerNorm(384)

    def forward(self, tokens, audio):
        positions = self.positional_embedding[:tokens.size(1)]
        x = self.token_embedding(tokens) + positions
        for block in self.blocks:
            x = block(x, audio)
        return F.linear(self.ln(x), self.token_embedding.weight)


class Whisper(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AudioEncoder()
        self.decoder = TextDecoder()

    def forward(self, mel, tokens):
        return self.decoder(tokens, self.encoder(mel))
