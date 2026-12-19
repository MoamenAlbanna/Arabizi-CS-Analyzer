"""Transformer implemented from scratch in PyTorch (Model 1).

Only basic building blocks are used (nn.Linear, nn.Embedding, nn.LayerNorm, nn.Dropout).
Explicitly NOT used: nn.Transformer, nn.TransformerEncoder(Layer), nn.TransformerDecoder(Layer),
nn.MultiheadAttention, F.scaled_dot_product_attention.

Components
----------
scaled_dot_product_attention   softmax(QK^T / sqrt(d_k) + mask) V
MultiHeadAttention             h parallel heads, each with its own Q/K/V projection slice
PositionwiseFeedForward        Linear -> GELU -> Dropout -> Linear
SinusoidalPositionalEncoding   PE(pos,2i)=sin(pos/10000^(2i/d)), PE(pos,2i+1)=cos(...)
EncoderLayer / Encoder         [self-attn + FFN] with residuals and (pre-)LayerNorm
DecoderLayer / Decoder         [masked self-attn + cross-attn + FFN]
make_padding_mask / make_causal_mask   the masking operations
Seq2SeqTransformer             full encoder-decoder (used for Franco -> Arabic transliteration)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ masking
def make_padding_mask(ids: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
    """(B, L) token ids -> (B, 1, 1, L) boolean mask, True where attention is ALLOWED."""
    return (ids != pad_id).unsqueeze(1).unsqueeze(2)


def make_causal_mask(length: int, device=None) -> torch.Tensor:
    """(1, 1, L, L) lower-triangular mask: position i may attend to positions <= i."""
    return torch.tril(torch.ones(length, length, dtype=torch.bool, device=device)).unsqueeze(0).unsqueeze(0)


# ---------------------------------------------------------------- attention
def scaled_dot_product_attention(q, k, v, mask=None, dropout: nn.Dropout | None = None):
    """q: (B,h,Lq,d_k)  k,v: (B,h,Lk,d_k)  mask broadcastable to (B,h,Lq,Lk), True = keep."""
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)          # (B,h,Lq,Lk)
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    attn = torch.softmax(scores, dim=-1)
    if dropout is not None:
        attn = dropout(attn)
    return torch.matmul(attn, v), attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model, self.h, self.d_k = d_model, n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.last_attention = None            # kept for visualisation / explanation

    def _split(self, x):                      # (B,L,d_model) -> (B,h,L,d_k)
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.d_k).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        q, k, v = self._split(self.w_q(query)), self._split(self.w_k(key)), self._split(self.w_v(value))
        out, attn = scaled_dot_product_attention(q, k, v, mask, self.dropout)
        self.last_attention = attn.detach()
        B, _, Lq, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)   # concat heads
        return self.w_o(out)


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.lin1, self.lin2, self.drop = nn.Linear(d_model, d_ff), nn.Linear(d_ff, d_model), nn.Dropout(dropout)

    def forward(self, x):
        return self.lin2(self.drop(F.gelu(self.lin1(x))))


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):                     # x: (B,L,d)
        return x + self.pe[:, : x.size(1)]


# ------------------------------------------------------------------ encoder
class EncoderLayer(nn.Module):
    """Pre-LN layer:  x = x + Drop(SelfAttn(LN(x)));  x = x + Drop(FFN(LN(x)))
    Pre-LN trains more stably than the original post-LN on small data without LR warm-up."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.drop(self.self_attn(h, h, h, mask))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


class Encoder(nn.Module):
    def __init__(self, d_model=128, n_heads=4, d_ff=256, n_layers=2, dropout=0.1, max_len=512):
        super().__init__()
        self.pos = SinusoidalPositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):               # x: already-embedded (B,L,d)
        x = self.drop(self.pos(x))
        for layer in self.layers:
            x = layer(x, mask)
        return self.ln(x)


# ------------------------------------------------------------------ decoder
class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, y, memory, tgt_mask, src_mask):
        h = self.ln1(y)
        y = y + self.drop(self.self_attn(h, h, h, tgt_mask))            # masked (causal) self-attn
        h = self.ln2(y)
        y = y + self.drop(self.cross_attn(h, memory, memory, src_mask))  # attend to encoder output
        y = y + self.drop(self.ffn(self.ln3(y)))
        return y


class Decoder(nn.Module):
    def __init__(self, d_model=128, n_heads=4, d_ff=256, n_layers=2, dropout=0.1, max_len=512):
        super().__init__()
        self.pos = SinusoidalPositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, y, memory, tgt_mask, src_mask):
        y = self.drop(self.pos(y))
        for layer in self.layers:
            y = layer(y, memory, tgt_mask, src_mask)
        return self.ln(y)


# ------------------------------------------------- full encoder-decoder model
class Seq2SeqTransformer(nn.Module):
    """Character-level encoder-decoder; used to transliterate Franco words to Arabic script."""

    def __init__(self, src_vocab, tgt_vocab, d_model=128, n_heads=4, d_ff=256, n_enc=2, n_dec=2,
                 dropout=0.1, pad_id=0, max_len=64):
        super().__init__()
        self.pad_id, self.d_model = pad_id, d_model
        self.src_emb = nn.Embedding(src_vocab, d_model, padding_idx=pad_id)
        self.tgt_emb = nn.Embedding(tgt_vocab, d_model, padding_idx=pad_id)
        self.encoder = Encoder(d_model, n_heads, d_ff, n_enc, dropout, max_len)
        self.decoder = Decoder(d_model, n_heads, d_ff, n_dec, dropout, max_len)
        self.generator = nn.Linear(d_model, tgt_vocab)

    def encode(self, src):
        src_mask = make_padding_mask(src, self.pad_id)
        return self.encoder(self.src_emb(src) * math.sqrt(self.d_model), src_mask), src_mask

    def decode(self, tgt_in, memory, src_mask):
        L = tgt_in.size(1)
        tgt_mask = make_padding_mask(tgt_in, self.pad_id) & make_causal_mask(L, tgt_in.device)
        return self.decoder(self.tgt_emb(tgt_in) * math.sqrt(self.d_model), memory, tgt_mask, src_mask)

    def forward(self, src, tgt_in):
        memory, src_mask = self.encode(src)
        return self.generator(self.decode(tgt_in, memory, src_mask))

    @torch.no_grad()
    def greedy_decode(self, src, bos_id, eos_id, max_len=24):
        self.eval()
        memory, src_mask = self.encode(src)
        ys = torch.full((src.size(0), 1), bos_id, dtype=torch.long, device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            logits = self.generator(self.decode(ys, memory, src_mask))[:, -1]
            nxt = logits.argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, self.pad_id), nxt)
            ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
            done |= nxt == eos_id
            if done.all():
                break
        return ys[:, 1:]
