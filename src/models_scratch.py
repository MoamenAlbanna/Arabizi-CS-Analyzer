"""Model 1 (and the scratch variant of Model 3): task models on top of the from-scratch encoder."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .scratch_transformer import Encoder, make_padding_mask


class CharCNN(nn.Module):
    """Character-level word features: embed chars, 1-D convolutions of widths 2/3/4, max-pool.
    Captures sub-word cues such as Franco digits (3, 7, 2), 'sh'/'kh' digraphs, Arabic letters."""

    def __init__(self, n_chars, char_dim=32, n_filters=32, widths=(2, 3, 4), pad_id=0):
        super().__init__()
        self.emb = nn.Embedding(n_chars, char_dim, padding_idx=pad_id)
        self.convs = nn.ModuleList([nn.Conv1d(char_dim, n_filters, w, padding=w // 2) for w in widths])
        self.out_dim = n_filters * len(widths)

    def forward(self, char_ids):                       # (B,L,C)
        B, L, C = char_ids.shape
        x = self.emb(char_ids.view(B * L, C)).transpose(1, 2)       # (B*L, char_dim, C)
        feats = [torch.relu(conv(x)).max(dim=-1).values for conv in self.convs]
        return torch.cat(feats, dim=-1).view(B, L, self.out_dim)


class WordCharEmbedder(nn.Module):
    def __init__(self, n_words, n_chars=None, d_model=128, word_dim=128, use_chars=True, dropout=0.1):
        super().__init__()
        self.use_chars = use_chars and n_chars is not None
        self.word = nn.Embedding(n_words, word_dim, padding_idx=0)
        in_dim = word_dim
        if self.use_chars:
            self.char = CharCNN(n_chars)
            in_dim += self.char.out_dim
        self.proj = nn.Linear(in_dim, d_model)
        self.drop = nn.Dropout(dropout)
        self.word_dropout = 0.1        # randomly replace words by <unk> in training -> robustness to OOV

    def forward(self, word_ids, char_ids=None):
        if self.training and self.word_dropout > 0:
            drop = (torch.rand_like(word_ids, dtype=torch.float) < self.word_dropout) & (word_ids > 3)
            word_ids = word_ids.masked_fill(drop, 1)
        x = self.word(word_ids)
        if self.use_chars:
            x = torch.cat([x, self.char(char_ids)], dim=-1)
        return self.drop(self.proj(x)) * math.sqrt(self.proj.out_features)


class ScratchEncoderBackbone(nn.Module):
    def __init__(self, n_words, n_chars, use_chars=True, d_model=128, n_heads=4, d_ff=256, n_layers=2, dropout=0.1):
        super().__init__()
        self.embed = WordCharEmbedder(n_words, n_chars, d_model, use_chars=use_chars, dropout=dropout)
        self.encoder = Encoder(d_model, n_heads, d_ff, n_layers, dropout)
        self.d_model = d_model

    def forward(self, word_ids, char_ids=None):
        mask = make_padding_mask(word_ids, 0)
        return self.encoder(self.embed(word_ids, char_ids), mask), mask


def masked_mean(h, mask):                              # h (B,L,d), mask (B,1,1,L)
    m = mask.squeeze(1).squeeze(1).unsqueeze(-1).float()
    return (h * m).sum(1) / m.sum(1).clamp(min=1)


class ScratchTagger(nn.Module):
    def __init__(self, backbone: ScratchEncoderBackbone, n_tags: int):
        super().__init__()
        self.backbone, self.head = backbone, nn.Linear(backbone.d_model, n_tags)

    def forward(self, word_ids, char_ids=None):
        h, _ = self.backbone(word_ids, char_ids)
        return self.head(h)


class ScratchClassifier(nn.Module):
    def __init__(self, backbone: ScratchEncoderBackbone, n_classes: int, dropout=0.2):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(backbone.d_model, n_classes))

    def forward(self, word_ids, char_ids=None):
        h, mask = self.backbone(word_ids, char_ids)
        return self.head(masked_mean(h, mask))


class ScratchMultiTask(nn.Module):
    """One shared (scratch) encoder, two heads: LID tagging + sentiment."""

    def __init__(self, backbone: ScratchEncoderBackbone, n_tags: int, n_classes: int, dropout=0.2):
        super().__init__()
        self.backbone = backbone
        self.lid_head = nn.Linear(backbone.d_model, n_tags)
        self.sent_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(backbone.d_model, n_classes))

    def forward(self, word_ids, char_ids=None, task="lid"):
        h, mask = self.backbone(word_ids, char_ids)
        if task == "lid":
            return self.lid_head(h)
        return self.sent_head(masked_mean(h, mask))
