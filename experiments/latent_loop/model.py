"""A looped (recurrent-depth) transformer and its non-looped baselines.

    e   = embed(tokens)
    h_0 = e
    h_t = Blocks(adapter([norm(h_{t-1}); e]))      t = 1..r
    logits = tied_head(norm(h_r))

`Blocks` is `n_blocks` pre-LN transformer blocks with shared weights across
loops. The input injection through `adapter` (Huginn, arXiv 2502.05171;
looped transformers, 2502.17416) re-shows the prompt every loop, which is
what keeps deep unrolls from drifting off the input. A non-looped baseline is
the same class with `n_blocks = depth` and `r = 1` (the adapter then is just
a learned map of `[norm(e); e]`), so parameter counts line up exactly.

Only the answer positions go through the 16k-way tied head during training
(see `answer_logits`), which keeps the vocab projection off the CPU budget.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def rope_cache(T: int, hd: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (base ** (torch.arange(0, hd, 2).float() / hd))
    f = torch.outer(torch.arange(T).float(), inv)
    return f.cos(), f.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d: int, n_heads: int, ffn_mult: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, ffn_mult * d, bias=False)
        self.out = nn.Linear(ffn_mult * d, d, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pad_mask: torch.Tensor | None) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        # right-padded batches: causal masking already hides pads from every
        # real position, so the plain causal kernel is exact for real tokens.
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.out(F.gelu(self.fc(self.ln2(x))))


class LoopedLM(nn.Module):
    def __init__(self, vocab: int, d: int = 256, n_heads: int = 4, n_blocks: int = 2, max_len: int = 256):
        super().__init__()
        self.d, self.n_blocks = d, n_blocks
        self.embed = nn.Embedding(vocab, d)
        self.adapter = nn.Linear(2 * d, d, bias=False)
        self.ln_state = nn.LayerNorm(d)
        self.blocks = nn.ModuleList(Block(d, n_heads) for _ in range(n_blocks))
        self.ln_f = nn.LayerNorm(d)
        cos, sin = rope_cache(max_len, d // n_heads)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for b in self.blocks:  # scale residual writes down with total depth
            for w in (b.proj.weight, b.out.weight):
                nn.init.normal_(w, std=0.02 / math.sqrt(2 * n_blocks))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def states(self, idx: torch.Tensor, r: int):
        """Yield the hidden state after each of r loops."""
        T = idx.shape[1]
        cos, sin = self.cos[:T], self.sin[:T]
        e = self.embed(idx)
        h = e
        for _ in range(r):
            h = self.adapter(torch.cat([self.ln_state(h), e], dim=-1))
            for b in self.blocks:
                h = b(h, cos, sin, None)
            yield h

    def head(self, h: torch.Tensor) -> torch.Tensor:
        return self.ln_f(h) @ self.embed.weight.T

    def answer_logits(self, idx: torch.Tensor, pos: torch.Tensor, r: int, lm_ids: torch.Tensor | None = None):
        """Logits at positions `pos` (B, P) after r loops -> (B, P, V).

        With `lm_ids` (a vocab subset), also return prompt LM logits at every
        position, restricted to that subset -> (B, T, len(lm_ids))."""
        for h in self.states(idx, r):
            pass
        g = h.gather(1, pos.unsqueeze(-1).expand(-1, -1, self.d))
        ans = self.head(g)
        if lm_ids is None:
            return ans
        return ans, self.ln_f(h) @ self.embed.weight[lm_ids].T
