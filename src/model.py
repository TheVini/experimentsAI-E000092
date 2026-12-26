import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def hadamard(n: int) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard matrix (Sylvester construction), n a power of two."""
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


class FixedMix(nn.Module):
    """Attention output projection without learned mixing: y = scale * (M a) + shift, M fixed (not trained, not stored in the optimizer).
    kind: wht (orthonormal Walsh-Hadamard), rand (fixed random orthogonal matrix drawn from the model seed), ident (M = I, no mixing).
    scale starts at 0.02 sqrt(d), the standard deviation that a dense projection with weights N(0, 0.02^2) gives, shift at 0; 2d trainable parameters."""

    def __init__(self, d, kind):
        super().__init__()
        if kind == "wht":
            m = hadamard(d)
        elif kind == "rand":
            q, r = torch.linalg.qr(torch.randn(d, d))
            m = q * torch.sign(torch.diagonal(r)).unsqueeze(0)       # Haar-distributed orthogonal matrix
        else:
            m = torch.eye(d)
        self.register_buffer("M", m)
        self.scale = nn.Parameter(torch.full((d,), 0.02 * math.sqrt(d)))
        self.shift = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        return (x @ self.M.to(x.dtype).T) * self.scale.to(x.dtype) + self.shift.to(x.dtype)


class Block(nn.Module):
    def __init__(self, d, heads, drop, proj="dense"):
        super().__init__()
        self.h = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False) if proj == "dense" else FixedMix(d, proj)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.out = nn.Linear(4 * d, d, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, C)
        x = x + self.drop(self.proj(a))
        return x + self.drop(self.out(F.gelu(self.fc(self.ln2(x)))))


class GPT(nn.Module):
    """4 layers, d = 128, 4 heads, context 128, character vocabulary, full precision; proj in {dense, wht, rand, ident} is the attention output projection of every block."""

    def __init__(self, vocab, d=128, layers=4, heads=4, ctx=128, drop=0.1, proj="dense"):
        super().__init__()
        self.ctx = ctx
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads, drop, proj) for _ in range(layers))
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.lnf(x))
