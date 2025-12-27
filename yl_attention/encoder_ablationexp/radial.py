import torch
import torch.nn as nn

class Radial2DAttn(nn.Module):
    def __init__(self, dim, num_heads=4, mlp_ratio=2.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Conv2d(dim, dim * 3, 1, 1, 0, bias=True)
        self.proj = nn.Conv2d(dim, dim, 1, 1, 0, bias=True)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, dim, 1),
        )
        self.alpha = nn.Parameter(torch.tensor(4.0))

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv(x)
        qkv = qkv.reshape(b, 3, self.num_heads, self.head_dim, h * w)
        q = qkv[:, 0]
        k = qkv[:, 1]
        v = qkv[:, 2]
        q = q.permute(0, 1, 3, 2)
        k = k.permute(0, 1, 3, 2)
        v = v.permute(0, 1, 3, 2)
        q = q * self.scale
        coords_h = torch.linspace(-1.0, 1.0, steps=h, device=x.device, dtype=x.dtype)
        coords_w = torch.linspace(-1.0, 1.0, steps=w, device=x.device, dtype=x.dtype)
        grid_h, grid_w = torch.meshgrid(coords_h, coords_w, indexing="ij")
        coords = torch.stack([grid_h, grid_w], dim=-1).reshape(h * w, 2)
        diff = coords.unsqueeze(0) - coords.unsqueeze(1)
        dist2 = (diff ** 2).sum(-1)
        radial = torch.exp(-self.alpha * dist2)
        radial = radial.masked_fill(dist2 > 4.0, 0.0)
        radial = radial.unsqueeze(0).unsqueeze(0)
        attn = torch.matmul(q, k.transpose(-2, -1))
        attn = attn + torch.log(radial + 1e-6)
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        out = out.permute(0, 1, 3, 2).reshape(b, c, h, w)
        out = self.proj(out)
        x = x + out
        y = self.mlp(x)
        y = x + y
        return y
