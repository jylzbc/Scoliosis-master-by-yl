import torch
import torch.nn as nn
import torch.nn.functional as F

class DAT2DAttn(nn.Module):
    def __init__(self, dim: int, heads: int = 4, n_points: int = 4, init_gamma: float = 0.0):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.n_points = n_points
        self.head_dim = dim // heads
        self.v_proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.offset = nn.Conv2d(dim, heads * n_points * 2, 1, bias=True)
        self.attn = nn.Conv2d(dim, heads * n_points, 1, bias=True)
        self.out_proj = nn.Conv2d(dim, dim, 1, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        self.gamma = nn.Parameter(torch.tensor(float(init_gamma)))

    def _base_grid(self, B, H, W, device):
        xs = torch.linspace(-1.0, 1.0, W, device=device).view(1, 1, 1, W).expand(B, 1, H, W)
        ys = torch.linspace(-1.0, 1.0, H, device=device).view(1, 1, H, 1).expand(B, 1, H, W)
        grid = torch.stack((xs, ys), dim=-1)
        return grid

    def forward(self, x):
        B, C, H, W = x.shape
        v = self.v_proj(x).view(B, self.heads, self.head_dim, H, W)
        off = self.offset(x).view(B, self.heads, self.n_points, 2, H, W)
        wei = self.attn(x).view(B, self.heads, self.n_points, H, W)
        wei = torch.softmax(wei, dim=2)
        grid0 = self._base_grid(B, H, W, x.device)
        sx = 2.0 / max(W - 1, 1)
        sy = 2.0 / max(H - 1, 1)
        v_flat = v.view(B * self.heads, self.head_dim, H, W)
        out = 0.0
        for p in range(self.n_points):
            dx = off[:, :, p, 0, :, :] * sx
            dy = off[:, :, p, 1, :, :] * sy
            g = torch.stack((grid0[..., 0] + dx, grid0[..., 1] + dy), dim=-1)
            g = g.view(B * self.heads, H, W, 2)
            vp = F.grid_sample(v_flat, g, mode='bilinear', padding_mode='zeros', align_corners=True)
            wp = wei[:, :, p, :, :].view(B * self.heads, 1, H, W)
            out = out + vp * wp
        out = out.view(B, self.heads, self.head_dim, H, W).reshape(B, C, H, W)
        out = self.out_proj(out)
        return x + torch.relu(self.gamma) * out