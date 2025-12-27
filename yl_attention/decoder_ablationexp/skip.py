import torch
import torch.nn as nn
import torch.nn.functional as F

class Skip2DAttn(nn.Module):
    def __init__(self, dim, reduction=4):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        hidden = max(dim // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim * 2, hidden, 1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, dim * 2, 1, bias=True),
        )
        self.prev_context = None

    def forward(self, x):
        b, c, h, w = x.shape
        if self.prev_context is None or self.prev_context.shape[0] != b or self.prev_context.shape[1] != c:
            prev = torch.zeros(b, c, 1, 1, device=x.device, dtype=x.dtype)
        else:
            prev = self.prev_context
        ctx_x = self.pool(x)
        ctx = torch.cat([ctx_x, prev], dim=1)
        gates = self.mlp(ctx)
        g_x, g_prev = gates.chunk(2, dim=1)
        g_x = torch.sigmoid(g_x)
        g_prev = torch.sigmoid(g_prev)
        out = g_x * x + g_prev * prev.expand(-1, -1, h, w)
        self.prev_context = ctx_x.detach()
        return out
