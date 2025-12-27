import torch
import torch.nn as nn
import torch.nn.functional as F

class EA2DAttn(nn.Module):
    def __init__(self, dim: int, S: int = 64, init_gamma: float = 0.0):
        super().__init__()
        self.dim = dim
        self.S = S
        self.proj_in = nn.Conv2d(dim, dim, 1, bias=False)
        self.Mk = nn.Parameter(torch.randn(dim, S) * 0.02)
        self.Mv = nn.Parameter(torch.randn(S, dim) * 0.02)
        self.proj_out = nn.Conv2d(dim, dim, 1, bias=False)
        nn.init.zeros_(self.proj_out.weight)
        self.gamma = nn.Parameter(torch.tensor(float(init_gamma)))

    def forward(self, x):
        B, C, H, W = x.shape
        y = self.proj_in(x)
        y = y.permute(0, 2, 3, 1).reshape(B, H * W, C)
        attn = torch.softmax(torch.matmul(y, self.Mk), dim=-1)
        attn = attn / (1e-6 + attn.sum(dim=1, keepdim=True))
        z = torch.matmul(attn, self.Mv)
        z = z.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        z = self.proj_out(z)
        return x + torch.relu(self.gamma) * z