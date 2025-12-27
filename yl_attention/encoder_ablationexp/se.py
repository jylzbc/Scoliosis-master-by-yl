# yl_attention/se.py
import torch
import torch.nn as nn

class SE2DAttn(nn.Module):
    
    def __init__(self, dim: int, reduction: int = 16, init_gamma: float = 0.0):
        super().__init__()
        hidden = max(dim // reduction, 1)
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(dim, hidden, kernel_size=1, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, dim, kernel_size=1, bias=True)
        self.sig = nn.Sigmoid()

        self.gamma = nn.Parameter(torch.tensor(float(init_gamma)))

    def forward(self, x: torch.Tensor):
        s = self.avg(x)          # B,C,1,1
        s = self.fc1(s)
        s = self.act(s)
        s = self.fc2(s)
        s = self.sig(s)          # [0,1]
        return x + torch.relu(self.gamma) * (x * s)