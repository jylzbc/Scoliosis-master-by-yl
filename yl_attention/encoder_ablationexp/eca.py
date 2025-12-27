import math
import torch
import torch.nn as nn

def _adaptive_k(c: int, gamma: float = 2.0, b: float = 1.0) -> int:
    # k = |(log2(C)/gamma + b)|
    k = int(abs((math.log2(max(c, 2)) / gamma) + b))
    if k % 2 == 0:
        k += 1
    return max(1, k)

class ECA2DAttn(nn.Module):
    
    def __init__(self, dim: int, k_size: int = 3, adaptive: bool = True, init_gamma: float = 0.0):
        super().__init__()
        if adaptive:
            k_size = _adaptive_k(dim)
        self.avg = nn.AdaptiveAvgPool2d(1)                 # B,C,1,1
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size,    
                              padding=k_size // 2, bias=False)
        self.sig = nn.Sigmoid()
        self.gamma = nn.Parameter(torch.tensor(float(init_gamma)))  

    def forward(self, x: torch.Tensor):
        # x: B,C,H,W
        b, c, _, _ = x.shape
        s = self.avg(x).view(b, c)          # B,C
        s = s.unsqueeze(1)                   # B,1,C
        w = self.conv(s)                     # B,1,C
        w = self.sig(w).view(b, c, 1, 1)     # B,C,1,1
        return x + torch.relu(self.gamma) * (x * w)
