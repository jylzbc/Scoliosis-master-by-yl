import torch
import torch.nn as nn
import torch.nn.functional as F

class HSigmoid(nn.Module):
    def __init__(self, inplace: bool = True):
        super().__init__()
        self.relu6 = nn.ReLU6(inplace=inplace)
    def forward(self, x):
        return self.relu6(x + 3.) / 6.

class HSwish(nn.Module):
    def __init__(self, inplace: bool = True):
        super().__init__()
        self.hsig = HSigmoid(inplace=inplace)
    def forward(self, x):
        return x * self.hsig(x)

class CoordAtt2D(nn.Module):
    def __init__(self, dim: int, reduction: int = 32, act: str = "hswish", init_gamma: float = 0.0):
        super().__init__()
        self.dim = dim
        mip = max(8, dim // reduction) 
        self.conv1 = nn.Conv2d(dim, mip, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1   = nn.BatchNorm2d(mip)
        self.act   = HSwish(True) if act.lower() == "hswish" else nn.ReLU(inplace=True)
        self.conv_h = nn.Conv2d(mip, dim, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_w = nn.Conv2d(mip, dim, kernel_size=1, stride=1, padding=0, bias=False)
        self.gamma = nn.Parameter(torch.tensor(float(init_gamma)))

    def forward(self, x: torch.Tensor):
        b, c, h, w = x.size()
        x_h = F.adaptive_avg_pool2d(x, (h, 1))
        x_w = F.adaptive_avg_pool2d(x, (1, w))
        x_w_perm = x_w.permute(0, 1, 3, 2)        # B,C,W,1
        y = torch.cat([x_h, x_w_perm], dim=2)     # B,C,H+W,1

        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        y_h, y_w = torch.split(y, [h, w], dim=2)  # y_h: B,C,H,1；y_w: B,C,W,1
        y_w = y_w.permute(0, 1, 3, 2)             # B,C,1,W

        a_h = torch.sigmoid(self.conv_h(y_h))     # B,C,H,1
        a_w = torch.sigmoid(self.conv_w(y_w))     # B,C,1,W
        out = x * a_h * a_w

        return x + torch.relu(self.gamma) * out   