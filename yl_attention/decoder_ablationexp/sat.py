import torch
import torch.nn as nn

class SANet2DAttn(nn.Module):
    def __init__(self, dim, reduction=16, kernel_size=7):
        super().__init__()
        mid = max(dim // reduction, 1)
        padding = (kernel_size - 1) // 2
        self.conv1 = nn.Conv2d(dim, mid, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.act = nn.ReLU(inplace=True)
        self.conv_h = nn.Conv2d(mid, dim, kernel_size=(1, kernel_size), padding=(0, padding), bias=False)
        self.conv_v = nn.Conv2d(mid, dim, kernel_size=(kernel_size, 1), padding=(padding, 0), bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        identity = x
        x1 = self.conv1(x)
        x1 = self.bn1(x1)
        x1 = self.act(x1)
        xh = x1.mean(dim=2, keepdim=True)
        xv = x1.mean(dim=3, keepdim=True)
        wh = self.conv_h(xh)
        wv = self.conv_v(xv)
        w = self.sigmoid(wh + wv)
        out = identity * w
        return out
