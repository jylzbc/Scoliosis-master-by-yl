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


class DSANet2DAttn(nn.Module):
    def __init__(self, dim, reduction=16, kernel_size=7):
        super().__init__()
        self.strip = SANet2DAttn(dim, reduction=reduction, kernel_size=kernel_size)
        mid = max(dim // reduction, 1)
        self.fc1 = nn.Conv2d(dim, mid, 1, bias=False)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(mid, dim, 1, bias=False)
        self.sigmoid = nn.Sigmoid()
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        x_strip = self.strip(x)
        xh = x.mean(dim=2, keepdim=True)
        Xh = torch.fft.rfft(xh, dim=-1)
        Dh = Xh.abs().mean(dim=-1, keepdim=True)
        xv = x.mean(dim=3, keepdim=True)
        Xv = torch.fft.rfft(xv, dim=-2)
        Dv = Xv.abs().mean(dim=-2, keepdim=True)
        D = Dh + Dv
        y = self.fc2(self.act(self.fc1(D)))
        w_freq = self.sigmoid(y)
        x_freq = x * w_freq
        out = x + self.gamma * (x_strip + x_freq)
        return out