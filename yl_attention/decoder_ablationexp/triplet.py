import torch
import torch.nn as nn

class TripletZPool2D(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        maxv, _ = torch.max(x, dim=1, keepdim=True)
        avgv = torch.mean(x, dim=1, keepdim=True)
        return torch.cat([maxv, avgv], dim=1)

class TripletSpatialGate2D(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.zpool = TripletZPool2D()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.act = nn.Sigmoid()
    def forward(self, x):
        z = self.zpool(x)
        z = self.conv(z)
        w = self.act(z)
        return x * w

class Triplet2DAttn(nn.Module):
    def __init__(self, channels, kernel_size=7):
        super().__init__()
        self.spatial = TripletSpatialGate2D(kernel_size=kernel_size)
    def forward(self, x):
        b, c, h, w = x.shape
        out1 = self.spatial(x)
        x_perm2 = x.permute(0, 2, 1, 3)
        out2 = self.spatial(x_perm2)
        out2 = out2.permute(0, 2, 1, 3)
        x_perm3 = x.permute(0, 3, 2, 1)
        out3 = self.spatial(x_perm3)
        out3 = out3.permute(0, 3, 2, 1)
        out = (out1 + out2 + out3) / 3.0
        return out
