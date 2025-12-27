import torch
import torch.nn as nn
from yl_attention import SSM2DAttn, NAT2DBlock


class SegMAN2DAttn(nn.Module):
    def __init__(self, dim, num_heads=4, kernel_size=7, mlp_ratio=4.0, drop=0.0, drop_path=0.0):
        super().__init__()
        self.ssm = SSM2DAttn(dim=dim, expansion=2.0, drop=drop)
        self.local_attn = NAT2DBlock(
            dim=dim,
            num_heads=num_heads,
            kernel_size=kernel_size,
            dilation=1,
            mlp_ratio=mlp_ratio,
            drop=drop,
            drop_path=drop_path,
        )

    def forward(self, x):
        x = self.ssm(x)
        x = self.local_attn(x)
        return x
