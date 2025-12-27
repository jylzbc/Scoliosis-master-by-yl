import torch
import torch.nn as nn
import torch.nn.functional as F

class CC2DAttn(nn.Module):
    def __init__(self, dim, reduction=4, init_gamma=0.0):
        super().__init__()
        inner = max(dim // reduction, 1)
        self.q_conv = nn.Conv2d(dim, inner, 1, bias=False)
        self.k_conv = nn.Conv2d(dim, inner, 1, bias=False)
        self.v_conv = nn.Conv2d(dim, dim, 1, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.gamma = nn.Parameter(torch.tensor(init_gamma, dtype=torch.float32))

    def forward(self, x):
        b, c, h, w = x.shape
        q = self.q_conv(x)
        k = self.k_conv(x)
        v = self.v_conv(x)

        qr = q.permute(0, 2, 3, 1).reshape(b * h, w, -1)
        kr = k.permute(0, 2, 3, 1).reshape(b * h, w, -1)
        vr = v.permute(0, 2, 3, 1).reshape(b * h, w, -1)
        attn_r = torch.bmm(qr, kr.transpose(1, 2)) / (qr.shape[-1] ** 0.5)
        attn_r = F.softmax(attn_r, dim=-1)
        out_r = torch.bmm(attn_r, vr)
        out_r = out_r.reshape(b, h, w, c).permute(0, 3, 1, 2)

        qc = q.permute(0, 3, 2, 1).reshape(b * w, h, -1)
        kc = k.permute(0, 3, 2, 1).reshape(b * w, h, -1)
        vc = v.permute(0, 3, 2, 1).reshape(b * w, h, -1)
        attn_c = torch.bmm(qc, kc.transpose(1, 2)) / (qc.shape[-1] ** 0.5)
        attn_c = F.softmax(attn_c, dim=-1)
        out_c = torch.bmm(attn_c, vc)
        out_c = out_c.reshape(b, w, h, c).permute(0, 3, 2, 1)

        out = out_r + out_c
        out = self.proj(out)
        out = x + self.gamma * out
        return out
