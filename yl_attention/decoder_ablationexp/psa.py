import torch
import torch.nn as nn
import torch.nn.functional as F

class PSA2DAttn(nn.Module):
    def __init__(self, dim, reduction=8):
        super().__init__()
        m = max(dim // reduction, 1)
        self.conv_c_q = nn.Conv2d(dim, m, 1, bias=True)
        self.conv_c_v = nn.Conv2d(dim, m, 1, bias=True)
        self.conv_c_out = nn.Conv2d(m, dim, 1, bias=True)
        self.conv_s_q = nn.Conv2d(dim, m, 1, bias=True)
        self.conv_s_v = nn.Conv2d(dim, m, 1, bias=True)
        self.conv_s_out = nn.Conv2d(1, dim, 1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.shape
        qc = self.conv_c_q(x)
        vc = self.conv_c_v(x)
        qc = qc.view(b, -1, h * w)
        vc = vc.view(b, -1, h * w)
        attn_c = F.softmax(qc, dim=-1)
        context_c = torch.bmm(attn_c, vc.transpose(1, 2))
        context_c = context_c.mean(dim=-1, keepdim=True)
        context_c = context_c.view(b, -1, 1, 1)
        weight_c = self.conv_c_out(context_c)
        weight_c = self.sigmoid(weight_c)
        out_c = x * weight_c
        qs = self.conv_s_q(x)
        vs = self.conv_s_v(x)
        qs = qs.view(b, -1, h * w).transpose(1, 2)
        vs = vs.view(b, -1, h * w).transpose(1, 2)
        attn_s = F.softmax(qs, dim=-1)
        context_s = torch.bmm(attn_s, vs.transpose(1, 2))
        context_s = context_s.mean(dim=-1, keepdim=True)
        context_s = context_s.view(b, 1, h, w)
        weight_s = self.conv_s_out(context_s)
        weight_s = self.sigmoid(weight_s)
        out_s = x * weight_s
        return out_c + out_s
