# ssm2d.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class LayerNorm2d(nn.Module):

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.gn = nn.GroupNorm(1, channels, eps=eps, affine=True)
    def forward(self, x):
        return self.gn(x)

class SSM2DAttn(nn.Module):
   
    def __init__(self, dim: int, expansion: float = 2.0, conv_ks: int = 3,
                 drop: float = 0.0, bidirectional: bool = True):
        super().__init__()
        hid = max(int(dim * expansion), 1)
        self.norm = LayerNorm2d(dim)

        self.in_proj = nn.Conv2d(dim, 2 * hid, 1, bias=False)

        self.dw = nn.Conv2d(hid, hid, conv_ks, padding=conv_ks // 2, groups=hid, bias=False)
        self.act = nn.SiLU(inplace=True)

        self.decay_row = nn.Parameter(torch.zeros(hid))
        self.decay_col = nn.Parameter(torch.zeros(hid))
        self.bidirectional = bidirectional

        self.out_proj = nn.Conv2d(hid, dim, 1, bias=False)
        self.dropout = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    @staticmethod
    def _ema_scan_1d(v, decay_sig, bidirectional: bool, time_last: bool):
        
        B, C, H, W = v.shape
        one_minus = 1.0 - decay_sig

        if time_last:  

            x = v.permute(0, 2, 1, 3).contiguous().view(B * H, C, W)
            y = torch.zeros_like(x)
            prev = torch.zeros(B * H, C, device=v.device, dtype=v.dtype)

            for t in range(W):
                prev = decay_sig.view(1, C) * prev + one_minus.view(1, C) * x[:, :, t]
                y[:, :, t] = prev
            if bidirectional:

                prev.zero_()
                for t in range(W - 1, -1, -1):
                    prev = decay_sig.view(1, C) * prev + one_minus.view(1, C) * x[:, :, t]
                    y[:, :, t] = 0.5 * (y[:, :, t] + prev)
            y = y.view(B, H, C, W).permute(0, 2, 1, 3).contiguous()
            return y
        else:  
            x = v.permute(0, 3, 1, 2).contiguous().view(B * W, C, H)
            y = torch.zeros_like(x)
            prev = torch.zeros(B * W, C, device=v.device, dtype=v.dtype)
            for t in range(H):
                prev = decay_sig.view(1, C) * prev + one_minus.view(1, C) * x[:, :, t]
                y[:, :, t] = prev
            if bidirectional:
                prev.zero_()
                for t in range(H - 1, -1, -1):
                    prev = decay_sig.view(1, C) * prev + one_minus.view(1, C) * x[:, :, t]
                    y[:, :, t] = 0.5 * (y[:, :, t] + prev)
            y = y.view(B, W, C, H).permute(0, 2, 3, 1).contiguous()
            return y

    def forward(self, x):
        z = self.norm(x)
        u_gate = self.in_proj(z)                 # B, 2H, H, W
        u, gate = torch.chunk(u_gate, 2, dim=1)  
        u = self.dw(u)
        u = self.act(u)

        d_row = torch.sigmoid(self.decay_row).view(1, -1, 1, 1)
        d_col = torch.sigmoid(self.decay_col).view(1, -1, 1, 1)

        y_w = self._ema_scan_1d(u, d_row, self.bidirectional, time_last=True)   
        y_h = self._ema_scan_1d(u, d_col, self.bidirectional, time_last=False)  
        y = (y_w + y_h) * torch.sigmoid(gate)

        y = self.out_proj(y)
        y = self.dropout(y)
        return x + y  