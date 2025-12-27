import torch
import torch.nn as nn
import torch.nn.functional as F

class HAT2DAttn(nn.Module):
    def __init__(self, dim, num_heads=4, window_size=8, reduction=4, init_gamma=0.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        hidden = max(dim // reduction, 1)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.fc1 = nn.Conv2d(dim, hidden, 1, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden, dim, 1, bias=True)
        self.gamma = nn.Parameter(torch.tensor(init_gamma, dtype=torch.float32))

    def forward(self, x):
        b, c, h, w = x.shape
        x_in = x
        ws = self.window_size
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        _, _, hp, wp = x.shape
        x_perm = x.permute(0, 2, 3, 1).contiguous()
        nh = hp // ws
        nw = wp // ws
        x_win = x_perm.view(b, nh, ws, nw, ws, c)
        x_win = x_win.permute(0, 1, 3, 2, 4, 5).contiguous().view(b * nh * nw, ws * ws, c)
        attn_out, _ = self.attn(x_win, x_win, x_win)
        attn_out = attn_out.view(b, nh, nw, ws, ws, c)
        attn_out = attn_out.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, hp, wp, c)
        attn_out = attn_out.permute(0, 3, 1, 2).contiguous()
        if pad_h > 0 or pad_w > 0:
            attn_out = attn_out[:, :, :h, :w]
        gap = x_in.mean(dim=(2, 3), keepdim=True)
        ca = self.fc2(self.act(self.fc1(gap)))
        ca = torch.sigmoid(ca)
        ca_out = x_in * ca
        out = x_in + self.gamma * (attn_out + ca_out)
        return out