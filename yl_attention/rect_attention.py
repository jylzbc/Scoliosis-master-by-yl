# rect_attention.py
import math
import torch
import torch.nn as nn

class RectangularAttention2D(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 16, learn_temperature: bool = True, init_tau: float = 10.0):
        super().__init__()
        hidden = max(in_channels // reduction, 1)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),                    # B,C,1,1
            nn.Conv2d(in_channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 5, 1)                     # -> (cx, cy, logw, logh, theta)
        )
        self.learn_temperature = learn_temperature
        if learn_temperature:
            self.tau = nn.Parameter(torch.tensor(float(init_tau)))
        else:
            self.register_buffer("tau", torch.tensor(float(init_tau)))

        self.eps = 1e-4

    def forward(self, x: torch.Tensor):
        
        B, C, H, W = x.shape
        p = self.head(x).view(B, 5)                    # B,5

        cx = torch.sigmoid(p[:, 0]) * (W - 1)        
        cy = torch.sigmoid(p[:, 1]) * (H - 1)        
        w  = torch.sigmoid(p[:, 2]) * min(W, H) + self.eps
        h  = torch.sigmoid(p[:, 3]) * min(W, H) + self.eps
        theta = torch.tanh(p[:, 4]) * (math.pi / 2)    # [-90°, 90°]

        xs = torch.linspace(0, W - 1, W, device=x.device).view(1, 1, W).expand(B, H, W)
        ys = torch.linspace(0, H - 1, H, device=x.device).view(1, H, 1).expand(B, H, W)
        xg = xs - cx.view(B, 1, 1)
        yg = ys - cy.view(B, 1, 1)

        cos_t = torch.cos(theta).view(B, 1, 1)
        sin_t = torch.sin(theta).view(B, 1, 1)
        xr =  xg * cos_t + yg * sin_t
        yr = -xg * sin_t + yg * cos_t

        tau = self.tau if self.learn_temperature else float(self.tau)
        mask_x = torch.sigmoid(tau * (w.view(B,1,1) * 0.5 - xr.abs()))
        mask_y = torch.sigmoid(tau * (h.view(B,1,1) * 0.5 - yr.abs()))
        mask = (mask_x * mask_y).unsqueeze(1)          # B,1,H,W

        y = x * (0.5 * (1.0 + mask))
        return y