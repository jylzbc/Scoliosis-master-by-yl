import torch
import torch.nn as nn
import torch.nn.functional as F


class NeighborhoodAttention2D(nn.Module):
    def __init__(
        self,
        embed_dim,
        num_heads,
        kernel_size=7,
        dilation=1,
        qkv_bias=True,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q = nn.Conv2d(embed_dim, embed_dim, kernel_size=1, bias=qkv_bias)
        self.k = nn.Conv2d(embed_dim, embed_dim, kernel_size=1, bias=qkv_bias)
        self.v = nn.Conv2d(embed_dim, embed_dim, kernel_size=1, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Conv2d(embed_dim, embed_dim, kernel_size=1, bias=True)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, C, H, W = x.shape

        q = self.q(x).view(B, self.num_heads, self.head_dim, H, W)
        k = self.k(x).view(B, self.num_heads, self.head_dim, H, W)
        v = self.v(x).view(B, self.num_heads, self.head_dim, H, W)

        q = q.view(B * self.num_heads, self.head_dim, H * W)
        k = k.view(B * self.num_heads, self.head_dim, H, W)
        v = v.view(B * self.num_heads, self.head_dim, H, W)

        padding = self.dilation * (self.kernel_size // 2)

        k_patches = F.unfold(
            k,
            kernel_size=self.kernel_size,
            dilation=self.dilation,
            padding=padding,
            stride=1,
        )
        v_patches = F.unfold(
            v,
            kernel_size=self.kernel_size,
            dilation=self.dilation,
            padding=padding,
            stride=1,
        )

        K = self.kernel_size * self.kernel_size

        k_patches = k_patches.view(B * self.num_heads, self.head_dim, K, H * W)
        v_patches = v_patches.view(B * self.num_heads, self.head_dim, K, H * W)

        attn = (q.unsqueeze(2) * k_patches).sum(dim=1) * self.scale
        attn = F.softmax(attn, dim=1)
        attn = self.attn_drop(attn)

        out = (attn.unsqueeze(1) * v_patches).sum(dim=2)
        out = out.view(B, self.num_heads, self.head_dim, H, W).reshape(
            B, self.embed_dim, H, W
        )

        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.ln = nn.LayerNorm(num_channels, eps=eps)
    def forward(self, x):
        b, c, h, w = x.shape
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.ln(x)
        x = x.permute(0, 3, 1, 2).contiguous()
        return x


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob
    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * random_tensor


class ConvMlp(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Conv2d(dim, hidden, 1, bias=True)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Conv2d(hidden, dim, 1, bias=True)
        self.drop2 = nn.Dropout(drop)
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class NAT2DBlock(nn.Module):
    def __init__(self, dim, num_heads, kernel_size=7, dilation=1, mlp_ratio=4.0, drop=0.0, drop_path=0.0):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.attn = NeighborhoodAttention2D(
            embed_dim=dim,
            num_heads=num_heads,
            kernel_size=kernel_size,
            dilation=dilation,
            qkv_bias=True,
            attn_drop=drop,
            proj_drop=drop,
        )
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = LayerNorm2d(dim)
        self.mlp = ConvMlp(dim, mlp_ratio=mlp_ratio, drop=drop)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
    def forward(self, x):
        x = x + self.drop_path1(self.attn(self.norm1(x)))
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x