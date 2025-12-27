import torch
import torch.nn as nn

class SEA2DAttn(nn.Module):
    def __init__(self, dim, num_heads=4, group_size=64, topk_groups=4):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.group_size = group_size
        self.topk_groups = topk_groups
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim
        self.qkv = nn.Conv2d(dim, dim * 3, 1, 1, 0, bias=True)
        self.proj = nn.Conv2d(dim, dim, 1, 1, 0, bias=True)
        self.scale = self.head_dim ** -0.5

    def forward(self, x):
        B, C, H, W = x.shape
        qkv = self.qkv(x)
        qkv = qkv.view(B, 3, self.num_heads, self.head_dim, H * W)
        q = qkv[:, 0]
        k = qkv[:, 1]
        v = qkv[:, 2]
        q = q.permute(0, 1, 3, 2)
        k = k.permute(0, 1, 3, 2)
        v = v.permute(0, 1, 3, 2)
        q = q * self.scale
        B_, heads, Lq, Dh = q.shape
        Lk = k.shape[2]
        group_size = self.group_size
        G = (Lk + group_size - 1) // group_size
        if G <= 0:
            return self.proj(x)
        orig_Lk = Lk
        pad_len = G * group_size - Lk
        if pad_len > 0:
            pad_k = k.new_zeros(B_, heads, pad_len, Dh)
            pad_v = v.new_zeros(B_, heads, pad_len, Dh)
            k = torch.cat([k, pad_k], dim=2)
            v = torch.cat([v, pad_v], dim=2)
            Lk = k.shape[2]
        scores = torch.matmul(q, k.transpose(-2, -1))
        scores_reshaped = scores.view(B_, heads, Lq, G, group_size)
        group_scores = scores_reshaped.mean(-1)
        topk = self.topk_groups
        if topk > G:
            topk = G
        if topk < 1:
            topk = 1
        _, topk_idx = group_scores.topk(topk, dim=-1)
        group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
        group_mask.scatter_(-1, topk_idx, True)
        element_mask = group_mask.unsqueeze(-1).expand(B_, heads, Lq, G, group_size).reshape(B_, heads, Lq, G * group_size)
        valid = torch.zeros(B_, heads, 1, Lk, dtype=torch.bool, device=x.device)
        valid[..., :orig_Lk] = True
        element_mask = element_mask & valid
        scores = scores.masked_fill(~element_mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.permute(0, 1, 3, 2).contiguous().view(B_, self.num_heads * self.head_dim, H, W)
        out = self.proj(out)
        return out
