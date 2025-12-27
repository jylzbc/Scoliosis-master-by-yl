import torch
import torch.nn.functional as F
import math

class CharbonnierLoss(torch.nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps
    def forward(self, pred, target):
        return torch.mean(torch.sqrt((pred - target)**2 + self.eps))

def cosine_paf_loss(pred_paf, gt_paf, eps=1e-6):
    # pred/gt: [N, C, H, W]
    assert pred_paf.shape == gt_paf.shape, f"pred {pred_paf.shape} vs gt {gt_paf.shape}"
    N, C, H, W = pred_paf.shape

    if C % 2 != 0:
        return F.mse_loss(pred_paf, gt_paf)

    pred = pred_paf.view(N, C//2, 2, H, W)
    gt   = gt_paf.view(N, C//2, 2, H, W)
    pred_norm = torch.clamp(torch.linalg.norm(pred, dim=2, keepdim=True), min=eps)
    gt_norm   = torch.clamp(torch.linalg.norm(gt,   dim=2, keepdim=True), min=eps)
    pred_u = pred / pred_norm
    gt_u   = gt   / gt_norm
    cos = (pred_u * gt_u).sum(dim=2)    
    w = gt_norm.squeeze(2)             
    loss = (1.0 - cos) * w
    return loss.sum() / (w.sum() + eps)

class UncertaintyWeight(torch.nn.Module):
    def __init__(self, num_tasks=2):
        super().__init__()
        self.log_vars = torch.nn.Parameter(torch.zeros(num_tasks))
    def forward(self, *losses):
        if len(losses) == 1 and isinstance(losses[0], (list, tuple)):
            losses = losses[0]
        assert len(losses) == len(self.log_vars), \
            f"got {len(losses)} losses, expect {len(self.log_vars)}"
        total = 0.0
        for i, L in enumerate(losses):
            w = torch.exp(-self.log_vars[i])
            total = total + (w * L + self.log_vars[i])
        return total
    
def heatmap_kl_loss(pred, target, tau=1.0, eps=1e-8):  
    N, C, H, W = pred.shape
    p = F.softmax((pred / max(tau, 1e-6)).view(N, C, -1), dim=-1)
    q = target.view(N, C, -1)
    q = q / (q.sum(dim=-1, keepdim=True) + eps)
    kl = (q * (torch.log(q + eps) - torch.log(p + eps))).sum(dim=-1)  # [N, C]
    return kl.mean()

def soft_argmax_2d(hm, beta=120.0, eps=1e-8):  
    N, C, H, W = hm.shape
    y = torch.linspace(0, 1, H, device=hm.device).view(1,1,H,1).expand(N,C,H,W)
    x = torch.linspace(0, 1, W, device=hm.device).view(1,1,1,W).expand(N,C,H,W)
    p = F.softmax(hm.view(N, C, -1) * beta, dim=-1).view(N, C, H, W)
    x_exp = (p * x).sum(dim=(2,3))
    y_exp = (p * y).sum(dim=(2,3))
    return torch.stack([x_exp, y_exp], dim=-1)  # [N, C, 2]

def bending_energy_loss(coords, idx_order=None):
    N, C, _ = coords.shape
    if idx_order is None:
        y = coords[..., 1]  # [N, C]
        idx_order = torch.argsort(y, dim=1)  # [N, C]
        bend_all = []
        for n in range(N):
            c = coords[n, idx_order[n], :]       # [C, 2]
            if c.size(0) < 3:
                continue
            d1 = c[1:-1] - c[:-2]
            d2 = c[2:]   - c[1:-1]
            bend = (d2 - d1).pow(2).sum(dim=-1)  # [C-2]
            bend_all.append(bend.mean())
        if len(bend_all) == 0:
            return coords.sum()*0.0
        return torch.stack(bend_all, dim=0).mean()
    else:
        if not torch.is_tensor(idx_order):
            idx_order = torch.tensor(idx_order, device=coords.device, dtype=torch.long)
        c = coords[:, idx_order, :]              # [N, K, 2]
        if c.size(1) < 3:
            return coords.sum()*0.0
        d1 = c[:, 1:-1, :] - c[:, :-2, :]
        d2 = c[:, 2:,   :] - c[:, 1:-1, :]
        bend = (d2 - d1).pow(2).sum(dim=-1)      # [N, K-2]
        return bend.mean()
    
def pcm_adaptive_mse(pred_pcm: torch.Tensor, gt_pcm: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    with torch.no_grad():
        resid = (pred_pcm - gt_pcm).abs()
        w = resid.pow(gamma)
    return (w * (pred_pcm - gt_pcm).pow(2)).mean()

def flip_self_consistency_l1(out_pcm: torch.Tensor, channel_map=None) -> torch.Tensor:
    target = torch.flip(out_pcm.detach(), dims=[3])  # flip W dim
    if channel_map is not None:
        if not torch.is_tensor(channel_map):
            channel_map = torch.tensor(channel_map, device=out_pcm.device, dtype=torch.long)
        target = target.index_select(dim=1, index=channel_map)
    target_unflipped = torch.flip(target, dims=[3])
    return F.l1_loss(out_pcm, target_unflipped)

def angular_huber_paf_loss(pred_paf, gt_paf, delta=0.1, eps=1e-6):
    if pred_paf.shape != gt_paf.shape:
        return F.mse_loss(pred_paf, gt_paf)
    N, C, H, W = pred_paf.shape
    if C % 2 != 0:
        return F.mse_loss(pred_paf, gt_paf)
    K = C // 2
    pred = pred_paf.view(N, K, 2, H, W)
    gt   = gt_paf.view(N, K, 2, H, W)
    th_pred = torch.atan2(pred[:, :, 1], pred[:, :, 0])
    th_gt   = torch.atan2(gt[:,   :, 1], gt[:,   :, 0])
    dth = th_pred - th_gt
    dth = (dth + math.pi) % (2*math.pi) - math.pi
    abs_dth = dth.abs()
    delta = max(float(delta), 1e-12)
    small = (abs_dth < delta).float()
    loss = small * 0.5 * (abs_dth / delta)**2 + (1 - small) * (abs_dth - 0.5*delta)
    w = torch.sqrt((gt[:, :, 0]**2 + gt[:, :, 1]**2) + eps)
    w_sum = w.sum()
    if w_sum.item() > 0:
        return (loss * w).sum() / (w_sum + eps)
    else:
        return loss.mean()
    
def _sobel_kernels(device):
    kx = torch.tensor([[-1, 0, 1],
                       [-2, 0, 2],
                       [-1, 0, 1]], dtype=torch.float32, device=device).view(1,1,3,3) / 8.0
    ky = torch.tensor([[-1,-2,-1],
                       [ 0, 0, 0],
                       [ 1, 2, 1]], dtype=torch.float32, device=device).view(1,1,3,3) / 8.0
    return kx, ky

def paf_div_curl_regularizer(pred_paf, gt_paf=None, alpha=1.0, beta=1.0, eps=1e-6):
    N, C, H, W = pred_paf.shape
    if (C % 2 != 0) or (gt_paf is not None and pred_paf.shape != gt_paf.shape):
        if gt_paf is not None and pred_paf.shape == gt_paf.shape:
            return F.mse_loss(pred_paf, gt_paf)
        return pred_paf.new_zeros(())
    K = C // 2
    device = pred_paf.device
    kx, ky = _sobel_kernels(device)
    u = pred_paf[:, 0::2, :, :]
    v = pred_paf[:, 1::2, :, :]
    def dx(x): return F.conv2d(x, kx.expand(x.size(1),1,3,3), padding=1, groups=x.size(1))
    def dy(x): return F.conv2d(x, ky.expand(x.size(1),1,3,3), padding=1, groups=x.size(1))
    du_dx = dx(u); du_dy = dy(u)
    dv_dx = dx(v); dv_dy = dy(v)
    div  = du_dx + dv_dy
    curl = dv_dx - du_dy
    reg = alpha * (div**2) + beta * (curl**2)
    if gt_paf is not None:
        w = torch.sqrt((gt_paf[:, 0::2, :, :]**2 + gt_paf[:, 1::2, :, :]**2) + eps)
        reg = reg * (w / (w.max(dim=(2,3), keepdim=True).values + eps))
    return reg.mean()

