"""Compact paper-style baselines adapted to the 12-band + 2-SAR temporal pilot.

These are lightweight local adaptations for fair same-split comparison under an
8 GB VRAM cap — NOT full-capacity reproductions of the original 4-season papers.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1),
        )

    def forward(self, x):
        return x + 0.1 * self.net(x)


class DSen2CRLite(nn.Module):
    """Compact DSen2-CR adaptation (Meraner et al., 2020): ResNet + long optical skip."""

    def __init__(self, width: int = 64, num_blocks: int = 8):
        super().__init__()
        # Input: masked observed (12) + SAR (2) + clear mask (1) = 15 channels
        self.head = nn.Sequential(nn.Conv2d(15, width, 3, padding=1), nn.ReLU(inplace=True))
        self.body = nn.Sequential(*(ResBlock(width) for _ in range(num_blocks)))
        self.tail = nn.Conv2d(width, 12, 3, padding=1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, observed, cloud, sar, context, valid, delta):
        inp = torch.cat((observed * (1 - cloud), sar, 1 - cloud), dim=1)
        h = self.body(self.head(inp))
        pred = (observed * (1 - cloud) + self.tail(h)).clamp(0, 1)
        return observed * (1 - cloud) + pred * cloud


class UnCRtainTSLite(nn.Module):
    """Compact UnCRtainTS-style temporal baseline (Ebel et al., 2023): L-TAE-like pooling + variance head."""

    def __init__(self, width: int = 48):
        super().__init__()
        # Per-frame encoder: 12 optical + 2 SAR + 1 valid + 1 delta = 16 ch
        self.enc = nn.Sequential(
            nn.Conv2d(16, width, 3, padding=1),
            nn.GroupNorm(4, width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(4, width),
            nn.GELU(),
        )
        self.q_proj = nn.Conv2d(width, width, 1)
        self.k_proj = nn.Conv2d(width, width, 1)
        self.scale = width ** -0.5
        self.dec = nn.Sequential(
            nn.Conv2d(width * 2, width, 3, padding=1),
            nn.GroupNorm(4, width),
            nn.GELU(),
            ResBlock(width),
            ResBlock(width),
            ResBlock(width),
        )
        self.mean_head = nn.Conv2d(width, 12, 1)
        self.var_head = nn.Sequential(nn.Conv2d(width, 1, 1), nn.Softplus())

    def forward(self, observed, cloud, sar, context, valid, delta, *, return_var: bool = False):
        b, t, _, h, w = context.shape
        q_in = torch.cat((observed * (1 - cloud), sar, 1 - cloud, torch.zeros_like(cloud)), dim=1)
        q_feat = self.enc(q_in)
        sar_rep = sar.unsqueeze(1).expand(-1, t, -1, -1, -1)
        gaps = delta[:, :, None, None, None].expand(-1, -1, 1, h, w)
        ctx_in = torch.cat((context * valid, sar_rep, valid, gaps), dim=2).reshape(b * t, 16, h, w)
        k_flat = self.enc(ctx_in)
        k_feat = k_flat.reshape(b, t, -1, h, w)
        q = self.q_proj(q_feat).unsqueeze(1)
        k = self.k_proj(k_flat).reshape(b, t, -1, h, w)
        attn_logits = (q * k).sum(dim=2, keepdim=True) * self.scale
        attn = torch.softmax(attn_logits.masked_fill(valid == 0, -1e4), dim=1) * valid
        attn = attn / attn.sum(dim=1, keepdim=True).clamp_min(1e-6)
        ctx_agg = (k_feat * attn).sum(dim=1)
        feat = self.dec(torch.cat((q_feat, ctx_agg), dim=1))
        pred = torch.sigmoid(self.mean_head(feat))
        out = observed * (1 - cloud) + pred * cloud
        if return_var:
            return out, self.var_head(feat) + 1e-4
        return out


class GLFCRLite(nn.Module):
    """Compact GLF-CR-style baseline (Xu et al., 2022): global bottleneck attention + local SAR-guided fusion."""

    def __init__(self, width: int = 32):
        super().__init__()
        self.opt_enc = nn.Sequential(
            nn.Conv2d(13, width, 3, padding=1), nn.GroupNorm(4, width), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(4, width), nn.GELU(),
        )
        self.sar_enc = nn.Sequential(
            nn.Conv2d(2, width, 3, padding=1), nn.GroupNorm(4, width), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(4, width), nn.GELU(),
        )
        # Local SAR-guided gating
        self.local_gate = nn.Sequential(nn.Conv2d(width * 2, width, 1), nn.GELU(), nn.Conv2d(width, width, 3, padding=1), nn.Sigmoid())
        # Global context attention at 1/8 scale (pooled K/V for low VRAM)
        self.down = nn.Sequential(nn.AvgPool2d(8), nn.Conv2d(width, width, 3, padding=1), nn.GELU())
        self.attn = nn.MultiheadAttention(width, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.fuse = nn.Sequential(
            nn.Conv2d(width * 2, width, 3, padding=1), nn.GroupNorm(4, width), nn.GELU(),
            ResBlock(width), ResBlock(width),
        )
        self.head = nn.Conv2d(width, 12, 1)

    def forward(self, observed, cloud, sar, context, valid, delta):
        fo = self.opt_enc(torch.cat((observed * (1 - cloud), 1 - cloud), dim=1))
        fs = self.sar_enc(sar)
        g = self.local_gate(torch.cat((fo, fs), dim=1))
        local_f = fo + g * fs
        dg = self.down(local_f)
        b, c, h8, w8 = dg.shape
        tok = dg.flatten(2).transpose(1, 2)
        tn = self.norm(tok)
        att, _ = self.attn(tn, tn, tn, need_weights=False)
        glob_f = F.interpolate((tok + att).transpose(1, 2).reshape(b, c, h8, w8), size=local_f.shape[-2:], mode='bilinear', align_corners=False)
        pred = torch.sigmoid(self.head(self.fuse(torch.cat((local_f, glob_f), dim=1))))
        return observed * (1 - cloud) + pred * cloud
