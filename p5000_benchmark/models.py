"""
Cloud removal architectures sized for 16GB NVIDIA Quadro P5000:
  1. OpticalUNet: Phase 2 optical-only baseline (13 -> 13)
  2. SAROptUNet: Phase 3 dual-stream SAR+Optical fusion U-Net (13+2 -> 13)
  3. ProposedSwinCGAN: Phase 3/4 hybrid Dual-Stream Cross-Modal Attention +
     Transformer Bottleneck + Uncertainty Head + PatchGAN Discriminator
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResConvBlock(nn.Module):
    """Residual 2x3x3 conv block with GroupNorm and SiLU."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        groups = min(8, out_ch)
        while out_ch % groups != 0 and groups > 1:
            groups -= 1
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, out_ch)
        self.act1 = nn.SiLU(inplace=True)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        self.act2 = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.norm1(self.conv1(x)))
        out = self.drop(out)
        out = self.norm2(self.conv2(out))
        return self.act2(out + self.skip(x))


class CrossModalAttentionFusion(nn.Module):
    """Spatially-adaptive SAR-to-Optical gated fusion block."""

    def __init__(self, channels: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.GroupNorm(min(8, channels), channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.Sigmoid(),
        )
        self.proj = nn.Conv2d(channels * 2, channels, 1, bias=False)

    def forward(self, f_opt: torch.Tensor, f_sar: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([f_opt, f_sar], dim=1)
        g = self.gate(cat)
        fused = f_opt + g * f_sar
        return fused + self.proj(cat) * 0.1


def _build_2d_sincos_pos_embed(h: int, w: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Create (1, H*W, dim) 2D sinusoidal positional embeddings without extra parameters."""
    half = dim // 2
    quarter = max(1, half // 2)
    omega = torch.arange(quarter, device=device, dtype=torch.float32) / max(1, quarter)
    omega = 1.0 / (10000.0 ** omega)

    y = torch.arange(h, device=device, dtype=torch.float32)
    x = torch.arange(w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing="ij")

    out_y = yy.reshape(-1, 1) * omega.reshape(1, -1)
    out_x = xx.reshape(-1, 1) * omega.reshape(1, -1)
    pos = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=1)
    if pos.shape[1] < dim:
        pos = F.pad(pos, (0, dim - pos.shape[1]))
    elif pos.shape[1] > dim:
        pos = pos[:, :dim]
    return pos.unsqueeze(0).to(dtype=dtype)


class TransformerBottleneck(nn.Module):
    """Lightweight multi-head self-attention bottleneck with 2D spatial positional encoding."""

    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.1, pos_scale_init: float = 1.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )
        self.pos_scale = nn.Parameter(torch.tensor(float(pos_scale_init)))
        self.pool_context = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
        pos = _build_2d_sincos_pos_embed(h, w, c, x.device, tokens.dtype)
        n1 = self.norm1(tokens + self.pos_scale * pos)
        context = n1
        if self.pool_context:
            # Preserve every query location. Share keys and values over 2x2 cells.
            grid = n1.transpose(1, 2).reshape(b, c, h, w)
            pooled = F.avg_pool2d(grid, 2, ceil_mode=True, count_include_pad=False)
            context = pooled.flatten(2).transpose(1, 2)
        attn_out, _ = self.attn(n1, context, context, need_weights=False)
        tokens = tokens + attn_out
        tokens = tokens + self.mlp(self.norm2(tokens))
        return tokens.transpose(1, 2).view(b, c, h, w)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention for sharper spectral-spatial reconstruction."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class OpticalUNet(nn.Module):
    """Phase 2 Baseline: Optical-only U-Net."""

    def __init__(self, opt_ch: int = 13, base_ch: int = 48):
        super().__init__()
        self.enc1 = ResConvBlock(opt_ch, base_ch)
        self.enc2 = ResConvBlock(base_ch, base_ch * 2)
        self.enc3 = ResConvBlock(base_ch * 2, base_ch * 4)
        self.bottleneck = ResConvBlock(base_ch * 4, base_ch * 8)

        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, 2, stride=2)
        self.dec3 = ResConvBlock(base_ch * 8, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec2 = ResConvBlock(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1 = ResConvBlock(base_ch * 2, base_ch)

        self.head = nn.Conv2d(base_ch, opt_ch, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, s2_cloudy: torch.Tensor, s1: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        e1 = self.enc1(s2_cloudy)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        pred = torch.clamp(s2_cloudy + self.head(d1), 0.0, 1.0)
        return pred, None


class SAROptUNet(nn.Module):
    """Phase 3 Multimodal Baseline: Dual-stream SAR + Optical U-Net."""

    def __init__(self, opt_ch: int = 13, sar_ch: int = 2, base_ch: int = 48):
        super().__init__()
        self.opt1 = ResConvBlock(opt_ch, base_ch)
        self.opt2 = ResConvBlock(base_ch, base_ch * 2)
        self.opt3 = ResConvBlock(base_ch * 2, base_ch * 4)

        self.sar1 = ResConvBlock(sar_ch, base_ch)
        self.sar2 = ResConvBlock(base_ch, base_ch * 2)
        self.sar3 = ResConvBlock(base_ch * 2, base_ch * 4)

        self.fuse1 = CrossModalAttentionFusion(base_ch)
        self.fuse2 = CrossModalAttentionFusion(base_ch * 2)
        self.fuse3 = CrossModalAttentionFusion(base_ch * 4)

        self.bottleneck = ResConvBlock(base_ch * 4, base_ch * 8)

        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, 2, stride=2)
        self.dec3 = ResConvBlock(base_ch * 8, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec2 = ResConvBlock(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1 = ResConvBlock(base_ch * 2, base_ch)

        self.head = nn.Conv2d(base_ch, opt_ch, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, s2_cloudy: torch.Tensor, s1: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        o1, r1 = self.opt1(s2_cloudy), self.sar1(s1)
        f1 = self.fuse1(o1, r1)

        o2, r2 = self.opt2(self.pool(o1)), self.sar2(self.pool(r1))
        f2 = self.fuse2(o2, r2)

        o3, r3 = self.opt3(self.pool(o2)), self.sar3(self.pool(r2))
        f3 = self.fuse3(o3, r3)

        b = self.bottleneck(self.pool(f3))

        d3 = self.dec3(torch.cat([self.up3(b), f3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), f2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), f1], dim=1))

        pred = torch.clamp(s2_cloudy + self.head(d1), 0.0, 1.0)
        return pred, None


class ProposedSwinCGAN(nn.Module):
    """
    Proposed Hybrid Architecture (Phase 3/4):
      - Dual-stream SAR + Optical encoders with Cross-Modal Attention Fusion
      - Multi-Head Transformer Bottleneck at 1/8th resolution (32x32 for 256x256 input)
      - Pixel-wise reconstruction + Aleatoric Uncertainty Map (log-variance)
    """

    def __init__(self, opt_ch: int = 13, sar_ch: int = 2, base_ch: int = 48):
        super().__init__()
        self.opt1 = ResConvBlock(opt_ch, base_ch)
        self.opt2 = ResConvBlock(base_ch, base_ch * 2)
        self.opt3 = ResConvBlock(base_ch * 2, base_ch * 4)

        self.sar1 = ResConvBlock(sar_ch, base_ch)
        self.sar2 = ResConvBlock(base_ch, base_ch * 2)
        self.sar3 = ResConvBlock(base_ch * 2, base_ch * 4)

        self.fuse1 = CrossModalAttentionFusion(base_ch)
        self.fuse2 = CrossModalAttentionFusion(base_ch * 2)
        self.fuse3 = CrossModalAttentionFusion(base_ch * 4)

        self.bottleneck_in = ResConvBlock(base_ch * 4, base_ch * 4, dropout=0.1)
        self.tx1 = TransformerBottleneck(base_ch * 4, num_heads=4, dropout=0.1)
        self.tx2 = TransformerBottleneck(base_ch * 4, num_heads=4, dropout=0.1)

        self.up3 = nn.ConvTranspose2d(base_ch * 4, base_ch * 4, 2, stride=2)
        self.dec3 = ResConvBlock(base_ch * 8, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec2 = ResConvBlock(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1 = ResConvBlock(base_ch * 2, base_ch)

        self.head_res = nn.Conv2d(base_ch, opt_ch, 1)
        nn.init.zeros_(self.head_res.weight)
        nn.init.zeros_(self.head_res.bias)
        self.head_unc = nn.Sequential(
            nn.Conv2d(base_ch, base_ch // 2, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(base_ch // 2, 1, 1),
            nn.Softplus(),
        )
        self.pool = nn.MaxPool2d(2)

    def forward(self, s2_cloudy: torch.Tensor, s1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        o1, r1 = self.opt1(s2_cloudy), self.sar1(s1)
        f1 = self.fuse1(o1, r1)

        o2, r2 = self.opt2(self.pool(o1)), self.sar2(self.pool(r1))
        f2 = self.fuse2(o2, r2)

        o3, r3 = self.opt3(self.pool(o2)), self.sar3(self.pool(r2))
        f3 = self.fuse3(o3, r3)

        b = self.bottleneck_in(self.pool(f3))
        b = self.tx2(self.tx1(b))

        d3 = self.dec3(torch.cat([self.up3(b), f3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), f2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), f1], dim=1))

        pred = torch.clamp(s2_cloudy + self.head_res(d1), 0.0, 1.0)
        uncertainty = self.head_unc(d1)
        return pred, uncertainty


class PatchDiscriminator(nn.Module):
    """Lightweight conditional PatchGAN discriminator for cGAN adversarial loss."""

    def __init__(self, in_ch: int = 13 + 2 + 13):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 64, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 1, 4, stride=1, padding=1),
        )

    def forward(self, s2_cloudy: torch.Tensor, s1: torch.Tensor, s2_target_or_pred: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([s2_cloudy, s1, s2_target_or_pred], dim=1))


class DSen2CR(nn.Module):
    """
    DSen2-CR (Meraner et al., ISPRS JPRS 2020):
    Deep residual network with SAR-Optical concatenation and long skip connection.
    """

    def __init__(self, opt_ch: int = 13, sar_ch: int = 2, feature_dim: int = 128, num_res: int = 8):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(opt_ch + sar_ch, feature_dim, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        blocks = []
        for _ in range(num_res):
            blocks.append(self._res_block(feature_dim))
        self.body = nn.Sequential(*blocks)
        self.tail = nn.Conv2d(feature_dim, opt_ch, 3, padding=1)

    @staticmethod
    def _res_block(dim: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1),
        )

    def forward(self, s2_cloudy: torch.Tensor, s1: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.head(torch.cat([s2_cloudy, s1], dim=1))
        for block in self.body:
            x = x + block(x) * 0.1
        pred = torch.clamp(s2_cloudy + self.tail(x), 0.0, 1.0)
        return pred, None


class SAROptCGAN(nn.Module):
    """
    SAR-Opt-cGAN (Grohnfeldt et al., IGARSS 2018):
    Conditional GAN generator with early SAR+Optical U-Net fusion.
    """

    def __init__(self, opt_ch: int = 13, sar_ch: int = 2, base_ch: int = 48):
        super().__init__()
        self.enc1 = ResConvBlock(opt_ch + sar_ch, base_ch)
        self.enc2 = ResConvBlock(base_ch, base_ch * 2)
        self.enc3 = ResConvBlock(base_ch * 2, base_ch * 4)
        self.bottleneck = ResConvBlock(base_ch * 4, base_ch * 8)

        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, 2, stride=2)
        self.dec3 = ResConvBlock(base_ch * 8, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec2 = ResConvBlock(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1 = ResConvBlock(base_ch * 2, base_ch)

        self.head = nn.Conv2d(base_ch, opt_ch, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, s2_cloudy: torch.Tensor, s1: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = torch.cat([s2_cloudy, s1], dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        pred = torch.clamp(torch.sigmoid(self.head(d1)), 0.0, 1.0)
        return pred, None


class SpAGAN(nn.Module):
    """
    SpA-GAN (Pan, 2020):
    Spatial Attention Network for cloud removal (SAR+Optical adaptation).
    """

    def __init__(self, opt_ch: int = 13, sar_ch: int = 2, dim: int = 64):
        super().__init__()
        self.in_conv = nn.Sequential(
            nn.Conv2d(opt_ch + sar_ch, dim, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.res1 = ResConvBlock(dim, dim)
        self.attn = nn.Sequential(
            nn.Conv2d(dim, dim // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 2, 1, 1),
            nn.Sigmoid(),
        )
        self.res2 = ResConvBlock(dim, dim)
        self.res3 = ResConvBlock(dim, dim)
        self.out_conv = nn.Conv2d(dim, opt_ch, 3, padding=1)

    def forward(self, s2_cloudy: torch.Tensor, s1: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        f = self.in_conv(torch.cat([s2_cloudy, s1], dim=1))
        f = self.res1(f)
        att = self.attn(f)
        f = self.res2(f * (1.0 + att))
        f = self.res3(f)
        pred = torch.clamp(s2_cloudy + self.out_conv(f), 0.0, 1.0)
        return pred, None


class ProposedSwinCGANV2(nn.Module):
    """
    Improved Hybrid Architecture (v2):
      - Dual-stream SAR + Optical encoders with Cross-Modal Attention Fusion
      - Transformer Bottleneck with learnable positional scale & zero dropout for deterministic fidelity
      - Squeeze-and-Excitation (SE) channel attention in decoder stages (boosts SSIM & SAM)
      - Straight-through [0, 1] clamp on residual output (prevents dead gradients on bright clouds)
      - Preserved Aleatoric Uncertainty Head
    """

    def __init__(self, opt_ch: int = 13, sar_ch: int = 2, base_ch: int = 48):
        super().__init__()
        self.opt1 = ResConvBlock(opt_ch, base_ch)
        self.opt2 = ResConvBlock(base_ch, base_ch * 2)
        self.opt3 = ResConvBlock(base_ch * 2, base_ch * 4)

        self.sar1 = ResConvBlock(sar_ch, base_ch)
        self.sar2 = ResConvBlock(base_ch, base_ch * 2)
        self.sar3 = ResConvBlock(base_ch * 2, base_ch * 4)

        self.fuse1 = CrossModalAttentionFusion(base_ch)
        self.fuse2 = CrossModalAttentionFusion(base_ch * 2)
        self.fuse3 = CrossModalAttentionFusion(base_ch * 4)

        self.bottleneck_in = ResConvBlock(base_ch * 4, base_ch * 4, dropout=0.0)
        self.tx1 = TransformerBottleneck(base_ch * 4, num_heads=4, dropout=0.0, pos_scale_init=0.1)
        self.tx2 = TransformerBottleneck(base_ch * 4, num_heads=4, dropout=0.0, pos_scale_init=0.1)

        self.up3 = nn.ConvTranspose2d(base_ch * 4, base_ch * 4, 2, stride=2)
        self.dec3 = nn.Sequential(ResConvBlock(base_ch * 8, base_ch * 4), SEBlock(base_ch * 4))
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec2 = nn.Sequential(ResConvBlock(base_ch * 4, base_ch * 2), SEBlock(base_ch * 2))
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1 = nn.Sequential(ResConvBlock(base_ch * 2, base_ch), SEBlock(base_ch))

        self.head_res = nn.Conv2d(base_ch, opt_ch, 1)
        nn.init.zeros_(self.head_res.weight)
        nn.init.zeros_(self.head_res.bias)
        self.head_unc = nn.Sequential(
            nn.Conv2d(base_ch, base_ch // 2, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(base_ch // 2, 1, 1),
            nn.Softplus(),
        )
        self.pool = nn.MaxPool2d(2)

    def forward(self, s2_cloudy: torch.Tensor, s1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        o1, r1 = self.opt1(s2_cloudy), self.sar1(s1)
        f1 = self.fuse1(o1, r1)

        o2, r2 = self.opt2(self.pool(o1)), self.sar2(self.pool(r1))
        f2 = self.fuse2(o2, r2)

        o3, r3 = self.opt3(self.pool(o2)), self.sar3(self.pool(r2))
        f3 = self.fuse3(o3, r3)

        d1 = self._decode(f1, f2, f3)
        raw = s2_cloudy + self.head_res(d1)
        pred = raw + (torch.clamp(raw, 0.0, 1.0) - raw).detach()
        uncertainty = self.head_unc(d1)
        return pred, uncertainty

    def _decode(self, f1, f2, f3):
        b = self.bottleneck_in(self.pool(f3))
        b = self.tx2(self.tx1(b))
        d3 = self.dec3(torch.cat([self.up3(b), f3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), f2], dim=1))
        return self.dec1(torch.cat([self.up1(d2), f1], dim=1))


class CloudGatedV4(ProposedSwinCGANV2):
    """Learn correction strength from optical input and filter SAR detail locally."""

    def __init__(self, base_ch: int = 48):
        super().__init__(base_ch=base_ch)
        self.detail_gate = nn.Sequential(
            nn.Conv2d(4, 12, 3, padding=1), nn.SiLU(),
            nn.Conv2d(12, 2, 1), nn.Sigmoid(),
        )
        self.change_logits = nn.Sequential(
            nn.Conv2d(base_ch + 13, 16, 1), nn.SiLU(),
            nn.Conv2d(16, 1, 3, padding=1),
        )

    def forward(self, s2_cloudy, s1, *, return_logits=False):
        local = F.avg_pool2d(s1, 3, stride=1, padding=1, count_include_pad=False)
        detail = s1 - local
        retain = self.detail_gate(torch.cat([local, detail.abs()], dim=1))
        radar = local + retain * detail

        optical = self.opt1(s2_cloudy)
        logits = self.change_logits(torch.cat([optical, s2_cloudy], dim=1))
        change = logits.sigmoid()
        # Keep a correction path open even for missed clouds and dark shadows.
        strength = 0.1 + 0.9 * change
        r1 = self.sar1(radar)
        f1 = self.fuse1(optical, r1 * strength)
        o2, r2 = self.opt2(self.pool(optical)), self.sar2(self.pool(r1))
        strength2 = F.avg_pool2d(strength, 2)
        f2 = self.fuse2(o2, r2 * strength2)
        o3, r3 = self.opt3(self.pool(o2)), self.sar3(self.pool(r2))
        f3 = self.fuse3(o3, r3 * F.avg_pool2d(strength2, 2))
        features = self._decode(f1, f2, f3)
        raw = s2_cloudy + strength * self.head_res(features)
        pred = raw + (raw.clamp(0, 1) - raw).detach()
        error = self.head_unc(features)
        if return_logits:
            return pred, error, logits
        return pred, error


class CloudGatedV5(CloudGatedV4):
    """V4 with reduced spatial context in both global attention blocks."""

    def __init__(self, base_ch: int = 48):
        super().__init__(base_ch=base_ch)
        self.tx1.pool_context = True
        self.tx2.pool_context = True


def build_model(name: str, base_ch: int = 48) -> nn.Module:
    if name == "cloud_gated_v5":
        return CloudGatedV5(base_ch=base_ch)
    if name == "cloud_gated_v4":
        return CloudGatedV4(base_ch=base_ch)
    if name == "optical_unet":
        return OpticalUNet(base_ch=base_ch)
    if name == "sar_opt_unet":
        return SAROptUNet(base_ch=base_ch)
    if name == "dsen2_cr":
        return DSen2CR(feature_dim=min(128, base_ch * 2))
    if name == "sar_opt_cgan":
        return SAROptCGAN(base_ch=base_ch)
    if name == "spa_gan":
        return SpAGAN(dim=max(48, base_ch))
    if name == "proposed_swin_cgan":
        return ProposedSwinCGAN(base_ch=base_ch)
    if name in {"proposed_swin_cgan_v2", "proposed_swin_cgan_v3"}:
        return ProposedSwinCGANV2(base_ch=base_ch)
    raise ValueError(f"Unknown model name: {name}")
