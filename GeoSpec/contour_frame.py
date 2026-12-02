# -*- coding: utf-8 -*-
"""
轻量双源局部轮廓标架 (n, t)（对应论文 3.3 节式 (4)）。

公式映射（式 (4)）：
  - 粗语义法向 n_0：对粗前景裕度 m_0 施加 σ=2.0 高斯平滑后经 Sigmoid 求 Sobel 梯度并归一化；
  - 物理边缘法向 n_I：提取全分辨率图像结构张量主特征向量，并通过内积非负符号对齐至 n_0 以消除 180° 轴向歧义；
  - 双源融合：
      λ_I = 0.45 * σ(η) * c,     v = (1 - λ_I) * n_0 + λ_I * n_I
      n = v / (||v||_2 + 1e-6) = [n_x, n_y]^T,     t = [-n_y, n_x]^T
  - 平坦梯度退化：当语义梯度趋零 (n_0 -> 0) 时，内积非负判定保留默认主特征向量方向，
    融合分子自然退化为由图像物理法向 λ_I * n_I 主导；分母常数 1e-6 仅在 ||v||_2 同时趋零时防除零奇异。
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .structure_tensor import fast_blur2d, fast_sobel2d, make_gauss2d_kernel, make_sobel2d_kernel


class DualSourceContourFrame(nn.Module):
    """轻量双源局部轮廓标架（仅含单个可学习融合标量 η，无需密集方向场回归网络）。"""

    def __init__(self, normal_sigma: float = 2.0, band_sigma_logit: float = 3.0):
        super().__init__()
        self.band_sigma_logit = float(band_sigma_logit)
        self.register_buffer("k_norm1", make_gauss2d_kernel(normal_sigma, 1), persistent=False)
        self.register_buffer("k_tens3", make_gauss2d_kernel(max(0.75, normal_sigma), 3), persistent=False)
        self.register_buffer("k_sobel1", make_sobel2d_kernel(1), persistent=False)
        # 唯一可学习标量 η（经 0.45 * sigmoid(η) 将图像法向上限钳制在 0.45，保证语义法向占主导）
        self.raw_img_weight = nn.Parameter(torch.tensor(-0.5, dtype=torch.float32))

    def forward(
        self, image: torch.Tensor, margin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """构建全分辨率局部轮廓正交标架。

        Args:
            image: 输入图像 [B, C, H, W]。
            margin: 粗前景置信裕度 m_0 = Z_0[:, 1:2] - Z_0[:, 0:1]，形状 [B, 1, H, W]。

        Returns:
            weighted_normal: 可靠度加权法向 [B, 2, H, W]（进入 DRV 后再做单位化）。
            z_mag: 平滑裕度梯度幅值 [B, 1, H, W]。
            soft_band: 软边界带权重 [B, 1, H, W]。
            coherence: 全分辨率结构相干度 c [B, 1, H, W]。
        """
        hw = margin.shape[-2:]
        with torch.autocast(margin.device.type, enabled=False):
            # 1. 粗语义法向 n_0（指向病灶内部）
            z = margin.float()
            z_sm = fast_blur2d(z, self.k_norm1)
            p_sm = z_sm.sigmoid()
            px, py = fast_sobel2d(p_sm, self.k_sobel1)
            p_inv = torch.rsqrt(px * px + py * py + 1e-6)
            p_nx, p_ny = px * p_inv, py * p_inv

            # 2. 全分辨率图像结构张量主特征向量 n_I
            gray = image.float().mean(dim=1, keepdim=True)
            if gray.shape[-2:] != hw:
                gray = F.interpolate(gray, size=hw, mode="bilinear", align_corners=False)
            ix, iy = fast_sobel2d(fast_blur2d(gray, self.k_norm1), self.k_sobel1)
            j = fast_blur2d(torch.cat((ix * ix, iy * iy, ix * iy), dim=1), self.k_tens3)
            jxx, jyy, jxy = j.split(1, dim=1)
            diff = jxx - jyy
            disc = (diff * diff + 4.0 * jxy * jxy + 1e-8).sqrt()
            coherence = (disc / (jxx + jyy + 1e-5)).clamp(0.0, 1.0)
            theta = 0.5 * torch.atan2(2.0 * jxy, diff + 1e-8)
            ix_n, iy_n = theta.cos(), theta.sin()

            # 内积非负符号对齐：消除 180° 轴向极性歧义
            sign = torch.where((ix_n * p_nx + iy_n * p_ny) >= 0.0, 1.0, -1.0)
            ix_n, iy_n = ix_n * sign, iy_n * sign

            # 3. 论文式 (4)：置信度门控双源融合与归一化
            w_img = 0.45 * torch.sigmoid(self.raw_img_weight) * coherence
            nx_raw = (1.0 - w_img) * p_nx + w_img * ix_n
            ny_raw = (1.0 - w_img) * p_ny + w_img * iy_n
            n_inv = torch.rsqrt(nx_raw * nx_raw + ny_raw * ny_raw + 1e-6)

            zx, zy = fast_sobel2d(z_sm, self.k_sobel1)
            z_mag = (zx * zx + zy * zy + 1e-4).sqrt()
            reliability = (z_mag * 2.0).tanh()
            normal = torch.cat((nx_raw * n_inv, ny_raw * n_inv), dim=1) * reliability
            soft_band = (-z_sm * z_sm / (2.0 * self.band_sigma_logit ** 2)).exp()
        return normal, z_mag, soft_band.detach(), coherence.detach()
