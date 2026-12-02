# -*- coding: utf-8 -*-
"""
梯度极性不变的结构张量与相干度计算（对应论文 3.2 节式 (2)）。

公式映射（式 (2)）：
  1. 先对重采样后的灰度图施加高斯平滑（标准差 σ_s ∈ {0.75, 1.0, 1.25}），经 Sobel 算子求一阶梯度 (I_x, I_y)；
  2. 对梯度乘积 (I_x^2, I_y^2, I_x I_y) 再施加同尺度二维高斯平滑聚合，得到局部二阶矩 (J_xx, J_yy, J_xy)；
  3. 计算：
       d = J_xx - J_yy,   r = sqrt(d^2 + 4 * J_xy^2 + ε_r)     (ε_r = 1e-8)
       c_s = clip(r / (J_xx + J_yy + ε_c), 0, 1)               (ε_c = 1e-6)
       Ω_s = [d / r,  2 * J_xy / r,  c_s] = [cos(2θ), sin(2θ), c_s]
     其中双倍角编码 (cos 2θ, sin 2θ) 对局部边缘明暗反转具有梯度极性不变性，c_s 表征方向一致性（相干度）。
"""

from __future__ import annotations

import torch
from torch.nn import functional as F


def make_gauss2d_kernel(sigma: float, channels: int = 1) -> torch.Tensor:
    """构造用于分组卷积的归一化二维高斯核，形状 [channels, 1, 2r+1, 2r+1]。"""
    radius = max(1, int(round(2.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k1 = torch.exp(-0.5 * (coords / max(sigma, 1e-3)).square())
    k1 = k1 / k1.sum()
    k2 = torch.outer(k1, k1)
    return k2.view(1, 1, 2 * radius + 1, 2 * radius + 1).repeat(channels, 1, 1, 1).contiguous()


def make_sobel2d_kernel(channels: int = 1) -> torch.Tensor:
    """构造归一化二维 Sobel 核（水平与垂直拼接），形状 [2*channels, 1, 3, 3]。"""
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=torch.float32,
    ) / 8.0
    ky = kx.T
    return torch.stack((kx, ky), dim=0)[:, None].repeat(channels, 1, 1, 1).contiguous()


def fast_sobel2d(x: torch.Tensor, k_sobel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """单次分组卷积同时计算 x 与 y 方向 Sobel 梯度，返回 (gx, gy)。"""
    c = x.shape[1]
    out = F.conv2d(x, k_sobel.to(device=x.device, dtype=x.dtype), padding=1, groups=c)
    return out[:, 0::2], out[:, 1::2]


def fast_blur2d(x: torch.Tensor, k_gauss: torch.Tensor) -> torch.Tensor:
    """分组二维高斯平滑。"""
    pad = k_gauss.shape[-1] // 2
    return F.conv2d(x, k_gauss.to(device=x.device, dtype=x.dtype), padding=pad, groups=x.shape[1])


@torch.no_grad()
def compute_structure_tensor_prior(
    image: torch.Tensor,
    hw: tuple[int, int],
    k_gauss1: torch.Tensor,
    k_gauss3: torch.Tensor,
    k_sobel1: torch.Tensor,
    eps_r: float = 1e-8,
    eps_c: float = 1e-6,
) -> torch.Tensor:
    """计算论文式 (2) 定义的 3 通道方向结构先验 Ω_s = [cos(2θ), sin(2θ), c_s]。

    Args:
        image: 输入图像 [B, C, H, W]（灰度或三通道复制灰度）。
        hw: 目标尺度网格尺寸 (H_s, W_s)。
        k_gauss1: 单通道高斯核（用于灰度预平滑）。
        k_gauss3: 3 通道高斯核（用于梯度乘积二阶矩局部聚合）。
        k_sobel1: 单通道 Sobel 核。

    Returns:
        omega_s: [B, 3, H_s, W_s]（无梯度物理先验）。
    """
    gray = image.float()
    if gray.shape[1] > 1:
        gray = gray.mean(dim=1, keepdim=True)
    if gray.shape[-2:] != hw:
        gray = F.interpolate(gray, size=hw, mode="bilinear", align_corners=False)

    # 1. 同尺度高斯预平滑 + Sobel 一阶梯度
    g_sm = fast_blur2d(gray, k_gauss1)
    ix, iy = fast_sobel2d(g_sm, k_sobel1)

    # 2. 对梯度乘积 (Ix^2, Iy^2, Ix*Iy) 施加同尺度二维高斯平滑聚合得到局部二阶矩
    j = fast_blur2d(torch.cat((ix * ix, iy * iy, ix * iy), dim=1), k_gauss3)
    jxx, jyy, jxy = j.split(1, dim=1)

    # 3. 论文式 (2)：相干度 c_s 与极性不变双倍角方向编码 (cos 2θ, sin 2θ)
    diff = jxx - jyy
    disc = (diff * diff + 4.0 * jxy * jxy + eps_r).sqrt()
    coherence = (disc / (jxx + jyy + eps_c)).clamp(0.0, 1.0)
    cos2t = diff / disc
    sin2t = (2.0 * jxy) / disc
    return torch.cat((cos2t, sin2t, coherence), dim=1).detach()
