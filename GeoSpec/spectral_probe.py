# -*- coding: utf-8 -*-
"""
二维实数快速傅里叶变换（2D rFFT）频谱双探针（对应论文 3.3 节式 (5)-(6)）。

注：2D rFFT 作用于解码器全分辨率特征图 F 的【特征空间频率】（区分于超声探头的物理声学频率）。

公式映射：
  - 式 (5)：软低通与软高通径向滤波器（默认初值 t_L = 0.20, t_H = 0.45, 温度 T = 0.05）：
      M_L(ρ) = σ((t_L - ρ) / T),   M_H(ρ) = σ((ρ - t_H) / T)
    两路频谱经中频残差 M_mid = clip(1 - M_L - M_H, 0, 1) 加权补充后逆变换回空间域；
    高频分支进一步融合沿局部轮廓标架的法向/切向方向导数以抑制各向同性散斑。
  - 式 (6)：两路探针输出空间域预测概率 P_L、P_H 的绝对频谱分歧度：
      U_freq = |P_L - P_H|
"""

from __future__ import annotations

import math
import torch
from torch import nn

from .structure_tensor import fast_sobel2d, make_sobel2d_kernel


def _gn(channels: int) -> nn.GroupNorm:
    groups = 8 if channels % 8 == 0 else (4 if channels % 4 == 0 else 1)
    return nn.GroupNorm(groups, channels)


class DirectionalDualProbe(nn.Module):
    """2D rFFT 软高低通频谱双探针与绝对频谱分歧度 U_freq 计算器。"""

    def __init__(
        self,
        channels: int,
        *,
        init_low_cut: float = 0.20,
        init_high_cut: float = 0.45,
        cut_temperature: float = 0.05,
    ):
        super().__init__()
        self.cut_temperature = float(cut_temperature)
        self.raw_low_cut = nn.Parameter(torch.tensor(self._inv_sig((init_low_cut - 0.05) / 0.50)))
        self.raw_gap_cut = nn.Parameter(
            torch.tensor(self._inv_sig((max(0.06, init_high_cut - init_low_cut) - 0.05) / 0.50))
        )
        # 中频残差补充系数（分别补充至低频与高频通路）
        self.raw_mid_to_low = nn.Parameter(torch.tensor(0.0))
        self.raw_mid_to_high = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("k_sobel_c", make_sobel2d_kernel(channels), persistent=False)

        hid = max(32, channels)
        # 低频探针预测头：输出空间域对数几率
        self.low_head = nn.Sequential(
            nn.Conv2d(channels, hid, kernel_size=3, padding=1, bias=False),
            _gn(hid),
            nn.SiLU(inplace=True),
            nn.Conv2d(hid, 1, kernel_size=1),
        )
        # 高频方向增强投影 + 高频探针预测头
        self.high_dir_proj = nn.Sequential(
            nn.Conv2d(channels * 3, hid, kernel_size=1, bias=False),
            _gn(hid),
            nn.SiLU(inplace=True),
        )
        self.high_head = nn.Sequential(
            nn.Conv2d(hid, hid, kernel_size=3, padding=1, bias=False),
            _gn(hid),
            nn.SiLU(inplace=True),
            nn.Conv2d(hid, 1, kernel_size=1),
        )
        self._rad_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}

    @staticmethod
    def _inv_sig(x: float) -> float:
        x = min(max(float(x), 1e-4), 1.0 - 1e-4)
        return math.log(x / (1.0 - x))

    def _radial_grid(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        """缓存归一化频域径向频率网格 ρ ∈ [0, 1]。"""
        key = (h, w, device)
        if key not in self._rad_cache:
            fy = torch.fft.fftfreq(h, d=1.0, device=device).view(1, 1, h, 1)
            fx = torch.fft.rfftfreq(w, d=1.0, device=device).view(1, 1, 1, w // 2 + 1)
            rad = (fx * fx + fy * fy).sqrt()
            self._rad_cache[key] = rad / rad.max().clamp_min(1e-6)
        return self._rad_cache[key]

    def _soft_bands(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """论文式 (5)：2D rFFT 软高低通频带分解与中频残差补充。"""
        _, _, h, w = feat.shape
        with torch.autocast(feat.device.type, enabled=False):
            rad = self._radial_grid(h, w, feat.device)
            t_low = 0.05 + 0.50 * torch.sigmoid(self.raw_low_cut)
            t_high = (t_low + 0.05 + 0.50 * torch.sigmoid(self.raw_gap_cut)).clamp(max=0.95)
            temp = max(self.cut_temperature, 1e-3)

            m_low = torch.sigmoid((t_low - rad) / temp)
            m_high = torch.sigmoid((rad - t_high) / temp)
            m_mid = (1.0 - m_low - m_high).clamp(0.0, 1.0)
            w_ml = torch.sigmoid(self.raw_mid_to_low)
            w_mh = torch.sigmoid(self.raw_mid_to_high)

            xf = torch.fft.rfft2(feat.float(), norm="ortho")
            both = torch.fft.irfft2(
                torch.cat((xf * (m_low + w_ml * m_mid), xf * (m_high + w_mh * m_mid)), dim=1),
                s=(h, w),
                norm="ortho",
            ).to(feat.dtype)
            low_f, high_f = both.chunk(2, dim=1)
        return low_f, high_f

    def forward(self, feat: torch.Tensor, normal: torch.Tensor) -> dict[str, torch.Tensor]:
        """计算双频谱探针预测与绝对频谱分歧度 U_freq（论文式 (6)）。"""
        low_f, high_f = self._soft_bands(feat)
        # 沿局部轮廓标架计算法向与切向方向导数，抑制各向同性散斑
        gx, gy = fast_sobel2d(high_f, self.k_sobel_c)
        nx, ny = normal.split(1, dim=1)
        grad_n = (nx * gx + ny * gy).to(feat.dtype)
        grad_t = (-ny * gx + nx * gy).to(feat.dtype)
        high_enh = self.high_dir_proj(torch.cat((high_f, grad_n, grad_t), dim=1))

        low_logits = self.low_head(low_f).float()
        high_logits = self.high_head(high_enh).float()
        p_l, p_h = low_logits.sigmoid(), high_logits.sigmoid()
        return {
            "low_logits": low_logits,
            "high_logits": high_logits,
            "u_freq": (p_l - p_h).abs(),  # 论文式 (6)：U_freq = |P_L - P_H|
            "s_freq": p_l - p_h,
        }
