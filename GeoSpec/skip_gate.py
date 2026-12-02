# -*- coding: utf-8 -*-
"""
多尺度方向结构门控 SkipGate（对应论文 3.2 节式 (3)）。

公式映射（式 (3)）：
  1. 融合编码特征 E_s、对齐解码特征 D_s、梯度截断辅助粗概率 p_s = sg(σ(z_s)) 及结构先验 Ω_s；
  2. 经 1×1 卷积（GroupNorm + SiLU）降维后并行输入 1×5 与 5×1 深度可分离正交条带卷积，
     分别捕获横向背景组织界面与纵向声影柱特征；
  3. 经 1×1 融合与 tanh 映射生成调制响应 ΔG_s，按式 (3) 执行零初始化恒等残差门控：
       E_tilde_s = E_s ⊙ (1 + tanh(α_s) ⊙ ΔG_s),   α_s(0) = 0
     第 0 步 α_s = 0 严格保证 E_tilde_s = E_s，不扰动预训练骨干初始前向输出。
"""

from __future__ import annotations

import torch
from torch import nn

from .structure_tensor import (
    compute_structure_tensor_prior,
    make_gauss2d_kernel,
    make_sobel2d_kernel,
)


class DirectionalSkipGate(nn.Module):
    """零初始化多尺度方向结构门控（SkipGate，部署于 1/8、1/4、1/2 三个尺度）。"""

    def __init__(self, skip_ch: int, dec_ch: int, mid_ch: int = 24, sigma: float = 1.0):
        super().__init__()
        if mid_ch % 8 != 0:
            raise ValueError(f"mid_ch ({mid_ch}) 必须能被 GroupNorm 分组数 8 整除。")

        self.register_buffer("k_gauss1", make_gauss2d_kernel(sigma, 1), persistent=False)
        self.register_buffer("k_gauss3", make_gauss2d_kernel(sigma, 3), persistent=False)
        self.register_buffer("k_sobel1", make_sobel2d_kernel(1), persistent=False)

        # 辅助深监督粗概率头（推理期仍用于提供 p_s 引导，训练期额外接受深监督 L_ds）
        self.ds_head = nn.Conv2d(dec_ch, 1, kernel_size=1)

        # 融合特征 1×1 卷积降维（GroupNorm + SiLU 激活）
        self.in_proj = nn.Sequential(
            nn.Conv2d(skip_ch + dec_ch + 4, mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(8, mid_ch),
            nn.SiLU(inplace=True),
        )
        # 横向 1×5 深度可分离条带卷积（捕获横向背景组织/包膜界面）
        self.strip_h = nn.Sequential(
            nn.Conv2d(mid_ch, mid_ch, kernel_size=(1, 5), padding=(0, 2), groups=mid_ch, bias=False),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(8, mid_ch),
            nn.SiLU(inplace=True),
        )
        # 纵向 5×1 深度可分离条带卷积（捕获沿超声声束方向的纵向声影柱）
        self.strip_v = nn.Sequential(
            nn.Conv2d(mid_ch, mid_ch, kernel_size=(5, 1), padding=(2, 0), groups=mid_ch, bias=False),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(8, mid_ch),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(mid_ch * 2, mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(8, mid_ch),
            nn.SiLU(inplace=True),
        )
        self.delta_head = nn.Conv2d(mid_ch, skip_ch, kernel_size=1, bias=True)

        # 论文式 (3)：通道级缩放门控 α_s 严格零初始化，确保第 0 步恒等映射
        self.alpha = nn.Parameter(torch.zeros(1, skip_ch, 1, 1))

    def forward(
        self,
        image: torch.Tensor,
        skip_feat: torch.Tensor,
        dec_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """前向门控计算。

        Args:
            image: 原始输入图像 [B, C_in, H, W]。
            skip_feat: 编码端跳跃特征 E_s [B, skip_ch, H_s, W_s]（对 Swin-T 1/2 尺度则为解码自过滤特征）。
            dec_feat: 对齐后的解码特征 D_s [B, dec_ch, H_s, W_s]。

        Returns:
            gated: 门控后特征 E_tilde_s [B, skip_ch, H_s, W_s]。
            z_s: 辅助深监督对数几率 [B, 1, H_s, W_s]（float32）。
        """
        z_s = self.ds_head(dec_feat).float()
        p_s = z_s.detach().sigmoid().to(skip_feat.dtype)
        omega_s = compute_structure_tensor_prior(
            image, skip_feat.shape[-2:], self.k_gauss1, self.k_gauss3, self.k_sobel1
        ).to(skip_feat.dtype)

        h = self.in_proj(torch.cat((skip_feat, dec_feat, p_s, omega_s), dim=1))
        h = self.fuse(torch.cat((self.strip_h(h), self.strip_v(h)), dim=1))
        delta_g = self.delta_head(h).tanh()

        # 论文式 (3)：E_tilde_s = E_s ⊙ (1 + tanh(α_s) ⊙ ΔG_s)
        gated = skip_feat * (1.0 + self.alpha.tanh() * delta_g)
        return gated, z_s
