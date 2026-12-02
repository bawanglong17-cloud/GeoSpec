# -*- coding: utf-8 -*-
"""
GeoSpec 即插即用骨干挂载器（对应论文 3.1 节式 (1)）。

公式映射（式 (1)）：
  Z = Z_0 + [0, Δ],   p_fg = σ(m_0 + Δ)
  其中 Z_0 为骨干输出的粗分割对数几率，m_0 = Z_0[:, 1:2] - Z_0[:, 0:1] 为前景置信裕度，
  Δ 为 DRV 预测的有符号修正残差。

核心特性：
  1. 支持 ResNet34-UNet、Swin-T-UNet 与 RWKV-UNet-B 三类异构 U 形骨干；
  2. 第 0 步严格恒等映射（α_s(0) = 0，corr_head[-1] 权重与偏置置零），使初始输出与原骨干逐像素一致；
  3. 提供 10× 插件差分学习率参数分组接口 get_param_groups(base_lr, plugin_lr_mult=10.0)。
"""

from __future__ import annotations

import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .contour_frame import DualSourceContourFrame
from .drv import SIDE_POINTS, DualRiskVerifier
from .skip_gate import DirectionalSkipGate
from .spectral_probe import DirectionalDualProbe


class GeoSpecWrapper(nn.Module):
    """将 GeoSpec（三级 SkipGate + 末端 DRV）即插即用挂载于任意 U 形分割骨干。"""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        skip_channel_pairs: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
        terminal_channels: int,
        use_skipgate: bool = True,
        use_drv: bool = True,
        pool_mode: str = "dual",
        use_area_gate: bool = True,
        risk_source: str = "ufreq",
        init_low_cut: float = 0.20,
        init_high_cut: float = 0.45,
        cut_temperature: float = 0.05,
        quota_per_pool: int = SIDE_POINTS,
        head_chunk: int = 1,
    ):
        super().__init__()
        self.backbone = backbone
        self.use_skipgate = bool(use_skipgate)
        self.use_drv = bool(use_drv)
        self.risk_source = risk_source
        self.head_chunk = max(1, int(head_chunk))

        # 独立隔离随机种子，确保挂载插件不改变骨干权重初始化状态
        with torch.random.fork_rng(devices=[]):
            self.skip_gate_8 = DirectionalSkipGate(*skip_channel_pairs[0], mid_ch=32, sigma=0.75)
            self.skip_gate_4 = DirectionalSkipGate(*skip_channel_pairs[1], mid_ch=24, sigma=1.0)
            self.skip_gate_2 = DirectionalSkipGate(*skip_channel_pairs[2], mid_ch=24, sigma=1.25)
            self.frame = DualSourceContourFrame(normal_sigma=2.0)
            self.probe = DirectionalDualProbe(
                terminal_channels,
                init_low_cut=init_low_cut,
                init_high_cut=init_high_cut,
                cut_temperature=cut_temperature,
            )
            self.verifier = DualRiskVerifier(
                feat_channels=terminal_channels,
                quota_per_pool=quota_per_pool,
                pool_mode=pool_mode,
                use_area_gate=use_area_gate,
            )

        if not self.use_skipgate:
            for m in (self.skip_gate_8, self.skip_gate_4, self.skip_gate_2):
                for p in m.parameters():
                    p.requires_grad = False
        if not self.use_drv:
            for m in (self.frame, self.probe, self.verifier):
                for p in m.parameters():
                    p.requires_grad = False

    def _refinement(self, image: torch.Tensor, feature: torch.Tensor, margin: torch.Tensor):
        frame = self.frame(image, margin)
        probes = self.probe(feature, frame[0])
        if self.risk_source == "entropy":
            p0_c = margin.detach().float().sigmoid().clamp(1e-6, 1.0 - 1e-6)
            risk_map = (
                -(p0_c * p0_c.log() + (1.0 - p0_c) * (1.0 - p0_c).log()) / math.log(2.0)
            ).to(feature.dtype)
        else:
            risk_map = probes["u_freq"]
        delta, risk, indices = self.verifier(
            image, feature, margin, frame, probes=probes, risk_map=risk_map
        )
        return delta, risk, indices, probes["low_logits"], probes["high_logits"], risk_map

    def forward(self, x: torch.Tensor, return_coarse: bool = False):
        """端到端前向传播（论文式 (1)）。

        训练模式下返回 8 元组供 geospec_loss 使用；推理模式下默认仅返回精修后对数几率 Z。
        """
        gates = (self.skip_gate_8, self.skip_gate_4, self.skip_gate_2) if self.use_skipgate else None
        coarse, feature, ds_logits = self.backbone.forward_with_gates(x, gates=gates)

        if not self.use_drv:
            delta = torch.zeros_like(coarse[:, 1:2])
            if self.training:
                return coarse, coarse, None, None, None, None, ds_logits, None
            if return_coarse:
                return coarse, coarse, delta
            return coarse

        margin = coarse[:, 1:2] - coarse[:, :1]
        if self.training and torch.is_grad_enabled():
            pieces = [
                checkpoint(self._refinement, *chunk, use_reentrant=False)
                for chunk in zip(
                    x.split(self.head_chunk),
                    feature.split(self.head_chunk),
                    margin.split(self.head_chunk),
                )
            ]
            delta, risk, indices, low, high, risk_map = (torch.cat(vals) for vals in zip(*pieces))
        else:
            delta, risk, indices, low, high, risk_map = self._refinement(x, feature, margin)

        # 论文式 (1)：Z = Z_0 + [0, Δ]
        corrected = torch.cat((coarse[:, :1], coarse[:, 1:2] + delta), dim=1)
        if self.training:
            return corrected, coarse, risk, indices, low, high, ds_logits, risk_map
        if return_coarse:
            return corrected, coarse, delta
        return corrected

    def get_param_groups(self, base_lr: float, plugin_lr_mult: float = 10.0) -> list[dict]:
        """论文 3.1 节：骨干保持原学习率，零初始化 GeoSpec 插件参数采用 10× 差分学习率。"""
        bb_params = [p for n, p in self.named_parameters() if p.requires_grad and n.startswith("backbone.")]
        pl_params = [p for n, p in self.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
        groups = [{"params": bb_params, "lr": base_lr, "lr_mult": 1.0}]
        if pl_params:
            groups.append({"params": pl_params, "lr": base_lr * plugin_lr_mult, "lr_mult": plugin_lr_mult})
        return groups

    def count_parameters(self) -> dict[str, float]:
        """统计骨干参数量、插件附加参数量及增幅比例。"""
        bb = sum(p.numel() for n, p in self.named_parameters() if n.startswith("backbone."))
        pl = sum(p.numel() for n, p in self.named_parameters() if not n.startswith("backbone."))
        return {
            "backbone_params": bb,
            "plugin_params": pl,
            "total_params": bb + pl,
            "overhead_pct": 100.0 * pl / max(1, bb),
        }
