# -*- coding: utf-8 -*-
"""
GeoSpec 训练期协同监督与频谱分歧重加权损失（对应论文 3.5 节式 (10)-(11)）。

注：本文件中定义的全部重加权与辅助监督项仅在训练阶段计算，推理阶段完全移除，不引入额外参数或计算开销。

公式映射：
  - 式 (10) 梯度截断频谱分歧重加权（SDW）：
      U_hat_freq(x) = clip(U_freq(x) / max(U_max, 1e-6), 0, 1),   U_max = max_y U_freq(y)
      w(x) = 1 + 0.5 * sg(U_hat_freq(x))
  - 式 (11) 协同总训练目标：
      L = 0.5 * L_CE_w + 0.5 * L_Dice + 0.20 * L_bnd + 0.10 * L_probe + 0.20 * L_risk + 0.05 * L_ds
    其中：
      * L_bnd：作用于精修对数几率的真实掩码 3 像素形态学边界带 BCE + Dice 损失；
      * L_probe：低频与高频双频谱探针的 BCE + Dice 联合监督均值；
      * L_risk：在 2,048 候选点上对 FP/FN 二元错误标签施加类别均衡 BCE（假阴性正样本误差 1.5× 加权）；
      * L_ds：三级 SkipGate 辅助头的多尺度深监督均值。
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SoftDiceLoss(nn.Module):
    """二分类 Soft Dice 损失（等权作用于前景与背景通道）。"""

    def __init__(self, n_classes: int = 2, smooth: float = 1e-5):
        super().__init__()
        self.n_classes = int(n_classes)
        self.smooth = float(smooth)

    def forward(self, inputs: torch.Tensor, target: torch.Tensor, softmax: bool = True) -> torch.Tensor:
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target_oh = torch.stack([(target == i).float() for i in range(self.n_classes)], dim=1)
        loss = 0.0
        for i in range(self.n_classes):
            pred_i = inputs[:, i]
            tgt_i = target_oh[:, i]
            inter = (pred_i * tgt_i).sum()
            denom = (pred_i * pred_i).sum() + (tgt_i * tgt_i).sum()
            loss = loss + (1.0 - (2.0 * inter + self.smooth) / (denom + self.smooth))
        return loss / self.n_classes


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """单通道二元交叉熵（BCE）+ Soft Dice 组合损失。"""
    logits, target = logits.float(), target.float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    prob = logits.sigmoid()
    dims = (1, 2, 3)
    inter = (prob * target).sum(dims)
    dice = 1.0 - ((2.0 * inter + 1.0) / ((prob + target).sum(dims) + 1.0)).mean()
    return bce.mean() + dice


def dual_risk_supervision(
    risk: torch.Tensor,
    foreground: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    fn_pos_weight: float = 1.5,
) -> torch.Tensor:
    """候选点类别均衡双风险 BCE 监督（对假阴性正样本误差赋予 1.5 倍权重）。"""
    label = torch.stack((~target, target), dim=1)
    eligible = torch.stack((foreground, ~foreground), dim=1) & valid[:, None]
    positive = eligible & label
    negative = eligible & ~label
    bce = F.binary_cross_entropy_with_logits(risk, label.to(risk.dtype), reduction="none")
    counts = torch.stack((positive.sum((0, 2)), negative.sum((0, 2))))
    totals = torch.stack(((bce * positive).sum((0, 2)), (bce * negative).sum((0, 2))))
    means = totals.div(counts.clamp_min(1))
    weights = torch.tensor([[1.0, fn_pos_weight], [1.0, 1.0]], device=risk.device, dtype=means.dtype)
    present = (counts > 0).to(means.dtype)
    ch_loss = (means * weights * present).sum(0) / (weights * present).sum(0).clamp_min(1.0)
    return ch_loss.mean()


def gt_boundary_band_loss(refined_logits: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """真实掩码 3 像素形态学边界带 BCE + Dice 辅助损失 L_bnd（仅训练期计算）。"""
    y_f = (label >= 0.5).float()[:, None]
    dil = F.max_pool2d(y_f, kernel_size=7, stride=1, padding=3)
    ero = -F.max_pool2d(-y_f, kernel_size=7, stride=1, padding=3)
    band = ((dil - ero) > 0.5).float()
    margin = (refined_logits[:, 1:2] - refined_logits[:, :1]).float()
    bce_map = F.binary_cross_entropy_with_logits(margin, y_f, reduction="none")
    bce_bnd = (bce_map * band).sum() / band.sum().clamp_min(1.0)
    prob = margin.sigmoid()
    dims = (1, 2, 3)
    inter = (prob * y_f * band).sum(dims)
    denom = ((prob + y_f) * band).sum(dims)
    dice_bnd = 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0)).mean()
    return bce_bnd + dice_bnd


def geospec_loss(
    outputs: tuple,
    label: torch.Tensor,
    dice_loss: SoftDiceLoss,
    *,
    use_sdw: bool = True,
    lambda_bnd: float = 0.20,
    lambda_probe: float = 0.10,
    lambda_risk: float = 0.20,
    lambda_ds: float = 0.05,
    fn_pos_weight: float = 1.5,
) -> torch.Tensor:
    """论文式 (10)-(11) 协同总训练损失。"""
    corrected, coarse, risk, indices, low, high, ds_logits, risk_map = outputs
    y_full = label[:, None].float()

    # 论文式 (10)：梯度截断频谱分歧重加权 SDW（仅作用于精修预测的逐像素交叉熵）
    ce_map = F.cross_entropy(corrected, label.long(), reduction="none")
    if use_sdw and risk_map is not None:
        u_det = risk_map.detach().float()
        u_max = u_det.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        u_hat = (u_det / u_max).clamp(0.0, 1.0)
        w_pix = (1.0 + 0.5 * u_hat)[:, 0]
        weighted_ce = (ce_map * w_pix).mean()
    else:
        weighted_ce = ce_map.mean()

    loss = 0.5 * weighted_ce + 0.5 * dice_loss(corrected, label, softmax=True)

    # 双频谱探针监督 L_probe + 双风险监督 L_risk
    if risk is not None and indices is not None:
        valid = indices >= 0
        safe = indices.clamp_min(0)
        cand_fg = ((coarse[:, 1:2] - coarse[:, :1]).detach().sigmoid() >= 0.5).flatten(1).gather(1, safe)
        cand_gt = (label >= 0.5).flatten(1).gather(1, safe)
        l_risk = dual_risk_supervision(risk, cand_fg, cand_gt, valid, fn_pos_weight=fn_pos_weight)
        l_probe = 0.5 * (bce_dice_loss(low, y_full) + bce_dice_loss(high, y_full))
        loss = loss + lambda_probe * l_probe + lambda_risk * l_risk

    # 多尺度门控深监督 L_ds
    if ds_logits:
        ds_terms = [
            bce_dice_loss(z_s, (F.interpolate(y_full, size=z_s.shape[-2:], mode="nearest") >= 0.5).float())
            for z_s in ds_logits
        ]
        loss = loss + lambda_ds * (sum(ds_terms) / len(ds_terms))

    # 3 像素边界带辅助损失 L_bnd
    if lambda_bnd > 0.0:
        loss = loss + lambda_bnd * gt_boundary_band_loss(corrected, label)

    return loss
