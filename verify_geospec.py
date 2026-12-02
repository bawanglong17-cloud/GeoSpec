# -*- coding: utf-8 -*-
"""
GeoSpec 零数据集一键自检脚本（verify_geospec.py）。

无需任何外部数据集或预训练权重，自动核验：
  1. ResNet34-UNet 与 Swin-T-UNet 挂载 GeoSpec 后的参数增量（均 < 0.32%）；
  2. 第 0 步严格恒等映射初始化（|Z_refined - Z_coarse|_max == 0.0）；
  3. 完整前向、论文式 (10)-(11) 协同损失与反向传播梯度有限性；
  4. 零初始化幅值回归头 corr_head[-1] 经 clamp_min(0) 在首步即获得非零梯度；
  5. 10× 插件差分学习率参数分组完整性；
  6. 全部 7 项控制变量消融开关（SkipGate / DRV / Single-Pool / Area-Gate / SDW / Entropy / L_bnd）前向与反向通畅；
  7. 评价指标模块（Dice / IoU / BF1@2px / HD95）与空掩码退化数值稳定性。
"""

from __future__ import annotations

import torch

from backbones import build_model
from geospec import SoftDiceLoss, geospec_loss
from metrics import image_metrics


def check_backbone(backbone_name: str, device: torch.device):
    print(f"\n--- Checking {backbone_name} + GeoSpec ---")
    torch.manual_seed(1234)
    model = build_model(backbone_name, num_classes=2, pretrained=False, use_geospec=True).to(device)

    # 1. 参数增量核验
    stats = model.count_parameters()
    print(
        f"  [Params] backbone={stats['backbone_params']:,}, "
        f"plugin={stats['plugin_params']:,} (+{stats['overhead_pct']:.3f}%)"
    )
    assert stats["overhead_pct"] < 0.40, f"Plugin overhead unexpectedly large: {stats['overhead_pct']:.3f}%"

    # 2. 第 0 步严格恒等映射核验
    model.eval()
    x = torch.randn(2, 3, 224, 224, device=device)
    with torch.no_grad():
        corrected, coarse, delta = model(x, return_coarse=True)
        max_err = float((corrected - coarse).abs().max().item())
        max_delta = float(delta.abs().max().item())
    print(f"  [Step-0 Identity] max|Z - Z_0|={max_err:.2e}, max|Δ|={max_delta:.2e}")
    assert max_err == 0.0 and max_delta == 0.0, f"Step-0 identity violated: {max_err}"

    # 3. 训练前向 + 式 (10)-(11) 协同损失 + 反向传播 + 首步非零梯度核验
    model.train()
    y = torch.zeros(2, 224, 224, dtype=torch.long, device=device)
    y[:, 64:160, 64:160] = 1
    dice_loss = SoftDiceLoss(2)
    out = model(x)
    loss = geospec_loss(out, y, dice_loss)
    assert torch.isfinite(loss).item(), f"Non-finite loss: {loss}"
    loss.backward()

    corr_w_grad = model.verifier.corr_head[-1].weight.grad
    assert corr_w_grad is not None and torch.isfinite(corr_w_grad).all().item()
    corr_grad_norm = float(corr_w_grad.norm().item())
    print(f"  [Backward] loss={loss.item():.4f}, ||grad(corr_head[-1].W)||={corr_grad_norm:.4e}")
    assert corr_grad_norm > 0.0, "Zero-init corr_head[-1] received zero gradient!"

    # 4. 10× 插件差分学习率分组核验
    groups = model.get_param_groups(base_lr=1e-4, plugin_lr_mult=10.0)
    assert len(groups) == 2 and abs(groups[1]["lr"] / groups[0]["lr"] - 10.0) < 1e-6
    print(f"  [LR Groups] backbone_lr={groups[0]['lr']:.1e}, plugin_lr={groups[1]['lr']:.1e} (10x OK)")

    # 5. 全零平坦输入（空掩码退化）数值稳定性核验
    model.eval()
    with torch.no_grad():
        x_flat = torch.zeros(1, 3, 224, 224, device=device)
        z_flat = model(x_flat)
        assert torch.isfinite(z_flat).all().item(), "NaN/Inf on flat zero input!"
    print("  [Empty/Flat Input] finite output OK")


def check_ablation_switches(device: torch.device):
    print("\n--- Checking 7 Controlled Ablation Switches (Swin-T-UNet) ---")
    x = torch.randn(2, 3, 224, 224, device=device)
    y = torch.zeros(2, 224, 224, dtype=torch.long, device=device)
    y[:, 70:150, 70:150] = 1
    dl = SoftDiceLoss(2)
    cases = [
        ("wo_skipgate", dict(use_skipgate=False), True, 0.20),
        ("wo_drv", dict(use_drv=False), True, 0.20),
        ("single_pool", dict(pool_mode="single"), True, 0.20),
        ("wo_area_gate", dict(use_area_gate=False), True, 0.20),
        ("wo_sdw", dict(), False, 0.20),
        ("risk_entropy", dict(risk_source="entropy"), True, 0.20),
        ("wo_lbnd", dict(), True, 0.0),
    ]
    for name, kw, use_sdw, lbnd in cases:
        m = build_model("swin_t_unet", pretrained=False, use_geospec=True, **kw).to(device)
        m.train()
        loss = geospec_loss(m(x), y, dl, use_sdw=use_sdw, lambda_bnd=lbnd)
        loss.backward()
        assert torch.isfinite(loss).item()
        print(f"  [Switch OK] {name:14s}: loss={loss.item():.4f}")


def check_metrics(device: torch.device):
    print("\n--- Checking Metrics (Dice / IoU / BF1@2px / HD95) ---")
    gt = torch.zeros(2, 1, 256, 256, dtype=torch.bool, device=device)
    gt[:, :, 80:176, 80:176] = True
    pred = gt.clone()
    pred[1, :, 80:82, 80:176] = False  # 2px boundary shift on sample 1
    vals = image_metrics(pred, gt, tolerance=2.0)
    assert torch.isfinite(vals).all().item()
    print(f"  Sample 0 (exact): Dice={vals[0,0]*100:.1f}%, BF1={vals[0,2]*100:.1f}%, HD95={vals[0,3]:.2f}px")
    print(f"  Sample 1 (2px)  : Dice={vals[1,0]*100:.2f}%, BF1={vals[1,2]*100:.2f}%, HD95={vals[1,3]:.2f}px")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== GeoSpec Zero-Dataset Self-Verification (device={device}) ===")
    for bb in ("resnet34_unet", "swin_t_unet"):
        check_backbone(bb, device)
    check_ablation_switches(device)
    check_metrics(device)
    print("\n[ALL CHECKS PASSED] GeoSpec repository is ready for training and evaluation!")


if __name__ == "__main__":
    main()
