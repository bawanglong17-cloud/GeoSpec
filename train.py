# -*- coding: utf-8 -*-
"""GeoSpec 单折 / 五折训练主程序（支持梯度累积、10× 插件差分学习率、验证集最优 Dice 保存）。"""

from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
import yaml

from backbones import build_model
from datasets import build_dataloader, load_fold_splits
from geospec import SoftDiceLoss, geospec_loss
from metrics import METRICS, case_macro, image_metrics


def setup_seed(seed: int, fp32_strict: bool = True) -> torch.device:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if fp32_strict and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ground_truth_grid(native: torch.Tensor, grid: int, device: torch.device) -> torch.Tensor:
    target = native.to(device, non_blocking=True)
    idx = torch.arange(grid, device=device, dtype=torch.float64) + 0.5
    ys = (idx * target.shape[0] / grid).floor().long().clamp(0, target.shape[0] - 1)
    xs = (idx * target.shape[1] / grid).floor().long().clamp(0, target.shape[1] - 1)
    return target[ys[:, None], xs[None, :]]


def mask_grid(logits: torch.Tensor, grid: int = 256) -> torch.Tensor:
    return F.interpolate(logits.float(), (grid, grid), mode="bilinear", align_corners=False).argmax(dim=1, keepdim=True).bool()


@torch.no_grad()
def validate_dice(net: torch.nn.Module, val_loader, eval_grid: int, device: torch.device) -> float:
    net.eval()
    dices = []
    for batch in val_loader:
        x = torch.stack([r[2] for r in batch]).to(device, non_blocking=True)
        y = torch.stack([ground_truth_grid(r[3], eval_grid, device) for r in batch])[:, None]
        p = mask_grid(net(x), eval_grid)
        denom = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
        d = torch.where(denom > 0, 2.0 * (p & y).sum((1, 2, 3)) / denom.clamp_min(1), torch.ones_like(denom, dtype=torch.float32))
        dices.append(d)
    return float(torch.cat(dices).mean().item())


def train_fold(cfg: dict, args: argparse.Namespace, fold_idx: int, device: torch.device):
    ds = args.dataset
    bb = args.backbone
    data_root = Path(args.data_root or cfg["data"]["roots"][ds])
    splits_json = Path(args.splits_json or cfg["data"]["splits"][ds])
    out_dir = Path(args.output_dir) / ds / f"{bb}_{'geospec' if args.use_geospec else 'base'}" / f"fold_{fold_idx}"
    out_dir.mkdir(parents=True, exist_ok=True)

    roles = load_fold_splits(splits_json, fold_idx)
    eval_grid = int(cfg["data"]["eval_grid"])
    input_size = int(cfg["data"]["input_size"])
    epochs = int(args.epochs or cfg["training"]["epochs"])
    batch_size = int(cfg["training"]["batch_size"])
    microbatch = int(cfg["training"]["microbatch"])

    setup_seed(int(cfg["seed"]), bool(cfg["training"]["fp32_strict"]))
    net = build_model(
        bb,
        num_classes=int(cfg["data"]["num_classes"]),
        pretrained=args.pretrained,
        use_geospec=bool(args.use_geospec),
        use_skipgate=bool(args.use_skipgate),
        use_drv=bool(args.use_drv),
        pool_mode=args.pool_mode,
        use_area_gate=bool(args.use_area_gate),
        risk_source=args.risk_source,
        init_low_cut=float(cfg["geospec"]["init_low_cut"]),
        init_high_cut=float(cfg["geospec"]["init_high_cut"]),
        cut_temperature=float(cfg["geospec"]["cut_temperature"]),
        quota_per_pool=int(cfg["geospec"]["quota_per_pool"]),
        head_chunk=int(cfg["geospec"]["head_chunk"]),
    ).to(device)

    base_lr = float(cfg["training"]["backbone_lr"][bb])
    wd = float(cfg["training"]["weight_decay"][bb])
    plugin_mult = float(args.plugin_lr_mult if args.plugin_lr_mult is not None else cfg["training"]["plugin_lr_mult"])

    if args.use_geospec and hasattr(net, "get_param_groups"):
        param_groups = net.get_param_groups(base_lr, plugin_lr_mult=plugin_mult)
    else:
        param_groups = [{"params": [p for p in net.parameters() if p.requires_grad], "lr": base_lr, "lr_mult": 1.0}]

    optimizer = torch.optim.AdamW(param_groups, lr=base_lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0)
    train_loader = build_dataloader(ds, data_root, roles["train"], batch_size=batch_size, input_size=input_size, training=True)
    val_loader = build_dataloader(ds, data_root, roles["validation"], input_size=input_size, training=False)
    dice_loss = SoftDiceLoss(n_classes=int(cfg["data"]["num_classes"]))
    n_updates = epochs * len(train_loader)
    poly_power = float(cfg["training"]["poly_power"])

    best_val, best_ep = -1.0, 0
    ckpt_path = out_dir / "best.pth"

    for epoch in range(epochs):
        net.train()
        total_loss, n_seen = 0.0, 0
        t0 = time.monotonic()
        for step_idx, batch in enumerate(train_loader):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad()
            for im, msk in zip(x.split(microbatch), y.split(microbatch)):
                out = net(im)
                if args.use_geospec:
                    loss = geospec_loss(
                        out, msk, dice_loss,
                        use_sdw=bool(args.use_sdw),
                        lambda_bnd=float(args.lambda_bnd),
                        lambda_probe=float(cfg["loss"]["lambda_probe"]),
                        lambda_risk=float(cfg["loss"]["lambda_risk"]),
                        lambda_ds=float(cfg["loss"]["lambda_ds"]),
                        fn_pos_weight=float(cfg["loss"]["fn_pos_weight"]),
                    )
                else:
                    loss = 0.5 * F.cross_entropy(out, msk.long()) + 0.5 * dice_loss(out, msk, softmax=True)
                (loss * (len(im) / len(x))).backward()
                total_loss += float(loss.detach().item()) * len(im)
                n_seen += len(im)
            optimizer.step()

            gstep = epoch * len(train_loader) + step_idx
            lr_now = base_lr * (1.0 - gstep / max(1, n_updates)) ** poly_power
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now * pg.get("lr_mult", 1.0)
        scheduler.step()

        val_d = validate_dice(net, val_loader, eval_grid, device)
        if val_d > best_val:
            best_val, best_ep = val_d, epoch + 1
            torch.save({"net": net.state_dict(), "epoch": best_ep, "val_dice": best_val}, ckpt_path)
        print(
            f"[{ds}|{bb}|F{fold_idx}] ep={epoch+1:02d}/{epochs} "
            f"loss={total_loss/max(1, n_seen):.4f} val_dice={val_d:.4f} best={best_val:.4f}@ep{best_ep} "
            f"({time.monotonic() - t0:.1f}s)",
            flush=True,
        )

    # 折外评估
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    net.load_state_dict(state["net"], strict=True)
    net.eval()
    test_loader = build_dataloader(ds, data_root, roles["test"], input_size=input_size, training=False)
    img_ids, pat_ids, vals_list = [], [], []
    with torch.no_grad():
        for batch in test_loader:
            x = torch.stack([r[2] for r in batch]).to(device, non_blocking=True)
            truth = torch.stack([ground_truth_grid(r[3], eval_grid, device) for r in batch])[:, None]
            pred = mask_grid(net(x), eval_grid)
            vals_list.append(image_metrics(pred, truth, tolerance=float(cfg["eval"]["bf1_tolerance_px"])))
            img_ids.extend(r[0] for r in batch)
            pat_ids.extend(r[1] for r in batch)

    vals = torch.cat(vals_list, dim=0)
    with (out_dir / "oof_image_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["fold", "image_id", "patient_id", *METRICS])
        w.writeheader()
        for iid, pid, row in zip(img_ids, pat_ids, vals.tolist()):
            w.writerow({"fold": fold_idx, "image_id": iid, "patient_id": pid, **dict(zip(METRICS, row))})

    _, p_vals = case_macro(vals, pat_ids)
    print(
        f"[FOLD_DONE] {ds} | {bb} | F{fold_idx}: "
        f"Dice={p_vals[:, 0].nanmean()*100:.2f}%, IoU={p_vals[:, 1].nanmean()*100:.2f}%, "
        f"BF1={p_vals[:, 2].nanmean()*100:.2f}%, HD95={p_vals[:, 3].nanmean():.2f}px",
        flush=True,
    )


def parse_args():
    p = argparse.ArgumentParser(description="GeoSpec 单折/五折训练主程序")
    p.add_argument("--config", type=str, default="configs/geospec_default.yaml")
    p.add_argument("--dataset", choices=("busbra", "busi", "breast"), required=True)
    p.add_argument("--backbone", choices=("resnet34_unet", "swin_t_unet", "rwkv_unet_b"), default="swin_t_unet")
    p.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--splits-json", type=str, default=None)
    p.add_argument("--output-dir", type=str, default="outputs")
    p.add_argument("--pretrained", action="store_true", help="加载 ImageNet 预训练编码器权重")
    p.add_argument("--use-geospec", type=int, choices=(0, 1), default=1)
    p.add_argument("--use-skipgate", type=int, choices=(0, 1), default=1)
    p.add_argument("--use-drv", type=int, choices=(0, 1), default=1)
    p.add_argument("--pool-mode", choices=("dual", "single"), default="dual")
    p.add_argument("--use-area-gate", type=int, choices=(0, 1), default=1)
    p.add_argument("--use-sdw", type=int, choices=(0, 1), default=1)
    p.add_argument("--risk-source", choices=("ufreq", "entropy"), default="ufreq")
    p.add_argument("--lambda-bnd", type=float, default=0.20)
    p.add_argument("--plugin-lr-mult", type=float, default=None)
    p.add_argument("--epochs", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    device = setup_seed(int(cfg["seed"]), bool(cfg["training"]["fp32_strict"]))
    for f in args.folds:
        train_fold(cfg, args, f, device)


if __name__ == "__main__":
    main()
