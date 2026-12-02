# -*- coding: utf-8 -*-
"""GeoSpec 折外评估与零样本跨数据集五折对数几率等权集成推理脚本。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torch.nn import functional as F
import yaml

from backbones import build_model
from datasets import build_dataloader, load_all_records, load_fold_splits
from metrics import METRICS, case_macro, image_metrics
from train import ground_truth_grid, mask_grid


@torch.no_grad()
def evaluate_oof(cfg: dict, args: argparse.Namespace, device: torch.device):
    """加载单一源域五折权重执行同域折外评估。"""
    ds = args.target_dataset
    data_root = Path(args.data_root or cfg["data"]["roots"][ds])
    splits_json = Path(args.splits_json or cfg["data"]["splits"][ds])
    ckpt_dir = Path(args.ckpt_dir)
    eval_grid = int(cfg["data"]["eval_grid"])
    input_size = int(cfg["data"]["input_size"])

    fold_scores = {m: [] for m in METRICS}
    for f in range(5):
        ckpt_path = ckpt_dir / f"fold_{f}" / "best.pth"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"缺少第 {f} 折检查点：{ckpt_path}")
        roles = load_fold_splits(splits_json, f)
        loader = build_dataloader(ds, data_root, roles["test"], input_size=input_size, training=False)

        net = build_model(args.backbone, pretrained=False, use_geospec=bool(args.use_geospec)).to(device)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        net.load_state_dict(state["net"] if "net" in state else state, strict=True)
        net.eval()

        vals_list, pat_ids = [], []
        for batch in loader:
            x = torch.stack([r[2] for r in batch]).to(device, non_blocking=True)
            truth = torch.stack([ground_truth_grid(r[3], eval_grid, device) for r in batch])[:, None]
            vals_list.append(image_metrics(mask_grid(net(x), eval_grid), truth))
            pat_ids.extend(r[1] for r in batch)

        vals = torch.cat(vals_list, dim=0)
        if ds in ("busbra", "breast"):
            _, agg = case_macro(vals, pat_ids)
        else:
            agg = vals.double()
        for mi, m in enumerate(METRICS):
            scale = 1.0 if m == "hd95" else 100.0
            fold_scores[m].append(float(agg[:, mi].nanmean().item()) * scale)

    print(f"=== OOF 5-Fold Summary ({ds} | {args.backbone}) ===")
    for m in ("dice", "iou", "bf1", "hd95"):
        t = torch.tensor(fold_scores[m], dtype=torch.float64)
        print(f"  {m.upper():4s}: {t.mean():.2f} ± {t.std(unbiased=True):.2f}")


@torch.no_grad()
def evaluate_zero_shot_ensemble(cfg: dict, args: argparse.Namespace, device: torch.device):
    """论文 4.4 节：复用单一源域五折权重，在目标域零微调执行五折对数几率等权集成推理。"""
    ds = args.target_dataset
    data_root = Path(args.data_root or cfg["data"]["roots"][ds])
    splits_json = Path(args.splits_json or cfg["data"]["splits"][ds])
    ckpt_dir = Path(args.ckpt_dir)
    eval_grid = int(cfg["data"]["eval_grid"])
    input_size = int(cfg["data"]["input_size"])

    records = load_all_records(splits_json)
    loader = build_dataloader(ds, data_root, records, input_size=input_size, training=False)

    models = []
    for f in range(5):
        ckpt_path = ckpt_dir / f"fold_{f}" / "best.pth"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"缺少源域第 {f} 折检查点：{ckpt_path}")
        net = build_model(args.backbone, pretrained=False, use_geospec=bool(args.use_geospec)).to(device)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        net.load_state_dict(state["net"] if "net" in state else state, strict=True)
        net.eval()
        models.append(net)

    img_ids, pat_ids, vals_list = [], [], []
    empty_masks = 0
    for batch in loader:
        x = torch.stack([r[2] for r in batch]).to(device, non_blocking=True)
        truth = torch.stack([ground_truth_grid(r[3], eval_grid, device) for r in batch])[:, None]
        # 五折对数几率等权集成（零阈值调整）
        logits_ens = sum(m(x).float() for m in models) / float(len(models))
        pred = mask_grid(logits_ens, eval_grid)
        empty_masks += int((pred.sum((1, 2, 3)) == 0).sum().item())
        vals_list.append(image_metrics(pred, truth))
        img_ids.extend(r[0] for r in batch)
        pat_ids.extend(r[1] for r in batch)

    vals = torch.cat(vals_list, dim=0)
    if ds in ("busbra", "breast"):
        _, agg = case_macro(vals, pat_ids)
    else:
        agg = vals.double()

    print(f"=== Zero-Shot 5-Fold Ensemble ({ds} | {args.backbone}) ===")
    print(f"  Valid Non-Empty: {len(img_ids) - empty_masks}/{len(img_ids)} (Empty Failures={empty_masks})")
    print(
        f"  Dice={agg[:, 0].nanmean()*100:.2f}% | IoU={agg[:, 1].nanmean()*100:.2f}% | "
        f"BF1={agg[:, 2].nanmean()*100:.2f}% | HD95={agg[:, 3].nanmean():.2f}px"
    )

    if args.save_csv:
        out_p = Path(args.save_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["image_id", "patient_id", *METRICS])
            w.writeheader()
            for iid, pid, row in zip(img_ids, pat_ids, vals.tolist()):
                w.writerow({"image_id": iid, "patient_id": pid, **dict(zip(METRICS, row))})


def parse_args():
    p = argparse.ArgumentParser(description="GeoSpec 折外评估与零样本五折集成推理")
    p.add_argument("--config", type=str, default="configs/geospec_default.yaml")
    p.add_argument("--mode", choices=("oof", "zero_shot"), required=True)
    p.add_argument("--target-dataset", choices=("busbra", "busi", "breast"), required=True)
    p.add_argument("--backbone", choices=("resnet34_unet", "swin_t_unet", "rwkv_unet_b"), default="swin_t_unet")
    p.add_argument("--use-geospec", type=int, choices=(0, 1), default=1)
    p.add_argument("--ckpt-dir", type=str, required=True, help="含 fold_0..fold_4/best.pth 的目录")
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--splits-json", type=str, default=None)
    p.add_argument("--save-csv", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "oof":
        evaluate_oof(cfg, args, device)
    else:
        evaluate_zero_shot_ensemble(cfg, args, device)


if __name__ == "__main__":
    main()
