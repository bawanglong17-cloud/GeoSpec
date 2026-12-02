# GeoSpec: Spectral-Disagreement-Guided Local Geometric Refinement for Breast Ultrasound Lesion Segmentation

**GeoSpec：面向乳腺超声病灶分割的频谱分歧引导局部几何精修**

[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.0-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](#license)

---

## 简介 / Overview

**中文**：针对乳腺超声图像中后方声影伪影导致的假阳性（FP）轮廓外溢与弱回声界面导致的假阴性（FN）边界漏检，**GeoSpec** 提出了一种即插即用的频谱分歧引导局部几何精修框架，无需修改任意 U 形分割骨干的拓扑结构：
- **多尺度方向结构门控（SkipGate，3.2 节式 (2)–(3)）**：在 1/8、1/4、1/2 跳跃连接处融合梯度极性不变的结构张量方向编码与正交条带卷积（`1×5` 与 `5×1`），以零初始化恒等残差自适应抑制散斑与纵向声影干扰；
- **末端双风险核验器（DRV，3.3–3.4 节式 (4)–(9)）**：通过轻量双源局部轮廓标架 `(n, t)` 与 2D rFFT 特征空间频谱双探针（`U_freq = |P_L - P_H|`）定位潜在高风险过渡带，经内外双池等额 Top-K 采样（`1,024 FP + 1,024 FN`）、`5×15` 定向微条带局部几何核验与小病灶最小面积保护门控输出空间互斥双向残差 `Δ`；
- **仅训练期激活的协同监督（3.5 节式 (10)–(11)）**：梯度截断频谱分歧重加权（SDW）、3 像素真实边界带损失（`L_bnd`）、双探针/双风险/深监督及 `10×` 插件差分学习率仅在训练阶段生效，推理期零额外损失开销；完整插件仅引入 `< 0.32%` 可学习参数。

**English**: **GeoSpec** is a plug-and-play spectral-disagreement-guided local geometric refinement framework for breast ultrasound lesion segmentation across heterogeneous U-shaped backbones (`ResNet34-UNet`, `Swin-T-UNet`, `RWKV-UNet-B`):
- **Multi-Scale Directional Skip Gate (`SkipGate`)**: Fuses polarity-invariant structure-tensor orientation priors with orthogonal `1×5` / `5×1` strip convolutions via zero-initialized identity residuals;
- **Dual-Risk Verifier (`DRV`)**: Decouples risk localization (via 2D rFFT feature-space spectral disagreement `U_freq`) from directional geometric verification (`5×15` contour-aligned micro-ribbons, dual-pool `1,024 FP + 1,024 FN` sampling, and small-lesion area protection gate);
- **Training-Only Cooperative Supervision**: Gradient-detached Spectral Disagreement Weighting (`SDW`), 3px GT boundary-band loss (`L_bnd`), and `10×` differential plugin learning rate are removed at inference time, adding `< 0.32%` learnable parameters.

---

## 目录结构 / Repository Structure

```text
GeoSpec-GitHub/
├── README.md                  # 中英双语说明文档
├── requirements.txt           # 核心依赖清单
├── .gitignore                 # Git 忽略规则
├── configs/
│   └── geospec_default.yaml   # 统一超参数配置（对齐论文第 3–4 章）
├── geospec/                   # 核心即插即用插件包（含论文公式编号映射）
│   ├── __init__.py
│   ├── structure_tensor.py    # 极性不变结构张量与相干度（式 (2)）
│   ├── skip_gate.py           # 多尺度方向结构门控 SkipGate（式 (3)）
│   ├── contour_frame.py       # 轻量双源局部轮廓标架 (n, t)（式 (4)）
│   ├── spectral_probe.py      # 2D rFFT 频谱双探针与 U_freq（式 (5)–(6)）
│   ├── drv.py                 # 双风险核验器 DRV（式 (7)–(9)）
│   ├── wrapper.py             # 骨干挂载器、第 0 步恒等初始化与 10× 差分 LR（式 (1)）
│   └── losses.py              # SDW、3px 边界带 L_bnd 与协同训练损失（式 (10)–(11)）
├── backbones/                 # 异构骨干（ResNet34-UNet / Swin-T-UNet / RWKV-UNet-B）
├── datasets/                  # BUS-BRA / BUSI / BrEaST 2024 统一读取与五折接口
├── metrics/                   # Dice, IoU, BF1@2px, 非空 HD95 与 100k 配对置换检验
├── train.py                   # 单折 / 五折训练与折外评估主程序
├── eval.py                    # 折外评估与零样本跨数据集五折集成推理脚本
└── verify_geospec.py          # 零数据集一键自检脚本
```

---

## 环境配置 / Installation

```bash
conda create -n geospec python=3.10 -y
conda activate geospec
pip install -r requirements.txt
```

> 如需使用 `RWKV-UNet-B` 骨干，请另行安装官方 `RWKV-UNet` 仓库及其 CUDA `wkv` 算子扩展，并在训练时传入预训练权重路径。

---

## 快速自检 / Zero-Dataset Quick Verification

无需下载任何数据集或权重，一行命令验证第 0 步严格恒等映射、`< 0.32%` 参数增量、首步非零梯度、`10×` 差分学习率与全部 7 项消融开关：

```bash
python verify_geospec.py
```

---

## 数据准备 / Dataset Preparation

请从各公开数据集官方渠道获取 **BUS-BRA**、**BUSI** 与 **BrEaST 2024**，并按 `configs/geospec_default.yaml` 中的相对路径放置于 `data/` 目录：

```text
data/
├── busbra/
├── busi/
├── breast/
└── splits/
    ├── busbra_folds.json
    ├── busi_folds.json
    └── breast_folds.json
```

---

## 训练与评估 / Training & Evaluation

### 1. 同管线五折训练（支持 `resnet34_unet` / `swin_t_unet` / `rwkv_unet_b`）

```bash
python train.py \
  --config configs/geospec_default.yaml \
  --dataset busi \
  --backbone swin_t_unet \
  --folds 0 1 2 3 4 \
  --pretrained \
  --use-geospec 1 \
  --output-dir outputs
```

### 2. 单因素控制变量消融示例（固定 `10×` 插件学习率）

```bash
# 关闭 3px 边界带损失 (λ_bnd = 0)
python train.py --dataset busi --backbone swin_t_unet --pretrained --lambda-bnd 0.0 --output-dir outputs/wo_lbnd

# 关闭多尺度方向门控 SkipGate
python train.py --dataset busi --backbone swin_t_unet --pretrained --use-skipgate 0 --output-dir outputs/wo_skipgate

# 退化为单池混排 Top-2048
python train.py --dataset busi --backbone swin_t_unet --pretrained --pool-mode single --output-dir outputs/single_pool

# 以常规预测熵 H(p0) 替代频谱分歧度 U_freq
python train.py --dataset busi --backbone swin_t_unet --pretrained --risk-source entropy --output-dir outputs/risk_entropy
```

### 3. 零样本跨数据集五折集成推理（Zero-Shot Cross-Dataset Ensemble）

```bash
python eval.py \
  --mode zero_shot \
  --target-dataset busbra \
  --backbone swin_t_unet \
  --use-geospec 1 \
  --ckpt-dir outputs/busi/swin_t_unet_geospec \
  --save-csv outputs/ood_busi_to_busbra.csv
```

---

## License

This project is released under the MIT License for academic research use.
