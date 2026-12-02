# -*- coding: utf-8 -*-
"""
双风险核验器 DRV（对应论文 3.4 节式 (7)-(9)）。

核心机制与公式映射：
  - 式 (7) 内外双池等额 Top-K 采样（K = 1,024，共 2,048 候选点）：
      FP 池（粗前景 p_0 >= 0.5）：按频谱分歧度 q_FP(x) = U_freq(x) 选取前 1,024 点；
      FN 池（外扩 5 像素形态学环带 p_0 < 0.5）：按 q_FN(x) = 0.5 * U_freq(x) + 0.5 * (1 - |2*p_0 - 1|)
      优先遴选前 1,024 点（不足时无缝回退至剩余背景补齐）。
  - 5×15 定向微条带采样：沿局部标架 (n, t) 双线性采样切向 5 点（TANG_OFFSETS）× 法向 15 点（LOG_OFFSETS），
    融合语义特征、灰度法向梯度、连续软概率前背景原型相似度（w_in = p_0^2，分母下限钳制 1e-4）与声束法向分量。
  - 式 (8) 双风险幅值映射与零初始化：
      μ_k = 3 * tanh(clamp_min(a_k, 0)) * sg(σ(r_k)),   k ∈ {FP, FN}
    注：仅将幅值回归头末层 corr_head[-1] 权重与偏置置零；PyTorch 中 clamp_min(0) 在零点处右连续次梯度为 1，
    保障零初始化回归头首步即获得非零梯度并正常激活（风险判别头 risk_head 保持常规初始化）。
  - 式 (9) 小病灶最小面积保护门控与空间互斥单向残差：
      A_k = clip(G(μ_k), 0, 3),   χ = I[m_0 >= 0]
      g_area = clip(r_fg / 0.02, 0.25, 1.0)
      Δ = (1 - χ) ⊙ A_FN - χ ⊙ g_area * A_FP
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .structure_tensor import fast_sobel2d, make_sobel2d_kernel

SIDE_POINTS = 1024
MAX_RESIDUAL = 3.0


def _gn(channels: int) -> nn.GroupNorm:
    groups = 8 if channels % 8 == 0 else (4 if channels % 4 == 0 else 1)
    return nn.GroupNorm(groups, channels)


def dual_pool_candidates(
    u_freq: torch.Tensor,
    p0: torch.Tensor,
    foreground: torch.Tensor,
    quota: int = SIDE_POINTS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """论文式 (7)：内外双池等额 Top-K 采样（FP 池 1,024 点 + 外扩 5px 环带 FN 池 1,024 点）。"""
    # FP 池：粗前景内部按 U_freq 排序
    fp_score = u_freq.masked_fill(~foreground, -torch.inf).flatten(1)
    fp_vals, fp_idx = torch.topk(fp_score, quota, dim=1, sorted=False)
    fp_valid = fp_vals.isfinite()

    # FN 池：优先外扩 5 像素形态学环带，不足时由剩余背景无缝补齐
    dil_5px = F.max_pool2d(foreground.float(), kernel_size=11, stride=1, padding=5) > 0.5
    outer_band = dil_5px & (~foreground)
    uncertainty = 1.0 - (2.0 * p0 - 1.0).abs()
    fn_base = 0.5 * u_freq + 0.5 * uncertainty
    # 对 5px 环带加 +2.0 优先级偏置，保证环带内像素严格优先于远端背景
    fn_score = torch.where(outer_band, fn_base + 2.0, fn_base)
    fn_score = fn_score.masked_fill(foreground, -torch.inf).flatten(1)
    fn_vals, fn_idx = torch.topk(fn_score, quota, dim=1, sorted=False)
    fn_valid = fn_vals.isfinite()

    return torch.cat((fp_idx, fn_idx), dim=1), torch.cat((fp_valid, fn_valid), dim=1)


def single_pool_candidates(
    u_freq: torch.Tensor,
    p0: torch.Tensor,
    total_quota: int = SIDE_POINTS * 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """消融对照用单池混排 Top-2048 采样。"""
    score = torch.maximum(4.0 * p0 * (1.0 - p0), u_freq).flatten(1)
    vals, idx = torch.topk(score, total_quota, dim=1, sorted=False)
    return idx, vals.isfinite()


def synthesize_directional_residual(
    raw: torch.Tensor,
    risk: torch.Tensor,
    foreground: torch.Tensor,
    valid: torch.Tensor,
    flat_idx: torch.Tensor,
    shape: tuple[int, int, int, int],
    smoother: nn.Conv2d,
    *,
    use_area_gate: bool = True,
) -> torch.Tensor:
    """论文式 (8)-(9)：非负幅值映射、高斯平滑散射回填、小病灶面积保护门控与空间互斥残差合成。"""
    b, _, h, w = shape
    # 论文式 (8)：μ_k = 3 * tanh(clamp_min(a_k, 0)) * sg(σ(r_k))
    amplitude = MAX_RESIDUAL * raw.clamp_min(0.0).tanh() * risk.sigmoid().detach()

    center_fg = foreground.flatten(1).gather(1, flat_idx)
    fp = amplitude[:, 0] * (valid & center_fg)
    fn = amplitude[:, 1] * (valid & ~center_fg)

    # 散射回填至全分辨率稀疏图后经 3×3 高斯核 G(·) 平滑并限幅至 [0, 3]
    sparse = raw.new_zeros(b, 2, h * w).scatter_add(
        2, flat_idx[:, None].expand(-1, 2, -1), torch.stack((fp, fn), dim=1)
    )
    smooth = smoother(sparse.view(b * 2, 1, h, w)).view(b, 2, h, w).clamp(0.0, MAX_RESIDUAL)

    # 论文式 (9)：小病灶最小面积保护门控（r_fg < 0.02 时仅对负向抑制分支施加衰减）
    if use_area_gate:
        r_fg = foreground.float().mean(dim=(1, 2, 3), keepdim=True)
        fp_scale = (r_fg / 0.02).clamp(min=0.25, max=1.0)
    else:
        fp_scale = 1.0

    # 空间互斥单向残差：粗前景内仅施非正残差抑制外溢，粗背景内仅施非负残差补偿弱边界
    return torch.where(foreground, -fp_scale * smooth[:, 0:1], smooth[:, 1:2])


class DualRiskVerifier(nn.Module):
    """GeoSpec 末端双风险核验器（DRV）：5×15 定向微条带局部几何核验 + 双向互斥残差头。"""

    # 法向 15 点非均匀偏移（由内向外兼顾亚像素精定位与声影纵向上下文）与切向 5 点偏移
    LOG_OFFSETS = (-12.0, -8.0, -5.0, -3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0)
    TANG_OFFSETS = (-4.0, -2.0, 0.0, 2.0, 4.0)

    def __init__(
        self,
        feat_channels: int = 32,
        *,
        quota_per_pool: int = SIDE_POINTS,
        comp_ch: int = 24,
        hidden: int = 32,
        pool_mode: str = "dual",
        use_area_gate: bool = True,
    ):
        super().__init__()
        self.quota_per_pool = int(quota_per_pool)
        self.pool_mode = pool_mode
        self.use_area_gate = bool(use_area_gate)
        self.n_ray = len(self.LOG_OFFSETS)    # 15
        self.n_tang = len(self.TANG_OFFSETS)  # 5

        n_offs = torch.tensor(self.LOG_OFFSETS, dtype=torch.float32)
        t_offs = torch.tensor(self.TANG_OFFSETS, dtype=torch.float32)
        self.register_buffer(
            "n_grid_off",
            n_offs.view(1, 1, 1, self.n_ray).expand(1, 1, self.n_tang, self.n_ray).reshape(1, 1, -1).contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "t_grid_off",
            t_offs.view(1, 1, self.n_tang, 1).expand(1, 1, self.n_tang, self.n_ray).reshape(1, 1, -1).contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "coord_2d",
            (n_offs / 12.0).view(1, 1, 1, self.n_ray).expand(1, 1, self.n_tang, self.n_ray).contiguous(),
            persistent=False,
        )
        self.register_buffer("k_sobel1", make_sobel2d_kernel(1), persistent=False)

        self.feat_compress = nn.Sequential(
            nn.Conv2d(feat_channels, comp_ch, kernel_size=1, bias=False),
            _gn(comp_ch),
            nn.SiLU(inplace=True),
        )
        # 输入通道 = 压缩特征(24) + 灰度/p0/P_L/P_H/U/S/grad_n/sim_in/sim_out(9) + [ny, |ny|, coord](3) = 36
        in_ch = comp_ch + 12
        self.ribbon_net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, kernel_size=(3, 3), padding=(1, 1), groups=4, bias=False),
            _gn(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=(3, 5), padding=(1, 2), groups=8, bias=False),
            _gn(hidden),
            nn.SiLU(inplace=True),
        )
        feat_dim = hidden * 5 + 7
        # 风险判别头（常规初始化，接收显式二元错误风险监督）
        self.risk_head = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.GroupNorm(1, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, 2),
        )
        # 修正幅值回归头（仅末层线性投影权重与偏置严格置零，确保第 0 步恒等映射）
        self.corr_head = nn.Sequential(
            nn.Linear(feat_dim + 2, hidden),
            nn.GroupNorm(1, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, 2),
        )
        nn.init.zeros_(self.corr_head[-1].weight)
        nn.init.zeros_(self.corr_head[-1].bias)

        # 3×3 固定初值高斯平滑算子 G(·)
        self.res_smooth = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
        with torch.no_grad():
            g = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=torch.float32) / 16.0
            self.res_smooth.weight.copy_(g.view(1, 1, 3, 3))

    @staticmethod
    def _prototype_similarities(
        feat_proto: torch.Tensor, p0_det: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """连续软概率加权前背景原型相似度（w_in = p_0^2，分母下限钳制 1e-4 并做 L2 归一化）。"""
        with torch.autocast(feat_proto.device.type, enabled=False):
            f32 = F.normalize(feat_proto.float(), p=2, dim=1, eps=1e-6)
            p = p0_det.float()
            w_in = p * p
            dil = F.max_pool2d(
                F.max_pool2d(p, kernel_size=(31, 1), stride=1, padding=(15, 0)),
                kernel_size=(1, 31),
                stride=1,
                padding=(0, 15),
            )
            ring = (dil - p).clamp(0.0, 1.0)
            w_out = (ring + 0.15 * (1.0 - p)) * (1.0 - p)
            mu_in = (f32 * w_in).sum(dim=(2, 3), keepdim=True) / w_in.sum(dim=(2, 3), keepdim=True).clamp_min(1e-4)
            mu_out = (f32 * w_out).sum(dim=(2, 3), keepdim=True) / w_out.sum(dim=(2, 3), keepdim=True).clamp_min(1e-4)
            mu_in = F.normalize(mu_in, p=2, dim=1, eps=1e-6)
            mu_out = F.normalize(mu_out, p=2, dim=1, eps=1e-6)
            sim_in = (f32 * mu_in).sum(dim=1, keepdim=True)
            sim_out = (f32 * mu_out).sum(dim=1, keepdim=True)
        return sim_in, sim_out

    def forward(
        self,
        image: torch.Tensor,
        feature: torch.Tensor,
        margin: torch.Tensor,
        frame: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        probes: dict[str, torch.Tensor],
        risk_map: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """执行候选点采样、5×15 定向微条带核验与双向残差合成。"""
        b, _, h, w = margin.shape
        weighted_normal, _, _, coherence = frame
        p0 = margin.detach().sigmoid()
        foreground = p0 >= 0.5

        normal_strength = (weighted_normal.square().sum(dim=1, keepdim=True) + 1e-6).sqrt()
        normal = weighted_normal / normal_strength
        reliability = (0.5 * (normal_strength.clamp(0.0, 1.0) + coherence.clamp(0.0, 1.0))).detach()

        gray = image.float().mean(dim=1, keepdim=True)
        gx, gy = fast_sobel2d(gray, self.k_sobel1)
        grad_n = gx * normal[:, :1] + gy * normal[:, 1:]
        sim_in, sim_out = self._prototype_similarities(feature, p0)

        u = risk_map.detach()
        s = probes["s_freq"].detach()
        canvas = torch.cat(
            (
                self.feat_compress(feature),
                gray,
                p0,
                probes["low_logits"].detach().sigmoid(),
                probes["high_logits"].detach().sigmoid(),
                u,
                s,
                grad_n,
                sim_in,
                sim_out,
            ),
            dim=1,
        )

        # 候选点采样（论文式 (7)）
        if self.pool_mode == "single":
            flat_idx, valid = single_pool_candidates(u, p0, total_quota=self.quota_per_pool * 2)
        else:
            flat_idx, valid = dual_pool_candidates(u, p0, foreground, quota=self.quota_per_pool)

        m = flat_idx.shape[1]
        bm = b * m

        def gather(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.flatten(2).gather(2, flat_idx[:, None].expand(-1, tensor.shape[1], -1))

        # 沿局部正交标架 (n, t) 构建 5×15 定向微条带采样网格
        nx, ny = gather(normal).unbind(1)
        tx, ty = -ny, nx
        xs, ys = (flat_idx % w).float(), (flat_idx // w).float()
        gx_s = xs[..., None] + nx[..., None] * self.n_grid_off + tx[..., None] * self.t_grid_off
        gy_s = ys[..., None] + ny[..., None] * self.n_grid_off + ty[..., None] * self.t_grid_off
        grid = torch.stack((2.0 * gx_s / (w - 1) - 1.0, 2.0 * gy_s / (h - 1) - 1.0), dim=-1)

        sampled = F.grid_sample(canvas, grid, mode="bilinear", padding_mode="border", align_corners=True)
        ribbon = sampled.permute(0, 2, 1, 3).contiguous().view(bm, canvas.shape[1], self.n_tang, self.n_ray)
        beam = torch.stack((ny, ny.abs()), dim=-1).view(bm, 2, 1, 1).expand(-1, -1, self.n_tang, self.n_ray)
        coord = self.coord_2d.expand(bm, 1, self.n_tang, self.n_ray)

        stripe = self.ribbon_net(torch.cat((ribbon, beam, coord), dim=1))
        inner = stripe[:, :, :, :7].mean((-2, -1))
        center = stripe[:, :, 2, 7]
        outer = stripe[:, :, :, 8:].mean((-2, -1))
        tangential = (stripe[:, :, 1:] - stripe[:, :, :-1]).abs().mean((-2, -1))
        scalar = torch.stack(
            (
                gather(reliability)[:, 0],
                gather(u)[:, 0],
                gather(s)[:, 0],
                ny,
                ny.abs(),
                gather(sim_in)[:, 0],
                gather(sim_out)[:, 0],
            ),
            dim=-1,
        ).reshape(bm, 7)

        descriptor = torch.cat((inner, center, outer, outer - inner, tangential, scalar), dim=-1)
        risk = self.risk_head(descriptor)
        raw = self.corr_head(torch.cat((descriptor, risk.sigmoid().detach()), dim=-1))
        risk, raw = (val.view(b, m, 2).transpose(1, 2) for val in (risk, raw))

        delta = synthesize_directional_residual(
            raw, risk, foreground, valid, flat_idx, margin.shape, self.res_smooth,
            use_area_gate=self.use_area_gate,
        )
        return delta, risk, flat_idx.masked_fill(~valid, -1)
