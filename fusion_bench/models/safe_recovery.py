from typing import Optional

import torch
from torch import Tensor, nn

from fusion_bench.method.safe_merge.utils import svd


class PatchDecorator(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int, device, dtype):
        super().__init__()
        rank = max(int(rank), 1)
        self.A = nn.Parameter(torch.zeros(rank, in_features, device=device, dtype=dtype))
        self.B = nn.Parameter(torch.zeros(out_features, rank, device=device, dtype=dtype))
        nn.init.normal_(self.A, std=0.02)
        nn.init.zeros_(self.B)

    def forward(self, x: Tensor) -> Tensor:
        return (x @ self.B) @ self.A


class MaskedRecovery(nn.Module):
    @property
    def weight(self):
        return self.base_model.weight

    @weight.setter
    def weight(self, v):
        self.base_model.weight = v

    @property
    def bias(self):
        return getattr(self.base_model, "bias", None)

    @bias.setter
    def bias(self, v):
        if hasattr(self.base_model, "bias"):
            self.base_model.bias = v

    @property
    def in_features(self):
        return getattr(self.base_model, "in_features", None)

    @property
    def out_features(self):
        return getattr(self.base_model, "out_features", None)

    def __init__(
        self,
        base_model,
        gen_model,
        task_tv,
        previous_merged_tv,
        rank,
        null_rank,
        grad_rank,
        accelerator,
        patch_keep_ratio: float = 0.3,
        alpha: float = 0.0,
        gamma: float = 1.0,
        beta: float = 1.0,
        eta: float = 1.0,
        decoration_scale: float = 1.0,
        gen_score_rank: int = 128,
        task_score_rank: int = 128,
        mask_mode: str = "risk",
    ):
        super().__init__()
        self.base_model = base_model.requires_grad_(False)
        self.gen_model = gen_model.requires_grad_(False) if gen_model is not None else self.base_model
        self.task_tv = nn.Linear(self.in_features, self.out_features, bias=False).to(accelerator)
        self.task_tv.weight.data = task_tv
        self.task_tv.requires_grad_(False)
        self.prev_tv = previous_merged_tv
        self.patch_keep_ratio = float(patch_keep_ratio)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.beta = float(beta)
        self.eta = float(eta)
        self.decoration_scale = float(decoration_scale)
        if mask_mode != "risk":
            raise ValueError("Table 1 uses risk masking")

        _, _, pre_V = svd(previous_merged_tv, full_matrices=False)
        _, _, task_V = svd(task_tv, full_matrices=False)
        _, _, gen_V_full = svd(self.gen_model.weight.data, full_matrices=False)
        if null_rank > 0:
            null_r = max(int(null_rank), 1)
            pre_V = pre_V[:, :null_r]
            gen_V = gen_V_full[:, :null_r]
        else:
            pre_V = None
            gen_V = None
        gen_V_score = gen_V_full[:, :gen_score_rank]
        task_V_score = task_V[:, :task_score_rank]
        task_V_grad = task_V[:, : max(int(grad_rank), 1)] if grad_rank > 0 else None

        self.G_old = pre_V @ pre_V.T if pre_V is not None else None
        self.G_new = task_V_grad @ task_V_grad.T if task_V_grad is not None else None
        self.G_gen = gen_V @ gen_V.T if gen_V is not None else None
        self.G_pres = self._compose_preservation_curvature()
        self.Q_gen, self.Q_new = self._build_orth_bases(gen_V_score, task_V_score)
        self.gen_subspace_rank = self.Q_gen.shape[1] if self.Q_gen is not None else 1
        self.new_subspace_rank = self.Q_new.shape[1] if self.Q_new is not None else 1

        self.mask = self._build_mask(task_tv)

        self.decorator = PatchDecorator(
            self.in_features,
            self.out_features,
            rank,
            device=task_tv.device,
            dtype=task_tv.dtype,
        )

    def _compose_preservation_curvature(self):
        if self.G_old is None and self.G_gen is None:
            return None
        if self.G_old is None:
            return self.eta * self.G_gen
        if self.G_gen is None:
            return self.G_old
        return (1 - self.eta) * self.G_old + self.eta * self.G_gen

    @staticmethod
    def _build_orth_bases(
        gen_V: Optional[Tensor], task_V: Optional[Tensor]
    ) -> tuple[Optional[Tensor], Optional[Tensor]]:
        if gen_V is None or gen_V.numel() == 0:
            Q_gen = None
        else:
            Q_gen, _ = torch.linalg.qr(gen_V, mode="reduced")

        if task_V is None or task_V.numel() == 0:
            return Q_gen, None

        if Q_gen is not None:
            task_V = task_V - Q_gen @ (Q_gen.T @ task_V)
        if task_V.norm() < 1e-8:
            return Q_gen, None

        Q_new, _ = torch.linalg.qr(task_V, mode="reduced")
        return Q_gen, Q_new

    @staticmethod
    def _orth_project(weight: Tensor, basis: Optional[Tensor]) -> Tensor:
        if basis is None:
            return torch.zeros_like(weight)
        return weight @ basis @ basis.T

    def _build_mask(self, task_tv: Tensor) -> Tensor:
        keep_ratio = min(max(self.patch_keep_ratio, 0.0), 1.0)
        gen_score = self._orth_project(task_tv, self.Q_gen).pow(2) / self.gen_subspace_rank
        new_score = self._orth_project(task_tv, self.Q_new).pow(2) / self.new_subspace_rank
        risk = self.gamma * gen_score - self.beta * new_score
        flat_risk = risk.flatten()
        risk_threshold = torch.quantile(flat_risk, keep_ratio)
        return (risk <= risk_threshold).to(task_tv.dtype)

    def solve_lora(self, lambda_new_weight: float = 0.7, lambda_reg: float = 0.1):
        task_weight = self.task_tv.weight
        deco_A = self.decorator.A
        deco_B = self.decorator.B
        loss = torch.tensor(0.0, device=task_weight.device, dtype=task_weight.dtype)

        masked_task = task_weight * self.mask
        decorator_weight = (deco_B @ deco_A) * (self.mask)
        delta_tilde = masked_task + decorator_weight * self.decoration_scale

        new_loss = None
        residual_loss = None
        if self.G_new is not None:
            target_new = task_weight @ self.G_new
            pred_new = (self.prev_tv + delta_tilde) @ self.G_new
            new_loss = torch.sum((target_new - pred_new) ** 2)

        if self.G_pres is not None:
            pred_old = delta_tilde @ self.G_pres
            residual_loss = torch.sum(pred_old**2)

        weight = min(max(float(lambda_new_weight), 0.0), 1.0)
        loss = loss + weight * new_loss + (1.0 - weight) * residual_loss

        loss = loss + lambda_reg * torch.sum(decorator_weight.pow(2))
        return loss

    def merge_to_base(self):
        with torch.no_grad():
            masked_patch = self.task_tv.weight.data * self.mask
            decoration = (self.decorator.B @ self.decorator.A).data * (self.mask)
            merged_w = (
                self.base_model.weight.data
                + masked_patch
                + decoration * self.decoration_scale
            )
        return merged_w
