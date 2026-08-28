from __future__ import annotations

import torch

from adaptive_sampling_nn.types import PointSet


def compute_data_loss(point_set: PointSet, model, true_u_func) -> torch.Tensor:
    coords = torch.stack([point.coords for point in point_set.points], dim=0)
    device = next(model.parameters()).device
    coords = coords.to(device)
    u_pred = model(coords)
    u_true = true_u_func(coords)
    return torch.nn.functional.mse_loss(u_pred, u_true)


def compute_weighted_data_loss(
    point_set: PointSet,
    model,
    true_u_func,
) -> torch.Tensor:
    coords = torch.stack([point.coords for point in point_set.points], dim=0)
    device = next(model.parameters()).device
    coords = coords.to(device)
    u_pred = model(coords)
    u_true = true_u_func(coords)
    levels = torch.tensor([point.level for point in point_set.points], dtype=torch.float64, device=device)
    weights = torch.pow(2.0, -point_set.dim * levels)
    error_sq = ((u_pred - u_true) ** 2).squeeze()
    return (weights * error_sq).mean()
