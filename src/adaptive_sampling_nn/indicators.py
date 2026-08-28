from __future__ import annotations

import torch

from adaptive_sampling_nn.types import PointSet


def compute_indicators(point_set: PointSet, model, true_u_func, lambda_grad: float) -> None:
    coords = torch.stack([point.coords for point in point_set.points], dim=0).detach().requires_grad_(True)
    device = next(model.parameters()).device
    coords = coords.to(device)
    u_pred = model(coords)
    u_true = true_u_func(coords)
    error = (u_true - u_pred).pow(2).squeeze()

    if lambda_grad > 0.0:
        grads = torch.autograd.grad(
            outputs=u_pred.sum(),
            inputs=coords,
            create_graph=False,
            retain_graph=False,
            only_inputs=True,
        )[0]
        grad_norm = torch.linalg.norm(grads, dim=1)
        indicators = error + lambda_grad * grad_norm
    else:
        indicators = error

    for index, point in enumerate(point_set.points):
        point.indicator = indicators[index].item()

