from __future__ import annotations

import math

import numpy as np
import torch

from adaptive_sampling_nn.types import MarkingResult, Point, PointSet


def mark_points(point_set: PointSet, h0: float, max_level: int | None = None) -> MarkingResult:
    indicators = np.array([point.indicator for point in point_set.points], dtype=float)
    levels = np.array([point.level for point in point_set.points], dtype=int)
    mean_indicator = indicators.mean()
    if mean_indicator <= 1e-6:
        return MarkingResult(refine=[], over_resolved=[], unchanged=point_set.points.copy())

    normalized = indicators / mean_indicator
    level_targets = np.maximum(
        0,
        np.floor(np.log2(h0 * (len(point_set.points) * normalized) ** (1 / point_set.dim))).astype(int),
    )
    if max_level is not None:
        level_targets = np.clip(level_targets, 0, max_level)

    result = MarkingResult()
    for point, target_level in zip(point_set.points, level_targets):
        point.target_level = int(target_level)
        if target_level > point.level:
            result.refine.append(point)
        elif target_level < point.level:
            result.over_resolved.append(point)
        else:
            result.unchanged.append(point)
    return result


def update_levels_from_h0(point_set: PointSet, current_h0: float) -> float:
    updated_h0 = len(point_set.points) ** (-1.0 / point_set.dim)
    delta_log = math.log2(updated_h0 / current_h0)
    for point in point_set.points:
        point.level = max(0, int(math.floor(point.level + delta_log)))
    return updated_h0


def project_to_domain(coords: torch.Tensor, bounds_tensor: torch.Tensor) -> torch.Tensor:
    lower = bounds_tensor[:, 0].to(coords.device)
    upper = bounds_tensor[:, 1].to(coords.device)
    return torch.max(torch.min(coords, upper), lower)


def get_parent_boundary_mask(coords: torch.Tensor, bounds_tensor: torch.Tensor) -> torch.Tensor:
    lower = bounds_tensor[:, 0].to(coords.device)
    upper = bounds_tensor[:, 1].to(coords.device)
    return torch.isclose(coords, lower, atol=1e-12) | torch.isclose(coords, upper, atol=1e-12)


def is_inside_domain(coords: torch.Tensor, bounds_tensor: torch.Tensor) -> bool:
    lower = bounds_tensor[:, 0].to(coords.device)
    upper = bounds_tensor[:, 1].to(coords.device)
    return torch.all((coords >= lower) & (coords <= upper)).item()


def snap_to_domain_faces(coords: torch.Tensor, boundary_mask: torch.Tensor, bounds_tensor: torch.Tensor) -> torch.Tensor:
    lower = bounds_tensor[:, 0].to(coords.device)
    upper = bounds_tensor[:, 1].to(coords.device)
    snapped = coords.clone()
    for axis in range(coords.shape[0]):
        if boundary_mask[axis]:
            if coords[axis] < lower[axis]:
                snapped[axis] = lower[axis]
            elif coords[axis] > upper[axis]:
                snapped[axis] = upper[axis]
    return snapped


def recursive_refine(
    point: Point,
    h0: float,
    dim: int,
    bounds_tensor: torch.Tensor,
    model,
    true_u_func,
    lambda_grad: float,
    m: int,
    max_level: int,
) -> list[Point]:
    h_child = h0 / (2 ** (point.level + 1))
    x = point.coords.detach().requires_grad_(True)
    u_pred = model(x.unsqueeze(0))
    u_true = true_u_func(x.unsqueeze(0))
    err = (u_pred - u_true).abs().squeeze()
    if lambda_grad > 0.0:
        grad_u = torch.autograd.grad(
            outputs=u_pred.sum(),
            inputs=x,
            create_graph=False,
            retain_graph=False,
            only_inputs=True,
        )[0]
        indicator = err**2 + lambda_grad * grad_u.norm()
    else:
        indicator = err**2

    if point.level >= point.target_level or point.level >= max_level:
        return [
            Point(
                coords=x.detach(),
                level=point.level,
                target_level=point.target_level,
                source="refined",
                indicator=indicator.item(),
            )
        ]

    descendants: list[Point] = []
    parent_error = point.indicator or 1e-12
    for _ in range(m):
        direction = torch.randn(dim, dtype=torch.float64)
        direction = direction / direction.norm()
        radius = 2 * torch.rand(1).item() - 1
        x_child = (x + h_child * radius * direction).detach().requires_grad_(True)
        u_pred_child = model(x_child.unsqueeze(0))
        u_true_child = true_u_func(x_child.unsqueeze(0))
        err_child = (u_pred_child - u_true_child).abs().squeeze()
        if lambda_grad > 0.0:
            grad_child = torch.autograd.grad(
                outputs=u_pred_child.sum(),
                inputs=x_child,
                create_graph=False,
                retain_graph=False,
                only_inputs=True,
            )[0]
            indicator_child = err_child**2 + lambda_grad * grad_child.norm()
        else:
            indicator_child = err_child**2

        e_child = (u_true_child - u_pred_child).pow(2).item()
        ratio = max(e_child / max(parent_error, 1e-12), 1e-12)
        child_target = point.target_level + int(torch.floor((1 / dim) * torch.log2(torch.tensor(ratio))).item())
        child_target = min(child_target, max_level)
        child = Point(
            coords=x_child.detach(),
            level=point.level + 1,
            target_level=child_target,
            source="refined",
            indicator=indicator_child.item(),
        )
        if child.target_level > child.level and child.target_level < max_level:
            descendants.extend(
                recursive_refine(
                    point=child,
                    h0=h0,
                    dim=dim,
                    bounds_tensor=bounds_tensor,
                    model=model,
                    true_u_func=true_u_func,
                    lambda_grad=lambda_grad,
                    m=m,
                    max_level=max_level,
                )
            )
        else:
            descendants.append(child)
    return descendants


def refine_all_points(
    points_to_refine: list[Point],
    point_set: PointSet,
    h0: float,
    model,
    true_u_func,
    lambda_grad: float,
    m: int,
    max_level: int,
) -> list[Point]:
    refined_points: list[Point] = []
    bounds_tensor = torch.tensor(point_set.domain.bounds, dtype=torch.float64)
    for point in points_to_refine:
        boundary_mask = get_parent_boundary_mask(point.coords, bounds_tensor)
        children = recursive_refine(
            point=point,
            h0=h0,
            dim=point_set.dim,
            bounds_tensor=bounds_tensor,
            model=model,
            true_u_func=true_u_func,
            lambda_grad=lambda_grad,
            m=m,
            max_level=max_level,
        )
        processed_children: list[Point] = []
        for child in children:
            coords = child.coords
            if boundary_mask.any():
                coords = snap_to_domain_faces(coords, boundary_mask, bounds_tensor)
            if is_inside_domain(coords, bounds_tensor):
                child.coords = coords
                processed_children.append(child)

        if point_set.dim == 1 and boundary_mask.any() and processed_children:
            boundary_child = processed_children[0]
            boundary_child.coords = point.coords.detach().clone()
            boundary_child.is_protected = True
            refined_points.append(boundary_child)
        else:
            refined_points.extend(processed_children)
    return refined_points

