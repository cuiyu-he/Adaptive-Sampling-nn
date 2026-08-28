from __future__ import annotations

import os

import matplotlib.pyplot as plt
import torch

from adaptive_sampling_nn.types import Point


def plot_results_1d(
    points: list[Point],
    domain: list[list[float]],
    model,
    true_u_func,
    iteration: int,
    save_dir: str,
    refine_candidates: list[Point] | None = None,
    refined_children: list[Point] | None = None,
    resolution: int = 400,
) -> None:
    os.makedirs(save_dir, exist_ok=True)
    x_min, x_max = domain[0]
    x = torch.linspace(x_min, x_max, resolution, dtype=torch.float64).unsqueeze(1)
    device = next(model.parameters()).device
    x_device = x.to(device)
    with torch.no_grad():
        u_true = true_u_func(x_device).cpu()
        u_pred = model(x_device).cpu()
        error = (u_true - u_pred).abs()

    fig, axes = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    axes[0].plot(x.numpy(), u_true.numpy(), label="u(x)", linewidth=2)
    axes[0].plot(x.numpy(), u_pred.numpy(), label=r"$u_{\theta}(x)$", linewidth=2)
    xs = [point.coords[0].item() for point in points]
    with torch.no_grad():
        ys = [model(point.coords.unsqueeze(0).to(device)).item() for point in points]
    axes[0].scatter(xs, ys, s=20, c="black", alpha=0.7)
    if refine_candidates:
        with torch.no_grad():
            refine_values = [model(p.coords.unsqueeze(0).to(device)).item() for p in refine_candidates]
        axes[0].scatter([p.coords[0].item() for p in refine_candidates], refine_values, s=30, c="red")
    if refined_children:
        with torch.no_grad():
            child_values = [model(p.coords.unsqueeze(0).to(device)).item() for p in refined_children]
        axes[0].scatter([p.coords[0].item() for p in refined_children], child_values, s=30, c="orange", marker="^")
    axes[0].legend()
    axes[0].set_ylabel("u")

    axes[1].plot(x.numpy(), error.numpy(), linewidth=2)
    axes[1].scatter(xs, [0.0] * len(xs), s=20, c="black", alpha=0.7)
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("abs error")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"step_{iteration}_points_{len(points)}.png"), dpi=300)
    plt.close()
