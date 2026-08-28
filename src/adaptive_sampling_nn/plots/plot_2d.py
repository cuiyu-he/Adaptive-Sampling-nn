from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from adaptive_sampling_nn.types import Point


def plot_results_2d(
    points: list[Point],
    domain: list[list[float]],
    model,
    true_u_func,
    iteration: int,
    save_dir: str,
    refine_candidates: list[Point] | None = None,
    refined_children: list[Point] | None = None,
    resolution: int = 200,
) -> None:
    os.makedirs(save_dir, exist_ok=True)
    (x_min, x_max), (y_min, y_max) = domain
    x = torch.linspace(x_min, x_max, resolution, dtype=torch.float64)
    y = torch.linspace(y_min, y_max, resolution, dtype=torch.float64)
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    grid = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)
    device = next(model.parameters()).device
    grid_device = grid.to(device)
    with torch.no_grad():
        u_true = true_u_func(grid_device).reshape(resolution, resolution).cpu()
        u_pred = model(grid_device).reshape(resolution, resolution).cpu()
        error = (u_true - u_pred).abs()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    im0 = axes[0].imshow(u_pred.numpy(), extent=[x_min, x_max, y_min, y_max], origin="lower")
    axes[0].set_title(r"$u_{\theta}(x,y)$")
    plt.colorbar(im0, ax=axes[0])
    im1 = axes[1].imshow(error.numpy(), extent=[x_min, x_max, y_min, y_max], origin="lower")
    axes[1].set_title(r"$|u - u_{\theta}|$")
    plt.colorbar(im1, ax=axes[1])
    xs = [point.coords[0].item() for point in points]
    ys = [point.coords[1].item() for point in points]
    axes[0].scatter(xs, ys, s=5, c="white", alpha=0.8, edgecolors="black", linewidths=0.5)
    axes[1].scatter(xs, ys, s=5, c="white", alpha=0.8, edgecolors="black", linewidths=0.5)
    if refine_candidates:
        axes[0].scatter([p.coords[0].item() for p in refine_candidates], [p.coords[1].item() for p in refine_candidates], s=20, c="red")
        axes[1].scatter([p.coords[0].item() for p in refine_candidates], [p.coords[1].item() for p in refine_candidates], s=20, c="red")
    if refined_children:
        axes[0].scatter([p.coords[0].item() for p in refined_children], [p.coords[1].item() for p in refined_children], s=20, c="orange", marker="^")
        axes[1].scatter([p.coords[0].item() for p in refined_children], [p.coords[1].item() for p in refined_children], s=20, c="orange", marker="^")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"step_{iteration}_points_{len(points)}.png"), dpi=300)
    plt.close()

    if iteration == 0:
        fig_true, ax_true = plt.subplots(figsize=(6, 5))
        im = ax_true.imshow(u_true.numpy(), extent=[x_min, x_max, y_min, y_max], origin="lower")
        ax_true.set_title(r"$u(x,y)$")
        plt.colorbar(im, ax=ax_true)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "ground_truth.png"), dpi=300)
        plt.close()


def plot_results_3d(
    points: list[Point],
    domain: list[list[float]],
    model,
    true_u_func,
    iteration: int,
    save_dir: str,
    resolution: int = 200,
) -> None:
    os.makedirs(save_dir, exist_ok=True)
    (x_min, x_max), (y_min, y_max) = domain
    x = torch.linspace(x_min, x_max, resolution, dtype=torch.float64)
    y = torch.linspace(y_min, y_max, resolution, dtype=torch.float64)
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    grid = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)
    device = next(model.parameters()).device
    grid_device = grid.to(device)
    with torch.no_grad():
        u_true = true_u_func(grid_device).reshape(resolution, resolution).cpu().numpy()
        u_pred = model(grid_device).reshape(resolution, resolution).cpu().numpy()
        error = np.abs(u_true - u_pred)

    fig = plt.figure(figsize=(18, 5))
    for index, (values, title) in enumerate(
        [(u_true, "u(x,y)"), (u_pred, r"$u_{\theta}(x,y)$"), (error, r"$|u-u_{\theta}|$")],
        start=1,
    ):
        axis = fig.add_subplot(1, 3, index, projection="3d")
        axis.plot_surface(xx.numpy(), yy.numpy(), values, cmap="viridis", edgecolor="none", alpha=0.9)
        axis.set_title(title)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_zlabel("u")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"step_{iteration}_3d_{len(points)}.png"), dpi=300)
    plt.close()
