from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from adaptive_sampling_nn.types import Domain, Point, PointSet


class Problem(ABC):
    def __init__(self, bounds: list[list[float]]) -> None:
        self.domain = Domain(bounds=bounds)

    @property
    def dim(self) -> int:
        return self.domain.dim

    @abstractmethod
    def true_solution(self, coords: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def sample_evaluation_points(self, sample_size: int) -> torch.Tensor:
        eval_coords = torch.empty((sample_size, self.dim), dtype=torch.float64)
        for axis, (lower, upper) in enumerate(self.domain.bounds):
            eval_coords[:, axis] = torch.empty(sample_size, dtype=torch.float64).uniform_(lower, upper)
        return eval_coords

    def build_initial_point_set(self, n: int, jitter: float, seed: int) -> tuple[PointSet, int]:
        torch.manual_seed(seed)
        if self.dim == 1:
            return self._build_initial_point_set_1d(n=n, jitter=jitter), n + 1
        if self.dim == 2:
            return self._build_initial_point_set_2d(n=n, jitter=jitter), (n - 1) ** 2 + 8 * n
        raise ValueError(f"Unsupported dimension: {self.dim}")

    def _build_initial_point_set_1d(self, n: int, jitter: float) -> PointSet:
        x_min, x_max = self.domain.bounds[0]
        h = (x_max - x_min) / n
        grid = torch.linspace(x_min + h / 2, x_max - h / 2, n - 1, dtype=torch.float64)
        noise = (torch.rand_like(grid) - 0.5) * 2 * h * jitter
        jittered = grid + noise

        points = [
            Point(coords=torch.tensor([x], dtype=torch.float64), level=0, target_level=0, source="initial")
            for x in jittered
        ]
        points.append(Point(coords=torch.tensor([x_min], dtype=torch.float64), level=0, target_level=0, source="boundary", is_protected=True))
        points.append(Point(coords=torch.tensor([x_max], dtype=torch.float64), level=0, target_level=0, source="boundary", is_protected=True))
        return PointSet(points=points, domain=self.domain)

    def _build_initial_point_set_2d(self, n: int, jitter: float) -> PointSet:
        (x_min, x_max), (y_min, y_max) = self.domain.bounds
        h_x = (x_max - x_min) / n
        h_y = (y_max - y_min) / n
        grid_x = torch.linspace(x_min + h_x / 2, x_max - h_x / 2, n - 1, dtype=torch.float64)
        grid_y = torch.linspace(y_min + h_y / 2, y_max - h_y / 2, n - 1, dtype=torch.float64)
        xx, yy = torch.meshgrid(grid_x, grid_y, indexing="ij")
        interior = torch.stack([xx.flatten(), yy.flatten()], dim=1)
        noise = (torch.rand_like(interior) - 0.5) * 2
        jittered = interior + noise * torch.tensor([h_x * jitter, h_y * jitter], dtype=torch.float64)

        points = [
            Point(coords=pt.clone(), level=0, target_level=0, source="initial")
            for pt in jittered
        ]

        grid_xb = torch.linspace(x_min, x_max, 2 * n + 1, dtype=torch.float64)
        grid_yb = torch.linspace(y_min, y_max, 2 * n + 1, dtype=torch.float64)
        for y in [y_min, y_max]:
            for x in grid_xb:
                points.append(
                    Point(
                        coords=torch.tensor([x, y], dtype=torch.float64),
                        level=0,
                        target_level=0,
                        source="boundary",
                        is_protected=True,
                    )
                )
        for x in [x_min, x_max]:
            for y in grid_yb[1:-1]:
                points.append(
                    Point(
                        coords=torch.tensor([x, y], dtype=torch.float64),
                        level=0,
                        target_level=0,
                        source="boundary",
                        is_protected=True,
                    )
                )
        return PointSet(points=points, domain=self.domain)

