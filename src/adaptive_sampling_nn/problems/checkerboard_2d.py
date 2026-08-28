from __future__ import annotations

import torch

from adaptive_sampling_nn.problems.base import Problem


class Checkerboard2DProblem(Problem):
    def __init__(self, bounds: list[list[float]], freq: int = 6) -> None:
        super().__init__(bounds=bounds)
        self.freq = freq

    def true_solution(self, coords: torch.Tensor) -> torch.Tensor:
        x = coords[:, 0]
        y = coords[:, 1]
        return (torch.sin(self.freq * torch.pi * x) * torch.sin(self.freq * torch.pi * y)).unsqueeze(1)

