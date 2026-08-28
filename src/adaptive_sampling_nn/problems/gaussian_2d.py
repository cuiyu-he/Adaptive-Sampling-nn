from __future__ import annotations

import torch

from adaptive_sampling_nn.problems.base import Problem


class Gaussian2DProblem(Problem):
    def true_solution(self, coords: torch.Tensor) -> torch.Tensor:
        x = coords[:, 0]
        y = coords[:, 1]
        r2 = (x - 0.5) ** 2 + (y - 0.5) ** 2
        return torch.exp(-1000 * r2).unsqueeze(1)

