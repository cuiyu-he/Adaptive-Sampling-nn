from __future__ import annotations

import torch

from adaptive_sampling_nn.problems.base import Problem


class Function1DProblem(Problem):
    def __init__(self, case: str, bounds: list[list[float]]) -> None:
        super().__init__(bounds=bounds)
        self.case = case

    def true_solution(self, coords: torch.Tensor) -> torch.Tensor:
        x = coords.view(-1)
        if self.case == "boundary_layer":
            u = (1 - torch.exp(-20 * x)) / (1 - torch.exp(torch.tensor(-20.0, dtype=x.dtype, device=x.device)))
        elif self.case == "high_freq":
            u = torch.sin(10 * torch.pi * x)
        elif self.case == "abs_kink":
            u = torch.abs(x - 0.5)
        elif self.case == "step":
            u = (x >= 0.5).to(dtype=x.dtype)
        elif self.case == "sqrt_singularity":
            u = torch.sqrt(x)
        elif self.case == "xlogx_singularity":
            x_safe = torch.clamp(x, min=1e-6)
            u = x_safe * torch.log(x_safe)
        elif self.case == "gaussian_spike":
            sigma = 0.01
            u = torch.exp(-((x - 0.7) ** 2) / sigma**2)
        else:
            raise ValueError(f"Unknown 1D function case: {self.case}")
        return u.unsqueeze(1)

