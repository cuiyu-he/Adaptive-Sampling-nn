from __future__ import annotations

import torch

from adaptive_sampling_nn.problems.base import Problem


def evaluate_model(model, problem: Problem, eval_sample_size: int) -> float:
    with torch.no_grad():
        eval_coords = problem.sample_evaluation_points(eval_sample_size)
        device = next(model.parameters()).device
        eval_coords = eval_coords.to(device)
        u_pred = model(eval_coords)
        u_true = problem.true_solution(eval_coords)
        abs_error = (u_pred - u_true).abs()
        rel_error = abs_error.norm() / u_true.norm()
        return rel_error.item()

