from __future__ import annotations

import csv
import math
import os
import time

import torch
import torch.optim as optim
import wandb

from adaptive_sampling_nn.evaluator import evaluate_model
from adaptive_sampling_nn.losses import compute_weighted_data_loss
from adaptive_sampling_nn.plots.plot_1d import plot_results_1d
from adaptive_sampling_nn.plots.plot_2d import plot_results_2d, plot_results_3d
from adaptive_sampling_nn.sampler import AdaptiveSampler
from adaptive_sampling_nn.types import PointSet
from adaptive_sampling_nn.utils.paths import ensure_directory


class Trainer:
    def __init__(self, config: dict, problem, model) -> None:
        self.config = config
        self.problem = problem
        self.model = model.to(torch.float64)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        ensure_directory("outputs/logs")
        ensure_directory("outputs/checkpoints")
        ensure_directory("outputs/figures")
        self.log_path = "outputs/logs/training_log.csv"
        self.summary_log_path = "outputs/logs/training_summary.csv"
        self._initialize_logs()

        self.optimizer = optim.Adam(self.model.parameters(), lr=config["training"].get("lr", 0.005))
        self.sampler = AdaptiveSampler(
            domain_bounds=config["domain"]["parameters"]["bounds"],
            h0=config["sampling"]["h0"],
        )

    def _initialize_logs(self) -> None:
        with open(self.log_path, "w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(["epoch", "total_loss", "lr"])
        with open(self.summary_log_path, "w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(["epoch", "total_loss", "lr", "relative_l2", "num_points", "num_refined", "h0"])

    def train(self, point_set: PointSet, num_initial_points: int) -> None:
        train_cfg = self.config["training"]
        stopping_cfg = self.config["stopping_criteria"]
        adapt = self.config.get("adapt", True)
        accumulated_time = 0.0

        self._plot(point_set, iteration=0)
        for step in range(train_cfg.get("num_adaptive_iters", 100)):
            current_num_points = len(point_set.points)
            scaling_factor = math.log10(current_num_points / num_initial_points) + 1.0
            num_epochs = max(1, int(train_cfg.get("num_epochs_per_iter", 10) * scaling_factor))
            wandb.log({"num_epoch_in_step": num_epochs}, step=step)

            start_time = time.time()
            last_loss = None
            for epoch in range(num_epochs):
                self.optimizer.zero_grad()
                loss = compute_weighted_data_loss(point_set, self.model, self.problem.true_solution)
                loss.backward()
                self.optimizer.step()
                last_loss = loss
                global_epoch = step * train_cfg.get("num_epochs_per_iter", 10) + epoch + 1
                with open(self.log_path, "a", newline="", encoding="utf-8") as handle:
                    csv.writer(handle).writerow([global_epoch, loss.item(), self.optimizer.param_groups[0]["lr"]])

            assert last_loss is not None
            iteration_elapsed = time.time() - start_time
            accumulated_time += iteration_elapsed
            rel_error = evaluate_model(
                model=self.model,
                problem=self.problem,
                eval_sample_size=stopping_cfg.get("eval_sample_size", 1000),
            )
            wandb.log({"iteration_time": iteration_elapsed, "accumulated_time": accumulated_time, "loss": last_loss.item()}, step=step)

            refined_points = []
            refined_children = []
            if adapt:
                sample_result = self.sampler.adapt(point_set, self.model, self.problem.true_solution, self.config)
                point_set = sample_result.point_set
                refined_points = sample_result.refined_parents
                refined_children = sample_result.refined_children
                h0 = sample_result.h0
            else:
                h0 = self.config["sampling"]["h0"]

            wandb.log(
                {
                    "relative_error": rel_error,
                    "num_points": len(point_set.points),
                    "num_refined": len(refined_points),
                    "h0": h0,
                },
                step=step,
            )
            with open(self.summary_log_path, "a", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow(
                    [
                        step + 1,
                        last_loss.item(),
                        self.optimizer.param_groups[0]["lr"],
                        rel_error,
                        len(point_set.points),
                        len(refined_points),
                        h0,
                    ]
                )

            self._plot(point_set, iteration=step + 1, refine_candidates=refined_points, refined_children=refined_children)
            if rel_error < stopping_cfg.get("rel_error_tol", 0.01):
                break
            if len(point_set.points) > stopping_cfg.get("max_points", 10000):
                break

        torch.save(self.model.state_dict(), "outputs/checkpoints/model_final.pth")

    def _plot(self, point_set: PointSet, iteration: int, refine_candidates=None, refined_children=None) -> None:
        if point_set.dim == 1:
            plot_results_1d(
                points=point_set.points,
                domain=point_set.domain.bounds,
                model=self.model,
                true_u_func=self.problem.true_solution,
                iteration=iteration,
                save_dir="outputs/figures",
                refine_candidates=refine_candidates,
                refined_children=refined_children,
            )
        else:
            plot_results_2d(
                points=point_set.points,
                domain=point_set.domain.bounds,
                model=self.model,
                true_u_func=self.problem.true_solution,
                iteration=iteration,
                save_dir="outputs/figures",
                refine_candidates=refine_candidates,
                refined_children=refined_children,
            )
            plot_results_3d(
                points=point_set.points,
                domain=point_set.domain.bounds,
                model=self.model,
                true_u_func=self.problem.true_solution,
                iteration=iteration,
                save_dir="outputs/figures",
            )

