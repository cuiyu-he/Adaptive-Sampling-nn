from __future__ import annotations

import argparse

import torch
import wandb

from adaptive_sampling_nn.config import load_config
from adaptive_sampling_nn.model import MLPNet
from adaptive_sampling_nn.problems import build_problem
from adaptive_sampling_nn.trainer import Trainer
from adaptive_sampling_nn.utils.seed import set_seed


def run_experiment(config_path: str) -> None:
    torch.set_default_dtype(torch.float64)
    config = load_config(config_path)
    problem = build_problem(config)
    seed = config["grid"]["seed"]
    set_seed(seed)
    point_set, num_initial_points = problem.build_initial_point_set(
        n=config["grid"]["n"],
        jitter=config["grid"]["jitter"],
        seed=seed,
    )

    model_cfg = config["model"]
    model = MLPNet(
        in_dim=model_cfg["in_dim"],
        out_dim=model_cfg["out_dim"],
        hidden_dim=model_cfg["hidden_dim"],
        depth=model_cfg["depth"],
        activation=model_cfg["activation"],
    )

    wandb.init(
        project="AdaptiveNNPDE",
        config=config,
        name=config["logging"]["run_name"],
        save_code=True,
    )
    wandb.watch(model, log="all", log_freq=100)
    trainer = Trainer(config=config, problem=problem, model=model)
    trainer.train(point_set=point_set, num_initial_points=num_initial_points)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/high_freq_1d.yaml")
    args = parser.parse_args()
    run_experiment(args.config)

