from __future__ import annotations

import torch
import torch.nn as nn


ACTIVATION_MAP: dict[str, type[nn.Module]] = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "sigmoid": nn.Sigmoid,
    "leaky_relu": nn.LeakyReLU,
    "identity": nn.Identity,
}


class MLPNet(nn.Module):
    def __init__(
        self,
        in_dim: int = 2,
        out_dim: int = 1,
        hidden_dim: int = 64,
        depth: int = 3,
        activation: str | list[str] | None = None,
    ) -> None:
        super().__init__()
        activations = self._normalize_activations(activation, depth)
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), ACTIVATION_MAP[activations[0]]()]

        for index in range(1, depth):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(ACTIVATION_MAP[activations[index]]())

        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def _normalize_activations(self, activation: str | list[str] | None, depth: int) -> list[str]:
        if activation is None:
            return ["tanh"] * depth
        if isinstance(activation, str):
            return [activation] * depth
        if len(activation) < depth:
            repeats = (depth + len(activation) - 1) // len(activation)
            return (activation * repeats)[:depth]
        return activation

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.net(coords)

