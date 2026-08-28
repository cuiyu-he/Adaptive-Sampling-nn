from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch


PointSource = Literal["initial", "boundary", "probe", "refined"]


@dataclass
class Point:
    coords: torch.Tensor
    level: int
    target_level: int
    source: PointSource
    indicator: float | None = None
    is_protected: bool = False

    def clone(self) -> "Point":
        return Point(
            coords=self.coords.clone(),
            level=self.level,
            target_level=self.target_level,
            source=self.source,
            indicator=self.indicator,
            is_protected=self.is_protected,
        )


@dataclass
class Domain:
    bounds: list[list[float]]

    @property
    def dim(self) -> int:
        return len(self.bounds)

    def flattened(self) -> list[float]:
        flat: list[float] = []
        for lower, upper in self.bounds:
            flat.extend([lower, upper])
        return flat


@dataclass
class PointSet:
    points: list[Point]
    domain: Domain

    @property
    def dim(self) -> int:
        return self.domain.dim

    def __len__(self) -> int:
        return len(self.points)

    def clone(self) -> "PointSet":
        return PointSet(points=[point.clone() for point in self.points], domain=self.domain)


@dataclass
class MarkingResult:
    refine: list[Point] = field(default_factory=list)
    over_resolved: list[Point] = field(default_factory=list)
    unchanged: list[Point] = field(default_factory=list)


@dataclass
class SamplingStepResult:
    point_set: PointSet
    refined_parents: list[Point]
    refined_children: list[Point]
    probe_points: list[Point]
    h0: float
