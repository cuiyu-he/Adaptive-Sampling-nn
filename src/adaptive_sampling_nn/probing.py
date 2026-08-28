from __future__ import annotations

import torch

from adaptive_sampling_nn.types import Point, PointSet


def random_add_from_domain(point_set: PointSet, num_points: int) -> list[Point]:
    if num_points <= 0:
        return []

    created: list[Point] = []
    for _ in range(num_points):
        coords = []
        for lower, upper in point_set.domain.bounds:
            coords.append(torch.empty(1, dtype=torch.float64).uniform_(lower, upper))
        created.append(
            Point(
                coords=torch.cat(coords),
                level=1,
                target_level=1,
                source="probe",
                is_protected=False,
            )
        )
    return created

