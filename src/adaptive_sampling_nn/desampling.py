from __future__ import annotations

import random

from adaptive_sampling_nn.types import Point, PointSet


def enforce_point_budget(
    point_set: PointSet,
    generated_children: list[Point],
    max_points: int,
    theta: float,
    downsample_fraction: float = 0.5,
) -> PointSet:
    if len(point_set.points) <= max_points:
        return point_set

    protected: list[Point] = []
    eligible: list[Point] = []
    fresh_children = list(generated_children)
    max_fresh = int(0.15 * max_points)

    if fresh_children:
        fresh_children = [point for point in fresh_children if point.indicator is not None]
        fresh_children.sort(key=lambda point: point.indicator, reverse=True)
        protected.extend(fresh_children[:max_fresh])
        eligible.extend(fresh_children[max_fresh:])

    fresh_ids = {id(point) for point in fresh_children}
    for point in point_set.points:
        if id(point) in fresh_ids:
            continue
        if point.is_protected:
            protected.append(point)
        elif point.indicator is not None:
            eligible.append(point)

    if len(eligible) < max_points:
        return point_set

    eligible.sort(key=lambda point: point.indicator, reverse=True)
    total_indicator = sum(point.indicator for point in eligible if point.indicator is not None)
    threshold = theta * total_indicator

    for point in eligible:
        point.level = max(0, point.level - 1)
        point.target_level = max(0, point.target_level - 1)

    kept: list[Point] = []
    running_sum = 0.0
    num_kept = 0
    for point in eligible:
        kept.append(point)
        running_sum += point.indicator or 0.0
        num_kept += 1
        if running_sum >= threshold or len(kept) >= int(0.1 * max_points):
            break

    leftover = eligible[num_kept:]
    keep_n = int(len(leftover) * downsample_fraction)
    downsampled = random.sample(leftover, keep_n) if keep_n > 0 else []
    final_points = kept + downsampled + protected

    while len(downsampled) > max_points:
        half_n = len(downsampled) // 2
        retained_half = downsampled[:half_n]
        for point in retained_half:
            point.level = max(0, point.level - 1)
            point.target_level = max(0, point.target_level - 1)
        downsampled = retained_half
        final_points = kept + protected + downsampled

    return PointSet(points=final_points, domain=point_set.domain)

