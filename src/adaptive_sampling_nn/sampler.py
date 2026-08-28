from __future__ import annotations

from dataclasses import dataclass, field

from adaptive_sampling_nn.desampling import enforce_point_budget
from adaptive_sampling_nn.indicators import compute_indicators
from adaptive_sampling_nn.probing import random_add_from_domain
from adaptive_sampling_nn.refinement import mark_points, refine_all_points, update_levels_from_h0
from adaptive_sampling_nn.types import PointSet, SamplingStepResult


@dataclass
class AdaptiveSampler:
    domain_bounds: list[list[float]]
    h0: float
    current_point_set: PointSet | None = None
    generated_children: list = field(default_factory=list)

    def adapt(self, point_set: PointSet, model, true_u_func, config: dict) -> SamplingStepResult:
        if self.current_point_set is None:
            self.current_point_set = point_set.clone()

        desampling_cfg = config["desampling"]
        kept_point_set = enforce_point_budget(
            point_set=self.current_point_set,
            generated_children=self.generated_children,
            max_points=desampling_cfg.get("max_points", 20),
            theta=desampling_cfg.get("theta", 0.5),
        )

        random_cfg = config["random_add"]
        num_random = (
            int(len(point_set.points) * random_cfg.get("p", 0))
            if random_cfg.get("p", 0) > 0
            else random_cfg.get("N", 0)
        )
        probe_points = random_add_from_domain(kept_point_set, num_random)
        working_set = PointSet(points=kept_point_set.points + probe_points, domain=kept_point_set.domain)

        self.h0 = update_levels_from_h0(working_set, self.h0)
        indicator_cfg = config["indicator"]
        compute_indicators(
            point_set=working_set,
            model=model,
            true_u_func=true_u_func,
            lambda_grad=indicator_cfg.get("lambda_grad", 0.0),
        )

        refinement_cfg = config["refinement"]
        marking = mark_points(working_set, h0=self.h0, max_level=refinement_cfg.get("max_level", 10))
        survivors = marking.unchanged + marking.over_resolved
        refined_children = refine_all_points(
            points_to_refine=marking.refine,
            point_set=working_set,
            h0=self.h0,
            model=model,
            true_u_func=true_u_func,
            lambda_grad=indicator_cfg.get("lambda_grad", 0.0),
            m=refinement_cfg.get("m", 2 ** working_set.dim),
            max_level=refinement_cfg.get("max_level", 10),
        )
        final_point_set = PointSet(
            points=refined_children + survivors + marking.refine,
            domain=working_set.domain,
        )
        self.current_point_set = final_point_set
        self.generated_children = refined_children
        return SamplingStepResult(
            point_set=final_point_set,
            refined_parents=marking.refine,
            refined_children=refined_children,
            probe_points=probe_points,
            h0=self.h0,
        )

