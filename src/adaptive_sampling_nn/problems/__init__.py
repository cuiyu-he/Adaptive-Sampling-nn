from adaptive_sampling_nn.problems.base import Problem
from adaptive_sampling_nn.problems.checkerboard_2d import Checkerboard2DProblem
from adaptive_sampling_nn.problems.function_1d import Function1DProblem
from adaptive_sampling_nn.problems.gaussian_2d import Gaussian2DProblem


def build_problem(config):
    name = config["problem"]["name"]
    if name == "function_1d":
        return Function1DProblem(case=config["problem"]["case"], bounds=config["domain"]["parameters"]["bounds"])
    if name == "gaussian_2d":
        return Gaussian2DProblem(bounds=config["domain"]["parameters"]["bounds"])
    if name == "checkerboard_2d":
        return Checkerboard2DProblem(bounds=config["domain"]["parameters"]["bounds"])
    raise ValueError(f"Unsupported problem name: {name}")

