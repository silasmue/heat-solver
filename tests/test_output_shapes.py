import os
from pathlib import Path

import numpy as np

from config import SolverConfig, BoundaryCondition, InitialConditionConfig, OutputConfig
from heat_solver import solve
from io_utils import save_results


def test_output_file_created_and_shape(tmp_path):
    out_file = tmp_path / "solution.npy"

    cfg = SolverConfig(
        L=1.0,
        nx=21,
        t_final=0.01,
        dt=1e-4,
        alpha=1.0,
        scheme="explicit_euler",
        bc_left=BoundaryCondition(btype="dirichlet", value=0.0),
        bc_right=BoundaryCondition(btype="dirichlet", value=0.0),
        init=InitialConditionConfig(itype="gaussian", params={"x0": 0.5, "sigma": 0.1, "A": 1.0}),
        output=OutputConfig(path=out_file, format="npy", save_every=1),
    )

    x, t, U = solve(cfg)
    path_written = save_results(x, t, U, cfg)

    assert path_written.exists()
    data = np.load(path_written, allow_pickle=True).item()
    assert data["U"].shape == (t.size, x.size)