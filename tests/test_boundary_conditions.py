import numpy as np

from config import SolverConfig, BoundaryCondition, InitialConditionConfig, OutputConfig
from heat_solver import solve


def test_dirichlet_boundary_conditions():
    cfg = SolverConfig(
        L=1.0,
        nx=21,
        t_final=0.01,
        dt=1e-4,
        alpha=1.0,
        scheme="explicit_euler",
        bc_left=BoundaryCondition(btype="dirichlet", value=2.0),
        bc_right=BoundaryCondition(btype="dirichlet", value=-1.0),
        init=InitialConditionConfig(itype="step", params={"x_mid": 0.5, "A_left": 0.0, "A_right": 0.0}),
        output=OutputConfig(path="tests/tmp_bc.npy", format="npy", save_every=1),
    )

    x, t, U = solve(cfg)
    # Check boundaries at multiple times
    assert np.allclose(U[:, 0], 2.0, atol=1e-10)
    assert np.allclose(U[:, -1], -1.0, atol=1e-10)