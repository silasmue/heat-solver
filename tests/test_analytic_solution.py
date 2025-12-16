import numpy as np

from config import SolverConfig, BoundaryCondition, InitialConditionConfig, OutputConfig
from heat_solver import solve


def analytic_sine_solution(x, t, alpha, L, k=1.0, A=1.0):
    """Analytic solution for u_t = alpha u_xx with sine initial condition and Dirichlet BC."""
    lambda_k = (k * np.pi / L) ** 2
    return A * np.exp(-alpha * lambda_k * t) * np.sin(k * np.pi * x / L)


def make_sine_config(scheme: str) -> SolverConfig:
    L = 1.0
    nx = 51
    alpha = 1.0
    dt = 1e-4
    t_final = 0.01
    return SolverConfig(
        L=L,
        nx=nx,
        t_final=t_final,
        dt=dt,
        alpha=alpha,
        scheme=scheme,
        bc_left=BoundaryCondition(btype="dirichlet", value=0.0),
        bc_right=BoundaryCondition(btype="dirichlet", value=0.0),
        init=InitialConditionConfig(
            itype="sine",
            params={"k": 1.0, "A": 1.0},
        ),
        output=OutputConfig(
            path="tests/tmp.npy",
            format="npy",
            save_every=1,
        ),
    )


def test_analytic_sine_crank_nicolson():
    cfg = make_sine_config("crank_nicolson")
    x, t, U = solve(cfg)

    u_exact = analytic_sine_solution(
        x=x,
        t=t[-1],
        alpha=cfg.alpha,
        L=cfg.L,
        k=1.0,
        A=1.0,
    )
    error = np.linalg.norm(U[-1, :] - u_exact, ord=np.inf)
    assert error < 5e-3