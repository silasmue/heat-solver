"""Finite-difference solvers for the 1D heat equation.

We solve:
    u_t = alpha * u_xx,  x in [0, L], t > 0

with user-defined boundary conditions (Dirichlet or Neumann) at x=0 and x=L,
and a configurable initial condition u(x, 0) = u0(x).

Two time-integration schemes are provided:
- explicit_euler   : simple, conditionally stable (dt restricted by CFL).
- crank_nicolson   : implicit, unconditionally stable for this PDE (preferred
                     for long-time simulations or fine spatial grids).
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from config import BoundaryCondition, SolverConfig


@dataclass
class Grid:
    """Spatial and temporal grid."""

    x: np.ndarray
    t: np.ndarray
    dx: float
    dt: float


def build_grid(cfg: SolverConfig) -> Grid:
    """Construct spatial and temporal grids from configuration."""
    x = np.linspace(0.0, cfg.L, cfg.nx)
    n_steps = int(round(cfg.t_final / cfg.dt))
    t = np.linspace(0.0, cfg.t_final, n_steps + 1)
    dx = x[1] - x[0]
    return Grid(x=x, t=t, dx=dx, dt=cfg.dt)


def initial_condition(x: np.ndarray, cfg: SolverConfig) -> np.ndarray:
    """Evaluate the initial condition u(x, 0) based on configuration."""
    itype = cfg.init.itype
    p = cfg.init.params

    if itype == "gaussian":
        x0 = p.get("x0", 0.5 * cfg.L)
        sigma = p.get("sigma", 0.1 * cfg.L)
        A = p.get("A", 1.0)
        return A * np.exp(-((x - x0) ** 2) / (2.0 * sigma**2))

    if itype == "step":
        x_mid = p.get("x_mid", 0.5 * cfg.L)
        A_left = p.get("A_left", 1.0)
        A_right = p.get("A_right", 0.0)
        u0 = np.where(x <= x_mid, A_left, A_right)
        return u0

    if itype == "sine":
        # typical analytic test: sin(k*pi*x/L)
        k = p.get("k", 1.0)
        A = p.get("A", 1.0)
        return A * np.sin(k * np.pi * x / cfg.L)

    raise ValueError(f"Unknown initial condition type: {itype}")


def apply_boundary_conditions(u: np.ndarray, cfg: SolverConfig, dx: float) -> None:
    """Apply boundary conditions to solution array in-place.

    Dirichlet: u(0) = value, u(L) = value
    Neumann:   du/dx(0) = value, implemented via ghost-point approach
               u_1 - u_0 = dx * value  ->  u_0 = u_1 - dx * value
    """
    # Left boundary
    if cfg.bc_left.btype == "dirichlet":
        u[0] = cfg.bc_left.value
    elif cfg.bc_left.btype == "neumann":
        u[0] = u[1] - dx * cfg.bc_left.value
    else:
        raise ValueError(f"Unknown left BC type: {cfg.bc_left.btype}")

    # Right boundary
    if cfg.bc_right.btype == "dirichlet":
        u[-1] = cfg.bc_right.value
    elif cfg.bc_right.btype == "neumann":
        u[-1] = u[-2] + dx * cfg.bc_right.value
    else:
        raise ValueError(f"Unknown right BC type: {cfg.bc_right.btype}")


def step_explicit(u: np.ndarray, cfg: SolverConfig, dx: float, dt: float) -> np.ndarray:
    """Advance solution by one time step using explicit Euler.

    Explicit Euler:
        u^{n+1}_i = u^n_i + r (u^n_{i+1} - 2 u^n_i + u^n_{i-1}),
    where r = alpha * dt / dx^2.

    This scheme is simple and fast but conditionally stable (dt limited by
    the CFL condition checked in config.validate_config).
    """
    r = cfg.alpha * dt / dx**2
    u_new = u.copy()
    # interior points
    u_new[1:-1] = u[1:-1] + r * (u[2:] - 2.0 * u[1:-1] + u[:-2])
    apply_boundary_conditions(u_new, cfg, dx)
    return u_new


def build_crank_nicolson_matrices(cfg: SolverConfig, dx: float, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    """Construct system matrices A and B for Crank–Nicolson scheme.

    Crank–Nicolson:
        (I - r/2 * D2) u^{n+1} = (I + r/2 * D2) u^{n},
    where D2 is second-difference operator and r = alpha*dt/dx^2.

    We treat boundary conditions by directly modifying the first and last
    rows (Dirichlet) or using one-sided differences (Neumann) in the operator.
    """
    n = cfg.nx
    r = cfg.alpha * dt / dx**2

    # Start with standard second-difference on interior nodes
    main = (1 + r) * np.ones(n)
    off = (-0.5 * r) * np.ones(n - 1)

    # Matrices for (I - r/2 D2) and (I + r/2 D2) in band form
    # We'll quickly build dense for clarity; for large problems use sparse.
    A = np.eye(n)
    B = np.eye(n)

    # interior points
    for i in range(1, n - 1):
        A[i, i] = 1 + r
        A[i, i - 1] = -0.5 * r
        A[i, i + 1] = -0.5 * r

        B[i, i] = 1 - r
        B[i, i - 1] = 0.5 * r
        B[i, i + 1] = 0.5 * r

    # Boundary rows: we enforce BCs weakly by fixing u_0 and u_{n-1}
    # Dirichlet: row is [1, 0, ..., 0]; RHS will be boundary value.
    # Neumann:   approximate derivative using first-order one-sided stencil.
    # For simplicity, we impose them at each time step rather than fully
    # embedding in A,B; this keeps A,B simple but may be slightly less accurate.
    # -> So we keep A[0,:] = e_0^T, B[0,:] = e_0^T, and same for last row.
    A[0, :] = 0.0
    A[0, 0] = 1.0
    A[-1, :] = 0.0
    A[-1, -1] = 1.0

    B[0, :] = 0.0
    B[0, 0] = 1.0
    B[-1, :] = 0.0
    B[-1, -1] = 1.0

    return A, B


def step_crank_nicolson(
    u: np.ndarray,
    cfg: SolverConfig,
    A: np.ndarray,
    B: np.ndarray,
    dx: float,
) -> np.ndarray:
    """Advance solution by one time step using Crank–Nicolson.

    Crank–Nicolson is an implicit second-order accurate scheme in time and
    unconditionally stable for the linear heat equation. The trade-off is
    that each time step requires solving a linear system A u^{n+1} = RHS.
    """
    rhs = B @ u
    u_new = np.linalg.solve(A, rhs)
    apply_boundary_conditions(u_new, cfg, dx)
    return u_new


def solve(cfg: SolverConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve the 1D heat equation for a given configuration.

    Parameters
    ----------
    cfg:
        Solver configuration.

    Returns
    -------
    x : np.ndarray
        Spatial grid points.
    t : np.ndarray
        Time grid points.
    U : np.ndarray
        Solution array of shape (nt, nx), where U[n, i] = u(x_i, t_n).
    """
    grid = build_grid(cfg)
    x, t, dx, dt = grid.x, grid.t, grid.dx, grid.dt
    nt = t.size

    U = np.zeros((nt, cfg.nx))
    U[0, :] = initial_condition(x, cfg)
    apply_boundary_conditions(U[0, :], cfg, dx)

    if cfg.scheme == "explicit_euler":
        step_fn = lambda u: step_explicit(u, cfg, dx, dt)
        A = B = None
    elif cfg.scheme == "crank_nicolson":
        A, B = build_crank_nicolson_matrices(cfg, dx, dt)
        step_fn = lambda u: step_crank_nicolson(u, cfg, A, B, dx)
    else:
        raise ValueError(f"Unknown scheme: {cfg.scheme}")

    for n in range(1, nt):
        U[n, :] = step_fn(U[n - 1, :])

    return x, t, U