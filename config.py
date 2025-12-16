"""Configuration handling for the 1D heat equation solver."""

from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import yaml


BoundaryType = Literal["dirichlet", "neumann"]
SchemeType = Literal["explicit_euler", "crank_nicolson"]
InitType = Literal["gaussian", "step", "sine"]


@dataclass
class BoundaryCondition:
    """Boundary condition specification for one side of the domain."""

    btype: BoundaryType
    value: float


@dataclass
class InitialConditionConfig:
    """Configuration for the initial temperature field."""

    itype: InitType
    params: Dict[str, float]


@dataclass
class OutputConfig:
    """Configuration for output."""

    path: Path
    format: Literal["npy", "csv"]
    save_every: int  # save every k-th time step


@dataclass
class SolverConfig:
    """Top-level configuration for the heat equation solver."""

    L: float
    nx: int
    t_final: float
    dt: float
    alpha: float
    scheme: SchemeType

    bc_left: BoundaryCondition
    bc_right: BoundaryCondition
    init: InitialConditionConfig
    output: OutputConfig


def _load_raw_config(path: Path) -> Dict[str, Any]:
    """Load raw configuration dictionary from YAML or JSON file."""
    suffix = path.suffix.lower()
    with path.open("r", encoding="utf-8") as f:
        if suffix in [".yaml", ".yml"]:
            return yaml.safe_load(f)
        elif suffix == ".json":
            return json.load(f)
        raise ValueError(f"Unsupported config format: {suffix}")


def load_config(path: str | Path) -> SolverConfig:
    """Load and validate configuration from file.

    Parameters
    ----------
    path:
        Path to a YAML or JSON configuration file.

    Returns
    -------
    SolverConfig
        Parsed and validated configuration object.

    Raises
    ------
    ValueError
        If any required field is missing or inconsistent.
    """
    path = Path(path)
    cfg = _load_raw_config(path)

    # Required top-level keys (minimal checking)
    for key in ["L", "nx", "t_final", "dt", "alpha", "scheme"]:
        if key not in cfg:
            raise ValueError(f"Missing required configuration key: {key}")

    bc_left_raw = cfg["boundary_conditions"]["left"]
    bc_right_raw = cfg["boundary_conditions"]["right"]

    bc_left = BoundaryCondition(
        btype=bc_left_raw["type"].lower(),
        value=float(bc_left_raw["value"]),
    )
    bc_right = BoundaryCondition(
        btype=bc_right_raw["type"].lower(),
        value=float(bc_right_raw["value"]),
    )

    init_raw = cfg["initial_condition"]
    init = InitialConditionConfig(
        itype=init_raw["type"].lower(),
        params={k: float(v) for k, v in init_raw.get("params", {}).items()},
    )

    out_raw = cfg["output"]
    output = OutputConfig(
        path=Path(out_raw["path"]),
        format=out_raw.get("format", "npy").lower(),
        save_every=int(out_raw.get("save_every", 1)),
    )

    solver_cfg = SolverConfig(
        L=float(cfg["L"]),
        nx=int(cfg["nx"]),
        t_final=float(cfg["t_final"]),
        dt=float(cfg["dt"]),
        alpha=float(cfg["alpha"]),
        scheme=cfg["scheme"].lower(),
        bc_left=bc_left,
        bc_right=bc_right,
        init=init,
        output=output,
    )

    validate_config(solver_cfg)
    return solver_cfg


def validate_config(cfg: SolverConfig) -> None:
    """Perform basic validation of configuration parameters.

    For the explicit Euler scheme, a CFL-type stability condition is checked:
        alpha * dt / dx^2 <= 0.5.

    For Crank–Nicolson, only basic sanity checks are applied.
    """
    if cfg.L <= 0 or cfg.nx < 3:
        raise ValueError("L must be > 0 and nx >= 3.")

    if cfg.t_final <= 0 or cfg.dt <= 0:
        raise ValueError("t_final and dt must be > 0.")

    if cfg.alpha <= 0:
        raise ValueError("alpha must be > 0.")

    dx = cfg.L / (cfg.nx - 1)
    r = cfg.alpha * cfg.dt / dx**2

    if cfg.scheme == "explicit_euler":
        # For standard 2nd-order central differences in space, explicit Euler
        # is stable if r <= 0.5 (for Dirichlet/Neumann on a uniform grid).
        if r > 0.5:
            raise ValueError(
                f"Explicit scheme unstable: alpha*dt/dx^2 = {r:.3f} > 0.5."
            )
    elif cfg.scheme == "crank_nicolson":
        # Crank–Nicolson is unconditionally stable for linear heat equation,
        # but very small dt or dx can still cause stiffness/round-off issues.
        if r > 10.0:
            raise ValueError(
                f"Crank–Nicolson: alpha*dt/dx^2 = {r:.3f} is very large; "
                "consider reducing dt or increasing nx."
            )
    else:
        raise ValueError(f"Unknown scheme: {cfg.scheme}")

    if cfg.output.save_every <= 0:
        raise ValueError("output.save_every must be >= 1.")