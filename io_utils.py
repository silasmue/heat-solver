"""Input/output utilities for the heat equation solver."""

from __future__ import annotations
from pathlib import Path
from typing import Tuple

import numpy as np

from config import SolverConfig


def save_results(
    x: np.ndarray,
    t: np.ndarray,
    U: np.ndarray,
    cfg: SolverConfig,
) -> Path:
    """Save simulation results to disk.

    Parameters
    ----------
    x, t, U:
        Spatial grid, time grid, and solution array (nt, nx).
    cfg:
        Solver configuration.

    Returns
    -------
    Path
        Path to the written output file.
    """
    out_path = cfg.output.path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if cfg.output.format == "npy":
        np.save(out_path, {"x": x, "t": t, "U": U})
    elif cfg.output.format == "csv":
        # Flatten as table: each row = time, columns = x plus time as first col
        nt, nx = U.shape
        data = np.zeros((nt, nx + 1))
        data[:, 0] = t
        data[:, 1:] = U
        header = "t," + ",".join(f"x={xi:.6g}" for xi in x)
        np.savetxt(out_path, data, delimiter=",", header=header, comments="")
    else:
        raise ValueError(f"Unsupported output format: {cfg.output.format}")

    return out_path