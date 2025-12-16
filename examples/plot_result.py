"""Simple script to visualize simulation results (temperature vs x)."""

from __future__ import annotations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    path = Path("results/heat_solution.npy")
    data = np.load(path, allow_pickle=True).item()
    x, t, U = data["x"], data["t"], data["U"]

    plt.figure()
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        idx = int(frac * (t.size - 1))
        plt.plot(x, U[idx, :], label=f"t={t[idx]:.3f}")
    plt.xlabel("x")
    plt.ylabel("u(x,t)")
    plt.legend()
    plt.title("1D heat equation solution")
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    main()