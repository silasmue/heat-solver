"""Command-line interface for the 1D heat equation solver."""

from __future__ import annotations
import argparse

from config import load_config
from heat_solver import solve
from io_utils import save_results


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="1D heat equation finite-difference solver."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to configuration file (YAML or JSON).",
    )
    return parser.parse_args()


def main() -> None:
    """Run the solver from the command line."""
    args = parse_args()
    cfg = load_config(args.config)
    x, t, U = solve(cfg)
    out_path = save_results(x, t, U, cfg)
    print(f"Simulation finished. Results written to: {out_path}")


if __name__ == "__main__":
    main()