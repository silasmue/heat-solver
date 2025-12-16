import pytest

from config import SolverConfig, BoundaryCondition, InitialConditionConfig, OutputConfig, validate_config


def base_cfg(scheme="explicit_euler"):
    return SolverConfig(
        L=1.0,
        nx=11,
        t_final=0.1,
        dt=1e-3,
        alpha=1.0,
        scheme=scheme,
        bc_left=BoundaryCondition(btype="dirichlet", value=0.0),
        bc_right=BoundaryCondition(btype="dirichlet", value=0.0),
        init=InitialConditionConfig(itype="sine", params={"k": 1.0, "A": 1.0}),
        output=OutputConfig(path="tests/tmp.npy", format="npy", save_every=1),
    )


def test_validate_config_explicit_stability():
    cfg = base_cfg("explicit_euler")
    validate_config(cfg)  # should not raise

    # Violate stability condition
    cfg_unstable = base_cfg("explicit_euler")
    cfg_unstable.dt = 1.0  # very large dt
    with pytest.raises(ValueError):
        validate_config(cfg_unstable)


def test_validate_config_crank_nicolson_large_r():
    cfg = base_cfg("crank_nicolson")
    cfg.dt = 10.0  # huge dt
    with pytest.raises(ValueError):
        validate_config(cfg)